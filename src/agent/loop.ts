import type { LocalLlmClient } from "../llm/client.ts";
import { chooseEffort } from "../llm/effort.ts";
import { repairJsonArgs } from "../llm/parser.ts";
import { executeTool, READ_ONLY_TOOLS, TOOL_SCHEMAS } from "../tools/registry.ts";
import {
  canonicalizeWorkspaceRoot,
  classifyBashCommand,
  isProtectedWorkspaceWritePath,
  isSecretPath,
  resolveWorkspacePath,
} from "../tools/security.ts";
import type {
  ChatMessage,
  EffortMode,
  PermissionMode,
  QCodeConfig,
  SessionStats,
  TodoItem,
  ToolResult,
  TurnMetrics,
} from "../types.ts";
import { compactConversation, estimateMessagesTokens, shouldAutoCompact } from "./compact.ts";
import { buildSessionInitContext, STATIC_SYSTEM_PROMPT } from "./prompt.ts";
import { appendSessionEvent, createSessionId, initSessionFile } from "./session.ts";
import { UndoManager } from "./undo.ts";

export type ApprovalDecision =
  | { approved: true; alwaysForTool?: boolean }
  | { approved: false; reason?: string };

export interface ApprovalRequest {
  toolName: string;
  args: Record<string, unknown>;
  risk: "low" | "medium" | "high";
  riskReasons: string[];
}

export interface AgentCallbacks {
  onThinking?: (text: string) => void;
  onContent?: (text: string) => void;
  onToolStart?: (name: string, args: Record<string, unknown>) => void;
  onToolResult?: (name: string, result: ToolResult) => void;
  onTurnEnd?: (metrics: TurnMetrics) => void;
  onTodosChange?: (items: TodoItem[]) => void;
  onCompact?: (beforeTokens: number, afterTokens: number) => void;
  onNotice?: (message: string) => void;
  approveTool?: (req: ApprovalRequest) => Promise<ApprovalDecision>;
}

export interface AgentSessionOptions {
  config: QCodeConfig;
  client: LocalLlmClient;
  workspaceRoot: string;
  sessionId?: string;
  initialMessages?: ChatMessage[];
  persistSession?: boolean;
  includeRepoMap?: boolean;
  env?: NodeJS.ProcessEnv;
}

function stableStringify(value: unknown): string {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(",")}]`;
  const entries = Object.entries(value as Record<string, unknown>).sort(([a], [b]) =>
    a.localeCompare(b),
  );
  return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${stableStringify(v)}`).join(",")}}`;
}

export class AgentSession {
  public readonly id: string;
  public readonly workspaceRoot: string;
  public readonly undo = new UndoManager(50);
  public readonly stats: SessionStats = {
    turns: 0,
    promptTokens: 0,
    cachedTokens: 0,
    completionTokens: 0,
    totalDurationMs: 0,
    lastPromptTokens: 0,
    decodeSamples: [],
  };

  public messages: ChatMessage[];
  public todos: TodoItem[] = [];
  public config: QCodeConfig;

  private readonly client: LocalLlmClient;
  private readonly persistSession: boolean;
  private readonly env: NodeJS.ProcessEnv;
  private readonly allowedTools = new Set<string>();
  private readonly recentSignatures: string[] = [];
  private initContextInjected = false;
  private readonly includeRepoMap: boolean;
  private sessionTitle = "";
  private turnsSinceCompact = 999;

  constructor(opts: AgentSessionOptions) {
    this.config = { ...opts.config };
    this.client = opts.client;
    this.workspaceRoot = canonicalizeWorkspaceRoot(opts.workspaceRoot);
    this.id = opts.sessionId ?? createSessionId();
    this.persistSession = opts.persistSession ?? opts.config.persistSession ?? true;
    this.includeRepoMap = opts.includeRepoMap ?? true;
    this.env = opts.env ?? process.env;

    if (opts.initialMessages && opts.initialMessages.length > 0) {
      this.messages = [...opts.initialMessages];
      if (this.messages[0]?.role !== "system") {
        this.messages.unshift({ role: "system", content: STATIC_SYSTEM_PROMPT });
      }
      this.initContextInjected = true;
    } else {
      this.messages = [{ role: "system", content: STATIC_SYSTEM_PROMPT }];
      if (this.persistSession) {
        const now = new Date().toISOString();
        initSessionFile(
          {
            id: this.id,
            workspace: this.workspaceRoot,
            model: this.config.model,
            backend: this.config.backend,
            createdAt: now,
            updatedAt: now,
            title: "(new session)",
          },
          this.env,
        );
        this.persistMessage(this.messages[0]!);
      }
    }
  }

  private persistMessage(message: ChatMessage): void {
    if (!this.persistSession) return;
    appendSessionEvent(
      this.id,
      { type: "message", timestamp: new Date().toISOString(), message },
      this.env,
    );
  }

  setMode(mode: PermissionMode): void {
    this.config.mode = mode;
  }

  setEffort(effort: EffortMode): void {
    this.config.effort = effort;
  }

  clear(): void {
    this.messages = [{ role: "system", content: STATIC_SYSTEM_PROMPT }];
    this.todos = [];
    this.recentSignatures.length = 0;
    this.initContextInjected = false;
  }

  private assessToolApproval(toolName: string, args: Record<string, unknown>): {
    autoApprove: boolean;
    blockedReason?: string;
    risk: "low" | "medium" | "high";
    riskReasons: string[];
  } {
    if (READ_ONLY_TOOLS.has(toolName) || toolName === "todo_write") {
      return { autoApprove: true, risk: "low", riskReasons: [] };
    }

    if (this.config.mode === "plan") {
      return {
        autoApprove: false,
        blockedReason: `Blocked "${toolName}" because plan mode is active (read-only). Switch with /mode default or /mode accept-edits to make edits.`,
        risk: "medium",
        riskReasons: ["plan mode is read-only"],
      };
    }

    const isFileEdit = toolName === "edit_file" || toolName === "multi_edit" || toolName === "write_file";
    if (isFileEdit) {
      const targetPath = typeof args.path === "string" ? args.path : "";
      try {
        const resolved = resolveWorkspacePath(this.workspaceRoot, targetPath);
        const protectedReason = isProtectedWorkspaceWritePath(resolved.relPath);
        if (protectedReason) {
          return {
            autoApprove: false,
            blockedReason: protectedReason,
            risk: "high",
            riskReasons: ["protected path"],
          };
        }
        if (!this.config.allowSecrets && isSecretPath(resolved.relPath)) {
          return {
            autoApprove: false,
            blockedReason: `Refusing to access secret file "${resolved.relPath}". Pass --allow-secrets only if intended.`,
            risk: "high",
            riskReasons: ["secret file"],
          };
        }
      } catch (err) {
        const reason = err instanceof Error ? err.message : String(err);
        return {
          autoApprove: false,
          blockedReason: reason,
          risk: "high",
          riskReasons: ["outside workspace"],
        };
      }
    }

    const bashRisk =
      toolName === "bash" && typeof args.command === "string"
        ? classifyBashCommand(args.command)
        : { risk: "low" as const, reasons: [] as string[] };

    if (this.config.mode === "yolo") {
      return { autoApprove: true, risk: bashRisk.risk, riskReasons: bashRisk.reasons };
    }

    if (this.config.mode === "accept-edits" && isFileEdit) {
      return { autoApprove: true, risk: "low", riskReasons: [] };
    }

    const risk: "low" | "medium" | "high" = isFileEdit ? "low" : bashRisk.risk;
    if (this.allowedTools.has(toolName) && toolName !== "bash" && risk === "low") {
      return { autoApprove: true, risk, riskReasons: bashRisk.reasons };
    }

    return {
      autoApprove: false,
      risk,
      riskReasons: bashRisk.reasons,
    };
  }

  async compact(callbacks: AgentCallbacks = {}, signal?: AbortSignal): Promise<{
    compacted: boolean;
    beforeTokens: number;
    afterTokens: number;
  }> {
    const res = await compactConversation(this.client, this.messages, { signal });
    if (res.compacted) {
      this.messages = res.messages;
      this.stats.lastPromptTokens = res.afterTokens;
      this.turnsSinceCompact = 0;
      callbacks.onCompact?.(res.beforeTokens, res.afterTokens);
      if (this.persistSession) {
        appendSessionEvent(
          this.id,
          {
            type: "summary",
            timestamp: new Date().toISOString(),
            title: this.sessionTitle || "(compacted)",
            compacted: true,
          },
          this.env,
        );
      }
    }
    return {
      compacted: res.compacted,
      beforeTokens: res.beforeTokens,
      afterTokens: res.afterTokens,
    };
  }

  async runPrompt(
    userPrompt: string,
    callbacks: AgentCallbacks = {},
    signal?: AbortSignal,
  ): Promise<{ finalContent: string; turnsRun: number }> {
    if (!this.sessionTitle) {
      this.sessionTitle = userPrompt.trim().slice(0, 64);
      if (this.persistSession) {
        appendSessionEvent(
          this.id,
          { type: "summary", timestamp: new Date().toISOString(), title: this.sessionTitle },
          this.env,
        );
      }
    }

    let fullUserContent = userPrompt;
    if (!this.initContextInjected) {
      const ctx = buildSessionInitContext(this.workspaceRoot, {
        includeRepoMap: this.includeRepoMap,
        env: this.env,
        trustRepo: this.config.trustRepo,
        allowSecrets: this.config.allowSecrets,
        keepEnv: this.config.keepEnv,
      });
      fullUserContent = `${ctx}\n\n${userPrompt}`;
      this.initContextInjected = true;
    }

    const userMessage: ChatMessage = { role: "user", content: fullUserContent };
    this.messages.push(userMessage);
    this.persistMessage(userMessage);

    this.undo.beginTurn(userPrompt.trim().slice(0, 60));

    let turnsRun = 0;
    let consecutiveErrors = 0;
    let lastToolFailed = false;
    let loopDetected = false;
    let readsSinceLastEdit = 0;
    let editsMade = 0;
    let finalContent = "";

    try {
      for (let turnIdx = 0; turnIdx < this.config.maxTurnsPerPrompt; turnIdx++) {
        if (signal?.aborted) {
          callbacks.onNotice?.("Aborted.");
          break;
        }

        const estTokens = Math.max(
          this.stats.lastPromptTokens,
          estimateMessagesTokens(this.messages, TOOL_SCHEMAS),
        );
        if (
          shouldAutoCompact(estTokens, this.config.contextWindow) &&
          this.turnsSinceCompact >= 3 &&
          this.messages.length > 8
        ) {
          callbacks.onNotice?.("Context exceeded 75% — auto-compacting earlier turns...");
          await this.compact(callbacks, signal);
        }

        const decision = chooseEffort(this.config.effort, {
          permissionMode: this.config.mode,
          turnIndexInTask: turnIdx,
          userPrompt,
          consecutiveErrors,
          lastToolFailed,
          loopDetected,
          readsSinceLastEdit,
          editsMade,
        });

        const response = await this.client.streamChat(
          {
            model: this.config.model,
            messages: this.messages,
            tools: TOOL_SCHEMAS,
            effort: decision.effort,
            effortReason: decision.reason,
          },
          {
            onThinking: callbacks.onThinking,
            onContent: callbacks.onContent,
          },
          signal,
        );

        turnsRun++;
        this.turnsSinceCompact++;
        this.stats.turns++;
        this.stats.promptTokens += response.metrics.promptTokens;
        this.stats.cachedTokens += response.metrics.cachedTokens;
        this.stats.completionTokens += response.metrics.completionTokens;
        this.stats.totalDurationMs += response.metrics.totalMs;
        if (response.metrics.promptTokens > 0) {
          this.stats.lastPromptTokens = response.metrics.promptTokens;
        }
        if (response.metrics.tokensPerSec > 0) {
          this.stats.decodeSamples.push(response.metrics.tokensPerSec);
        }

        this.messages.push(response.message);
        this.persistMessage(response.message);
        if (this.persistSession) {
          appendSessionEvent(
            this.id,
            { type: "metrics", timestamp: new Date().toISOString(), metrics: response.metrics },
            this.env,
          );
        }
        callbacks.onTurnEnd?.(response.metrics);

        finalContent = response.content;

        if (response.toolCalls.length === 0) {
          break;
        }

        loopDetected = false;
        for (const call of response.toolCalls) {
          if (signal?.aborted) break;
          const toolName = call.function.name;
          const parsedArgs = repairJsonArgs(call.function.arguments);
          callbacks.onToolStart?.(toolName, parsedArgs);

          const signature = `${toolName}:${stableStringify(parsedArgs)}`;
          this.recentSignatures.push(signature);
          if (this.recentSignatures.length > 10) this.recentSignatures.shift();
          const repeats = this.recentSignatures.filter((s) => s === signature).length;

          const approval = this.assessToolApproval(toolName, parsedArgs);
          let toolResult: ToolResult;

          if (approval.blockedReason) {
            toolResult = {
              ok: false,
              output: approval.blockedReason,
              summary: "blocked by plan mode",
            };
          } else if (!approval.autoApprove) {
            if (!callbacks.approveTool) {
              toolResult = {
                ok: false,
                output: `Tool "${toolName}" requires approval (unavailable in non-interactive mode). Run with --mode accept-edits or --yes to permit.`,
                summary: "approval required",
              };
            } else {
              const userDecision = await callbacks.approveTool({
                toolName,
                args: parsedArgs,
                risk: approval.risk,
                riskReasons: approval.riskReasons,
              });
              if (!userDecision.approved) {
                toolResult = {
                  ok: false,
                  output: userDecision.reason
                    ? `User denied "${toolName}": ${userDecision.reason}`
                    : `User denied "${toolName}".`,
                  summary: "denied by user",
                };
              } else {
                if (userDecision.alwaysForTool && toolName !== "bash" && approval.risk === "low") {
                  this.allowedTools.add(toolName);
                }
                toolResult = await executeTool(toolName, parsedArgs, {
                  workspaceRoot: this.workspaceRoot,
                  allowSecrets: this.config.allowSecrets,
                  keepEnv: this.config.keepEnv,
                  undo: this.undo,
                  getTodos: () => this.todos,
                  setTodos: (items) => {
                    this.todos = items;
                    callbacks.onTodosChange?.(items);
                  },
                  client: this.client,
                  fastModel: this.config.fastModel,
                  signal,
                });
              }
            }
          } else {
            toolResult = await executeTool(toolName, parsedArgs, {
              workspaceRoot: this.workspaceRoot,
              allowSecrets: this.config.allowSecrets,
              keepEnv: this.config.keepEnv,
              undo: this.undo,
              getTodos: () => this.todos,
              setTodos: (items) => {
                this.todos = items;
                callbacks.onTodosChange?.(items);
              },
              client: this.client,
              fastModel: this.config.fastModel,
              signal,
            });
          }

          if (toolResult.ok) {
            consecutiveErrors = 0;
            lastToolFailed = false;
            if (toolName === "edit_file" || toolName === "multi_edit" || toolName === "write_file") {
              editsMade++;
              readsSinceLastEdit = 0;
            } else if (READ_ONLY_TOOLS.has(toolName)) {
              readsSinceLastEdit++;
            }
          } else {
            consecutiveErrors++;
            lastToolFailed = true;
          }

          callbacks.onToolResult?.(toolName, toolResult);

          let toolContent = toolResult.output;
          if (repeats >= 3) {
            loopDetected = true;
            toolContent +=
              "\n\n[Loop notice: You called this exact tool with identical arguments 3+ times. Stop repeating it and try a different approach or explain what is blocking you.]";
          }

          const toolMsg: ChatMessage = {
            role: "tool",
            tool_call_id: call.id,
            name: toolName,
            content: toolContent,
          };
          this.messages.push(toolMsg);
          this.persistMessage(toolMsg);
        }

        if (turnIdx === this.config.maxTurnsPerPrompt - 1) {
          callbacks.onNotice?.(
            `Reached maxTurnsPerPrompt (${this.config.maxTurnsPerPrompt}). Ask me to continue if needed.`,
          );
        }
      }
    } finally {
      this.undo.commitTurn();
    }

    return { finalContent, turnsRun };
  }
}
