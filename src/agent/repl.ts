import fs from "node:fs";
import readline from "node:readline";
import { appendPrivateFile, getPaths } from "../config.ts";
import { selectProfile } from "../hardware.ts";
import { LocalLlmClient } from "../llm/client.ts";
import {
  canonicalizeWorkspaceRoot,
  isProtectedWorkspaceWritePath,
  isSecretPath,
  resolveWorkspacePath,
} from "../tools/security.ts";
import type { ChatMessage, QCodeConfig } from "../types.ts";
import { ansi, formatTokens, sanitizeTerminalText } from "../ui/ansi.ts";
import { createUnifiedDiff, formatColoredDiff } from "../ui/diff.ts";
import { printBanner, renderTodoList, StreamRenderer } from "../ui/renderer.ts";
import { handleSlashCommand } from "./commands.ts";
import { AgentSession, type ApprovalDecision, type ApprovalRequest } from "./loop.ts";
import { listSessions, loadSession } from "./session.ts";

const MAX_PREVIEW_FILE_BYTES = 10 * 1024 * 1024;

function readHistory(filePath: string): string[] {
  if (!fs.existsSync(filePath)) return [];
  try {
    return fs.readFileSync(filePath, "utf8").split("\n").filter(Boolean).slice(-200).reverse();
  } catch {
    return [];
  }
}

function appendHistory(filePath: string, line: string): void {
  const clean = line.trim();
  if (!clean) return;
  try {
    appendPrivateFile(filePath, `${clean}\n`);
  } catch {
    // Non-fatal.
  }
}

export function evaluateApprovalAnswer(
  answer: string,
  toolName: string,
  risk: "low" | "medium" | "high",
): ApprovalDecision {
  const trimmed = answer.trim();
  const lower = trimmed.toLowerCase();
  if (lower === "" || lower === "n" || lower === "no") {
    return { approved: false };
  }
  if (lower === "y" || lower === "yes") {
    return { approved: true };
  }
  if ((lower === "a" || lower === "always") && risk === "low" && toolName !== "bash") {
    return { approved: true, alwaysForTool: true };
  }
  return { approved: false, reason: trimmed };
}

function safeReadPreviewFile(
  workspaceRoot: string,
  inputPath: string,
  allowSecrets: boolean,
): { ok: true; relPath: string; exists: boolean; content: string } | { ok: false; error: string } {
  try {
    const resolved = resolveWorkspacePath(workspaceRoot, inputPath);
    const blocked = isProtectedWorkspaceWritePath(resolved.relPath);
    if (blocked) return { ok: false, error: blocked };
    if (!allowSecrets && isSecretPath(resolved.relPath)) {
      return { ok: false, error: `Refusing to preview secret file "${resolved.relPath}".` };
    }
    if (!fs.existsSync(resolved.absPath)) {
      return { ok: true, relPath: resolved.relPath, exists: false, content: "" };
    }
    const stat = fs.statSync(resolved.absPath);
    if (!stat.isFile()) {
      return { ok: false, error: `"${resolved.relPath}" is not a regular file.` };
    }
    if (stat.size > MAX_PREVIEW_FILE_BYTES) {
      return { ok: false, error: `"${resolved.relPath}" is too large to preview (max 10 MB).` };
    }
    return {
      ok: true,
      relPath: resolved.relPath,
      exists: true,
      content: fs.readFileSync(resolved.absPath, "utf8"),
    };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

export function buildPreviewForApproval(
  workspaceRoot: string,
  req: ApprovalRequest,
  opts: { allowSecrets?: boolean } = {},
): string {
  const allowSecrets = Boolean(opts.allowSecrets);

  if (req.toolName === "bash") {
    const rawCmd = typeof req.args.command === "string" ? req.args.command : "";
    const cmd = sanitizeTerminalText(rawCmd);
    const riskBadge =
      req.risk === "high"
        ? ansi.bgRed(ansi.bold(` HIGH RISK: ${sanitizeTerminalText(req.riskReasons.join(", "))} `))
        : req.risk === "medium"
          ? ansi.yellow(`[medium risk: ${sanitizeTerminalText(req.riskReasons.join(", "))}]`)
          : ansi.dim("[low risk]");
    return `${riskBadge}\n  $ ${ansi.bold(cmd)}`;
  }

  const rawFilePath = typeof req.args.path === "string" ? req.args.path : "";
  const fileInfo = safeReadPreviewFile(workspaceRoot, rawFilePath, allowSecrets);
  if (!fileInfo.ok) {
    return ansi.red(sanitizeTerminalText(fileInfo.error));
  }

  const safeRel = sanitizeTerminalText(fileInfo.relPath);

  if (req.toolName === "edit_file") {
    const oldStr = typeof req.args.old_string === "string" ? req.args.old_string : "";
    const newStr = typeof req.args.new_string === "string" ? req.args.new_string : "";
    const replaceAll = Boolean(req.args.replace_all);
    if (fileInfo.exists && oldStr && fileInfo.content.includes(oldStr)) {
      const updated = replaceAll
        ? fileInfo.content.split(oldStr).join(newStr)
        : fileInfo.content.replace(oldStr, () => newStr);
      const preview = sanitizeTerminalText(createUnifiedDiff(safeRel, fileInfo.content, updated));
      return formatColoredDiff(preview, 60);
    }
    const fallback = sanitizeTerminalText(
      `--- a/${safeRel}\n+++ b/${safeRel}\n-${oldStr}\n+${newStr}`,
    );
    return formatColoredDiff(fallback, 40);
  }

  if (req.toolName === "multi_edit") {
    const edits = Array.isArray(req.args.edits) ? req.args.edits : [];
    if (!fileInfo.exists) {
      return ansi.dim(sanitizeTerminalText(`${edits.length} atomic edit(s) to ${safeRel} (file not found)`));
    }
    let working = fileInfo.content;
    for (let i = 0; i < edits.length; i++) {
      const entry = edits[i] as Record<string, unknown> | undefined;
      const oldStr = typeof entry?.old_string === "string" ? entry.old_string : "";
      const newStr = typeof entry?.new_string === "string" ? entry.new_string : "";
      const replaceAll = Boolean(entry?.replace_all);
      if (!oldStr || !working.includes(oldStr)) {
        return ansi.yellow(
          sanitizeTerminalText(
            `${edits.length} atomic edit(s) to ${safeRel} (edit #${i + 1} would not match)`,
          ),
        );
      }
      working = replaceAll ? working.split(oldStr).join(newStr) : working.replace(oldStr, () => newStr);
    }
    const diff = sanitizeTerminalText(createUnifiedDiff(safeRel, fileInfo.content, working));
    return formatColoredDiff(diff, 60);
  }

  if (req.toolName === "write_file") {
    const content = sanitizeTerminalText(typeof req.args.content === "string" ? req.args.content : "");
    if (fileInfo.exists) {
      const diff = sanitizeTerminalText(
        createUnifiedDiff(safeRel, fileInfo.content, content),
      );
      return diff ? formatColoredDiff(diff, 60) : ansi.dim(`(no changes to ${safeRel})`);
    }
    const lines = content.split("\n");
    const preview = lines.slice(0, 60).map((l) => ansi.green(`+${l}`)).join("\n");
    return lines.length > 60
      ? `${preview}\n${ansi.dim(`... (${lines.length - 60} more lines)`)}`
      : preview;
  }

  return "";
}

async function promptLine(rl: readline.Interface, query: string): Promise<string> {
  return await new Promise<string>((resolve) => {
    rl.question(query, (answer) => resolve(answer));
  });
}

function resolveResumeSession(
  resumeId: string | undefined,
  workspaceRoot: string,
): { sessionId?: string; initialMessages?: ChatMessage[] } {
  if (!resumeId) return {};
  const canonicalRoot = canonicalizeWorkspaceRoot(workspaceRoot);
  const match = listSessions(canonicalRoot).find(
    (s) => s.id === resumeId || s.id.startsWith(resumeId),
  );
  if (!match) return { sessionId: resumeId };
  const loaded = loadSession(match.id);
  if (!loaded) return { sessionId: resumeId };
  return { sessionId: match.id, initialMessages: loaded.messages };
}

export async function runPrintMode(
  config: QCodeConfig,
  prompt: string,
  workspaceRoot: string,
  resumeId?: string,
): Promise<number> {
  const client = new LocalLlmClient(config);
  const resumed = resolveResumeSession(resumeId, workspaceRoot);
  const session = new AgentSession({
    config,
    client,
    workspaceRoot,
    sessionId: resumed.sessionId,
    initialMessages: resumed.initialMessages,
    persistSession: config.persistSession,
  });

  const renderer = new StreamRenderer({ showFullThinking: config.showFullThinking });
  const controller = new AbortController();
  const onSigint = () => controller.abort();
  process.on("SIGINT", onSigint);

  try {
    await session.runPrompt(
      prompt,
      {
        onThinking: (t) => renderer.onThinking(t),
        onContent: (t) => renderer.onContent(t),
        onToolStart: (name, args) => renderer.printToolStart(name, args),
        onToolResult: (_name, res) => renderer.printToolResult(res),
        onTurnEnd: (metrics) => {
          renderer.flush();
          if (process.stderr.isTTY) {
            renderer.printFooter(metrics, config.contextWindow);
          }
        },
        onNotice: (msg) => process.stderr.write(`${ansi.yellow(sanitizeTerminalText(msg))}\n`),
      },
      controller.signal,
    );
    renderer.flush();
    return 0;
  } catch (err) {
    process.stderr.write(
      `${ansi.red(`qcode error: ${sanitizeTerminalText(err instanceof Error ? err.message : String(err))}`)}\n`,
    );
    return 1;
  } finally {
    process.off("SIGINT", onSigint);
  }
}

export async function runInteractiveRepl(
  config: QCodeConfig,
  workspaceRoot: string,
  opts: { initialPrompt?: string; resumeId?: string } = {},
): Promise<number> {
  const client = new LocalLlmClient(config);
  const profile = selectProfile(0, config.profile);
  const health = await client.healthCheck(2000);
  const resumed = resolveResumeSession(opts.resumeId, workspaceRoot);

  const session = new AgentSession({
    config,
    client,
    workspaceRoot,
    sessionId: resumed.sessionId,
    initialMessages: resumed.initialMessages,
    persistSession: config.persistSession,
  });

  printBanner({
    config: session.config,
    workspace: session.workspaceRoot,
    profileLabel: profile.label,
    sessionId: session.id,
    online: health.ok,
  });

  if (!health.ok) {
    process.stdout.write(
      `${ansi.yellow("Note:")} ${config.backend} not reachable at ${config.baseUrl}. Start it with ${ansi.bold("qcode serve")} (or run ${ansi.bold("qcode setup")} first).\n\n`,
    );
  } else if (health.models.length > 0 && !health.models.includes(config.model)) {
    process.stdout.write(
      `${ansi.dim(`Server models: ${sanitizeTerminalText(health.models.join(", "))}`)}\n\n`,
    );
  }

  const paths = getPaths();
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
    history: session.config.persistSession ? readHistory(paths.historyFile) : [],
    terminal: Boolean(process.stdin.isTTY),
  });

  const renderer = new StreamRenderer({ showFullThinking: session.config.showFullThinking });
  let activeController: AbortController | null = null;
  let lastSigintAt = 0;

  rl.on("SIGINT", () => {
    if (activeController) {
      activeController.abort();
      process.stdout.write(`\n${ansi.yellow("(interrupting turn...)")}\n`);
      return;
    }
    const now = Date.now();
    if (now - lastSigintAt < 1500) {
      rl.close();
      return;
    }
    lastSigintAt = now;
    process.stdout.write(`\n${ansi.dim("Press Ctrl+C again or Ctrl+D to exit.")}\n`);
    rl.prompt();
  });

  const approveTool = async (req: ApprovalRequest): Promise<ApprovalDecision> => {
    renderer.flush();
    const preview = buildPreviewForApproval(session.workspaceRoot, req, {
      allowSecrets: session.config.allowSecrets,
    });
    if (preview) process.stdout.write(`${preview}\n`);
    const canAlways = req.risk === "low" && req.toolName !== "bash";
    const promptText = canAlways
      ? `${ansi.cyan("Allow?")} [y]es / [a]lways (${req.toolName}) / [N]o / feedback: `
      : req.risk === "high"
        ? `${ansi.red("Allow?")} [y]es / [N]o / feedback: `
        : `${ansi.yellow("Allow?")} [y]es / [N]o / feedback: `;
    const answer = await promptLine(rl, promptText);
    return evaluateApprovalAnswer(answer, req.toolName, req.risk);
  };

  const callbacks = {
    onThinking: (t: string) => renderer.onThinking(t),
    onContent: (t: string) => renderer.onContent(t),
    onToolStart: (name: string, args: Record<string, unknown>) => renderer.printToolStart(name, args),
    onToolResult: (_name: string, res: { ok: boolean; output: string; summary: string }) =>
      renderer.printToolResult(res),
    onTurnEnd: (metrics: Parameters<StreamRenderer["printFooter"]>[0]) => {
      renderer.flush();
      renderer.printFooter(metrics, session.config.contextWindow);
    },
    onTodosChange: (items: Parameters<typeof renderTodoList>[0]) => {
      if (items.length > 0) {
        process.stdout.write(`${renderTodoList(items)}\n`);
      }
    },
    onCompact: (before: number, after: number) => {
      process.stdout.write(
        `${ansi.dim(`(compacted ${formatTokens(before)} -> ${formatTokens(after)} tokens)`)}\n`,
      );
    },
    onNotice: (msg: string) => process.stdout.write(`${ansi.yellow(sanitizeTerminalText(msg))}\n`),
    approveTool,
  };

  const executePrompt = async (text: string): Promise<void> => {
    activeController = new AbortController();
    renderer.resetTurn();
    try {
      await session.runPrompt(text, callbacks, activeController.signal);
    } catch (err) {
      renderer.flush();
      if (activeController.signal.aborted) {
        process.stdout.write(`${ansi.yellow("Turn aborted.")}\n\n`);
      } else {
        process.stdout.write(
          `${ansi.red(`Error: ${sanitizeTerminalText(err instanceof Error ? err.message : String(err))}`)}\n\n`,
        );
      }
    } finally {
      activeController = null;
    }
  };

  if (opts.initialPrompt) {
    await executePrompt(opts.initialPrompt);
  }

  let closed = false;
  rl.on("close", () => {
    closed = true;
  });

  while (!closed) {
    const modeTag = session.config.mode === "plan" ? ansi.cyan(" [plan]") : "";
    const line = await new Promise<string | null>((resolve) => {
      if (closed) {
        resolve(null);
        return;
      }
      const onClose = () => resolve(null);
      rl.once("close", onClose);
      rl.question(`${ansi.bold(ansi.cyan("qcode"))}${modeTag}${ansi.dim(">")} `, (ans) => {
        rl.removeListener("close", onClose);
        resolve(ans);
      });
    });

    if (line === null) break;
    const trimmed = line.trim();
    if (!trimmed) continue;

    if (session.config.persistSession) {
      appendHistory(paths.historyFile, trimmed);
    }

    if (trimmed.startsWith("/")) {
      const result = await handleSlashCommand(trimmed, session, callbacks, {
        setShowFullThinking: (val) => renderer.setShowFullThinking(val),
        confirm: async (question) => {
          const ans = (await promptLine(rl, question)).trim().toLowerCase();
          return ans === "y" || ans === "yes";
        },
      });
      if (result.exit) break;
      if (result.forwardPrompt) {
        await executePrompt(result.forwardPrompt);
      }
      continue;
    }

    await executePrompt(trimmed);
  }

  rl.close();
  process.stdout.write(`${ansi.dim("Goodbye.")}\n`);
  return 0;
}