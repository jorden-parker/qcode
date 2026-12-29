import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { getPaths, isEffortMode, isPermissionMode } from "../config.ts";
import { buildRepoMap } from "../tools/repo-map.ts";
import {
  buildSafeGitEnv,
  filterSecretDiffHunks,
  isSecretPath,
  resolveWorkspacePath,
  SAFE_GIT_CONFIG_ARGS,
} from "../tools/security.ts";
import { detectProjectChecks, runProjectChecks } from "../tools/verify.ts";
import { ansi, formatDuration, formatTokens, renderBar } from "../ui/ansi.ts";
import { formatColoredDiff } from "../ui/diff.ts";
import { renderTodoList } from "../ui/renderer.ts";
import type { AgentCallbacks, AgentSession } from "./loop.ts";
import { listSessions, loadSession } from "./session.ts";

export interface SlashCommandResult {
  handled: boolean;
  exit?: boolean;
  forwardPrompt?: string;
}

const MAX_COMMAND_FILE_BYTES = 128 * 1024;

export interface CustomCommandOptions {
  env?: NodeJS.ProcessEnv;
  trustRepo?: boolean;
  allowSecrets?: boolean;
}

function readCommandTemplate(filePath: string): string | null {
  try {
    if (!fs.existsSync(filePath)) return null;
    const stat = fs.statSync(filePath);
    if (!stat.isFile() || stat.size > MAX_COMMAND_FILE_BYTES) return null;
    return fs.readFileSync(filePath, "utf8").trim();
  } catch {
    return null;
  }
}

export function loadCustomCommand(
  name: string,
  argsText: string,
  workspaceRoot: string,
  optsOrEnv: CustomCommandOptions | NodeJS.ProcessEnv = process.env,
): string | null {
  const safeName = name.replace(/[^a-zA-Z0-9_-]/g, "");
  if (!safeName) return null;

  const isOptionsObj =
    typeof optsOrEnv === "object" &&
    optsOrEnv !== null &&
    ("trustRepo" in optsOrEnv || "allowSecrets" in optsOrEnv || "env" in optsOrEnv);
  const env = isOptionsObj ? (optsOrEnv as CustomCommandOptions).env ?? process.env : (optsOrEnv as NodeJS.ProcessEnv);
  const trustRepo = isOptionsObj ? Boolean((optsOrEnv as CustomCommandOptions).trustRepo) : false;
  const allowSecrets = isOptionsObj ? Boolean((optsOrEnv as CustomCommandOptions).allowSecrets) : false;

  const { configDir } = getPaths(env);

  // User-global custom commands always take precedence over repository commands.
  const userTemplate = readCommandTemplate(path.join(configDir, "commands", `${safeName}.md`));
  if (userTemplate !== null) {
    return userTemplate.includes("$ARGUMENTS")
      ? userTemplate.replaceAll("$ARGUMENTS", argsText)
      : argsText
        ? `${userTemplate}\n\n${argsText}`
        : userTemplate;
  }

  if (!trustRepo) return null;

  const repoCandidates = [
    path.join(".qcode", "commands", `${safeName}.md`),
    path.join(".claude", "commands", `${safeName}.md`),
  ];

  for (const rel of repoCandidates) {
    try {
      const resolved = resolveWorkspacePath(workspaceRoot, rel);
      if (!allowSecrets && isSecretPath(resolved.relPath)) continue;
      const template = readCommandTemplate(resolved.absPath);
      if (template === null) continue;
      return template.includes("$ARGUMENTS")
        ? template.replaceAll("$ARGUMENTS", argsText)
        : argsText
          ? `${template}\n\n${argsText}`
          : template;
    } catch {
      continue;
    }
  }
  return null;
}

export async function handleSlashCommand(
  input: string,
  session: AgentSession,
  callbacks: AgentCallbacks,
  opts: {
    setShowFullThinking: (val: boolean) => void;
    signal?: AbortSignal;
    onResume?: (id: string) => void;
    confirm?: (prompt: string) => Promise<boolean>;
  },
): Promise<SlashCommandResult> {
  const trimmed = input.trim();
  if (!trimmed.startsWith("/")) return { handled: false };

  const spaceIdx = trimmed.indexOf(" ");
  const cmd = (spaceIdx === -1 ? trimmed.slice(1) : trimmed.slice(1, spaceIdx)).toLowerCase();
  const arg = spaceIdx === -1 ? "" : trimmed.slice(spaceIdx + 1).trim();

  const print = (line: string) => process.stdout.write(`${line}\n`);

  switch (cmd) {
    case "help": {
      print(ansi.bold("Slash commands:"));
      print("  /help                Show this help");
      print("  /mode <mode>         Set permission mode: default | accept-edits | plan | yolo");
      print("  /plan                Shortcut for /mode plan (read-only planning)");
      print("  /think <effort>      Set effort: auto | off | low | medium | high | xhigh");
      print("  /fast                Shortcut for /think low");
      print("  /deep                Shortcut for /think high");
      print("  /thinking            Toggle showing full thinking trace vs collapsed summary");
      print("  /trust [on|off]      Show or toggle trusting repo instructions/commands");
      print("  /compact             Summarize older turns to free context window");
      print("  /clear               Reset conversation history");
      print("  /undo                Revert all file edits from the last agent turn");
      print("  /diff                Show git diff of workspace changes");
      print("  /verify              Auto-detect and run project typecheck/lint/tests");
      print("  /map [subdir]        Print compact repository structure and symbols");
      print("  /model [id]          Show or switch the active model id");
      print("  /status              Show session stats, cache hit rate, context bar, todos");
      print("  /sessions            List saved sessions for this workspace");
      print("  /resume [--any] <id> Load a saved session by id prefix");
      print("  /exit, /quit         Exit qcode");
      return { handled: true };
    }
    case "exit":
    case "quit":
      return { handled: true, exit: true };
    case "trust": {
      const lower = arg.toLowerCase();
      if (!lower) {
        print(`Repo trust: ${ansi.bold(session.config.trustRepo ? "on" : "off")}`);
        return { handled: true };
      }
      if (lower === "on" || lower === "true" || lower === "1") {
        session.config.trustRepo = true;
        print(ansi.yellow("Repo trust enabled for this session (instructions/commands/verify allowed)."));
      } else if (lower === "off" || lower === "false" || lower === "0") {
        session.config.trustRepo = false;
        print(ansi.cyan("Repo trust disabled for this session."));
      } else {
        print(ansi.red(`Unknown /trust argument "${arg}". Expected: on or off.`));
      }
      return { handled: true };
    }
    case "plan":
      session.setMode("plan");
      print(ansi.cyan("Permission mode set to plan (read-only)."));
      return { handled: true };
    case "mode": {
      if (!arg) {
        print(`Current mode: ${ansi.bold(session.config.mode)}`);
        return { handled: true };
      }
      if (!isPermissionMode(arg)) {
        print(ansi.red(`Unknown mode "${arg}". Expected: default, accept-edits, plan, or yolo.`));
        return { handled: true };
      }
      session.setMode(arg);
      print(ansi.cyan(`Permission mode set to ${arg}.`));
      return { handled: true };
    }
    case "fast":
      session.setEffort("low");
      print(ansi.cyan("Effort set to low."));
      return { handled: true };
    case "deep":
      session.setEffort("high");
      print(ansi.cyan("Effort set to high."));
      return { handled: true };
    case "think": {
      if (!arg) {
        print(`Current effort mode: ${ansi.bold(session.config.effort)}`);
        return { handled: true };
      }
      if (!isEffortMode(arg)) {
        print(ansi.red(`Unknown effort "${arg}". Expected: auto, off, low, medium, high, or xhigh.`));
        return { handled: true };
      }
      session.setEffort(arg);
      print(ansi.cyan(`Effort mode set to ${arg}.`));
      return { handled: true };
    }
    case "thinking": {
      session.config.showFullThinking = !session.config.showFullThinking;
      opts.setShowFullThinking(session.config.showFullThinking);
      print(
        ansi.cyan(
          `Full thinking trace: ${session.config.showFullThinking ? "shown" : "collapsed"}.`,
        ),
      );
      return { handled: true };
    }
    case "clear":
      session.clear();
      print(ansi.dim("Conversation cleared (system prompt kept intact for warm KV cache)."));
      return { handled: true };
    case "compact": {
      const res = await session.compact(callbacks, opts.signal);
      if (res.compacted) {
        print(
          ansi.green(
            `Compacted context: ${formatTokens(res.beforeTokens)} -> ${formatTokens(res.afterTokens)} tokens.`,
          ),
        );
      } else {
        print(ansi.dim("Nothing to compact yet."));
      }
      return { handled: true };
    }
    case "undo": {
      const res = session.undo.undoLast(session.workspaceRoot);
      if (!res.undone) {
        print(ansi.dim("Nothing to undo."));
        return { handled: true };
      }
      print(ansi.green(`Reverted turn "${res.label ?? "edit"}":`));
      for (const f of res.restored) print(`  restored ${f}`);
      for (const f of res.deleted) print(`  deleted  ${f}`);
      return { handled: true };
    }
    case "diff": {
      try {
        const rawDiff = execFileSync(
          "git",
          [...SAFE_GIT_CONFIG_ARGS, "diff", "--no-ext-diff", "--no-textconv"],
          {
            cwd: session.workspaceRoot,
            env: buildSafeGitEnv(session.config.keepEnv),
            encoding: "utf8",
            stdio: ["ignore", "pipe", "pipe"],
            timeout: 10_000,
          },
        );
        const diff = filterSecretDiffHunks(rawDiff, session.config.allowSecrets);
        print(diff.trim() ? formatColoredDiff(diff, 140) : ansi.dim("(no unstaged changes)"));
      } catch (err) {
        print(ansi.red(err instanceof Error ? err.message : String(err)));
      }
      return { handled: true };
    }
    case "verify": {
      const checks = detectProjectChecks(session.workspaceRoot);
      if (checks.length === 0) {
        print(ansi.dim("No standard verification commands detected."));
        return { handled: true };
      }
      if (opts.confirm && !session.config.trustRepo) {
        const list = checks.map((c) => `  - ${c.name}: ${c.command}`).join("\n");
        const ok = await opts.confirm(
          `${ansi.yellow("Untrusted repo:")} /verify will execute:\n${list}\nProceed? [y/N]: `,
        );
        if (!ok) {
          print(ansi.dim("Verification cancelled."));
          return { handled: true };
        }
      }
      print(ansi.dim(`Running ${checks.length} check(s)...`));
      const outcomes = await runProjectChecks(session.workspaceRoot, checks, {
        keepEnv: session.config.keepEnv,
        signal: opts.signal,
      });
      for (const o of outcomes) {
        const badge = o.ok ? ansi.green("PASS") : ansi.red("FAIL");
        print(`${badge} ${ansi.bold(o.name)} (${o.command}) · ${formatDuration(o.durationMs)}`);
        if (!o.ok && o.output) {
          print(ansi.dim(o.output.split("\n").slice(0, 20).join("\n")));
        }
      }
      return { handled: true };
    }
    case "map": {
      print(
        buildRepoMap(session.workspaceRoot, {
          subdir: arg || undefined,
          allowSecrets: session.config.allowSecrets,
          keepEnv: session.config.keepEnv,
        }),
      );
      return { handled: true };
    }
    case "model": {
      if (!arg) {
        print(`Active model: ${ansi.bold(session.config.model)} (${session.config.backend})`);
      } else {
        session.config.model = arg;
        print(ansi.cyan(`Switched active model to ${arg}.`));
      }
      return { handled: true };
    }
    case "status": {
      const s = session.stats;
      const cachePct = s.promptTokens > 0 ? Math.round((s.cachedTokens / s.promptTokens) * 100) : 0;
      const avgTps =
        s.decodeSamples.length > 0
          ? Math.round(s.decodeSamples.reduce((a, b) => a + b, 0) / s.decodeSamples.length)
          : 0;
      const ctxRatio =
        session.config.contextWindow > 0 ? s.lastPromptTokens / session.config.contextWindow : 0;
      print(ansi.bold("Session status"));
      print(`  id:       ${session.id}`);
      print(`  model:    ${session.config.model} (${session.config.backend})`);
      print(`  mode:     ${session.config.mode}  |  effort: ${session.config.effort}  |  trust: ${session.config.trustRepo ? "on" : "off"}`);
      print(`  turns:    ${s.turns}  |  avg decode: ${avgTps > 0 ? `${avgTps} tok/s` : "n/a"}`);
      print(`  cache:    ${cachePct}% hit (${formatTokens(s.cachedTokens)}/${formatTokens(s.promptTokens)})`);
      print(`  context:  ${renderBar(ctxRatio)} ${formatTokens(s.lastPromptTokens)}/${formatTokens(session.config.contextWindow)} (${Math.round(ctxRatio * 100)}%)`);
      print(`  undo:     ${session.undo.depth()} revertable turn(s)`);
      if (session.todos.length > 0) {
        print(ansi.bold("\nTasks:"));
        print(renderTodoList(session.todos));
      }
      return { handled: true };
    }
    case "sessions": {
      const list = listSessions(session.workspaceRoot);
      if (list.length === 0) {
        print(ansi.dim("No saved sessions for this workspace."));
        return { handled: true };
      }
      for (const item of list.slice(0, 15)) {
        print(`${ansi.cyan(item.id.slice(0, 8))}  ${ansi.dim(item.updatedAt.slice(0, 16))}  ${item.title} ${ansi.dim(`(${item.messageCount} msgs)`)}`);
      }
      return { handled: true };
    }
    case "resume": {
      if (!arg) {
        print(ansi.red("Usage: /resume [--any] <session-id-or-prefix>"));
        return { handled: true };
      }
      const allowAny = arg.startsWith("--any ");
      const query = allowAny ? arg.slice(6).trim() : arg;
      if (!query) {
        print(ansi.red("Usage: /resume [--any] <session-id-or-prefix>"));
        return { handled: true };
      }
      const list = listSessions(allowAny ? undefined : session.workspaceRoot);
      const match = list.find((s) => s.id === query || s.id.startsWith(query));
      if (!match) {
        if (!allowAny) {
          const otherMatch = listSessions().find((s) => s.id === query || s.id.startsWith(query));
          if (otherMatch) {
            print(
              ansi.yellow(
                `Session "${otherMatch.id.slice(0, 8)}" belongs to another workspace (${otherMatch.workspace}). Run "/resume --any ${query}" if you intend to load it here.`,
              ),
            );
            return { handled: true };
          }
        }
        print(ansi.red(`No session found matching "${query}".`));
        return { handled: true };
      }
      const loaded = loadSession(match.id);
      if (!loaded) {
        print(ansi.red(`Failed to load session "${match.id}".`));
        return { handled: true };
      }
      session.messages = loaded.messages;
      opts.onResume?.(match.id);
      print(ansi.green(`Resumed session ${match.id.slice(0, 8)} (${loaded.messages.length} messages).`));
      return { handled: true };
    }
    default: {
      const custom = loadCustomCommand(cmd, arg, session.workspaceRoot, {
        trustRepo: session.config.trustRepo,
        allowSecrets: session.config.allowSecrets,
      });
      if (custom !== null) {
        return { handled: true, forwardPrompt: custom };
      }
      print(ansi.red(`Unknown command "/${cmd}". Type /help for available commands.`));
      return { handled: true };
    }
  }
}