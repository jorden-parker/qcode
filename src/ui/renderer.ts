import type { QCodeConfig, TodoItem, ToolResult, TurnMetrics } from "../types.ts";
import { ansi, formatDuration, formatTokens, sanitizeTerminalText } from "./ansi.ts";

export interface BannerInfo {
  config: QCodeConfig;
  workspace: string;
  profileLabel: string;
  sessionId: string;
  online?: boolean;
}

export function printBanner(info: BannerInfo): void {
  const { config, workspace, profileLabel, sessionId, online } = info;
  const statusDot =
    online === undefined ? ansi.dim("○") : online ? ansi.green("●") : ansi.yellow("◐");

  const lines = [
    `${ansi.bold(ansi.cyan("qcode"))} ${ansi.dim("v0.1.0")}  ${statusDot} ${config.backend} ${ansi.dim("·")} ${ansi.bold(sanitizeTerminalText(config.model))}`,
    `${ansi.dim("profile:")} ${sanitizeTerminalText(profileLabel)}  ${ansi.dim("·")}  ${ansi.dim("ctx:")} ${formatTokens(config.contextWindow)}  ${ansi.dim("·")}  ${ansi.dim("think:")} ${config.effort}  ${ansi.dim("·")}  ${ansi.dim("mode:")} ${config.mode}`,
    `${ansi.dim("workspace:")} ${sanitizeTerminalText(workspace)}  ${ansi.dim("·")}  ${ansi.dim("session:")} ${sessionId.slice(0, 8)}`,
  ];
  const width = Math.max(...lines.map((l) => l.replace(/\x1b\[[0-9;]*m/g, "").length)) + 2;
  const top = ansi.dim(`╭${"─".repeat(width)}╮`);
  const bottom = ansi.dim(`╰${"─".repeat(width)}╯`);
  process.stdout.write(`${top}\n`);
  for (const line of lines) {
    const visible = line.replace(/\x1b\[[0-9;]*m/g, "").length;
    const pad = " ".repeat(Math.max(0, width - visible - 1));
    process.stdout.write(`${ansi.dim("│")} ${line}${pad}${ansi.dim("│")}\n`);
  }
  process.stdout.write(`${bottom}\n`);
  process.stdout.write(
    `${ansi.dim("Type a task or /help. Commands: /plan, /fast, /deep, /undo, /verify, /compact.")}\n\n`,
  );
}

export function formatInlineMarkdown(line: string): string {
  if (!ansi.enabled()) return line;
  if (line.startsWith("### ")) return ansi.bold(ansi.cyan(line));
  if (line.startsWith("## ")) return ansi.bold(ansi.cyan(line));
  if (line.startsWith("# ")) return ansi.bold(ansi.magenta(line));
  return line
    .replace(/`([^`]+)`/g, (_, code: string) => ansi.cyan(code))
    .replace(/\*\*([^*]+)\*\*/g, (_, bold: string) => ansi.bold(bold));
}

export class StreamRenderer {
  private readonly out: NodeJS.WriteStream;
  private readonly isTty: boolean;
  private showFullThinking: boolean;

  private thinkingActive = false;
  private thinkingChars = 0;
  private thinkingLines = 1;
  private thinkingTail = "";
  private thinkingHeaderPrinted = false;

  private contentStarted = false;
  private contentLineBuf = "";
  private inCodeBlock = false;
  private spinnerIdx = 0;
  private readonly spinner = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

  constructor(opts: { out?: NodeJS.WriteStream; showFullThinking?: boolean } = {}) {
    this.out = opts.out ?? process.stdout;
    this.isTty = Boolean(this.out.isTTY);
    this.showFullThinking = opts.showFullThinking ?? false;
  }

  setShowFullThinking(value: boolean): void {
    this.showFullThinking = value;
  }

  resetTurn(): void {
    this.thinkingActive = false;
    this.thinkingChars = 0;
    this.thinkingLines = 1;
    this.thinkingTail = "";
    this.thinkingHeaderPrinted = false;
    this.contentStarted = false;
    this.contentLineBuf = "";
    this.inCodeBlock = false;
  }

  onThinking(text: string): void {
    const clean = sanitizeTerminalText(text);
    if (!clean) return;
    if (!this.thinkingActive) {
      this.thinkingActive = true;
      if (this.showFullThinking && !this.thinkingHeaderPrinted) {
        this.thinkingHeaderPrinted = true;
        this.out.write(ansi.dim("┌─ thinking\n"));
      }
    }
    this.thinkingChars += clean.length;
    for (let i = 0; i < clean.length; i++) {
      if (clean[i] === "\n") this.thinkingLines++;
    }

    if (this.showFullThinking) {
      this.out.write(ansi.dim(clean));
      return;
    }

    if (!this.isTty) return;

    const combined = (this.thinkingTail + clean).replace(/\s+/g, " ");
    this.thinkingTail = combined.slice(-56);
    const frame = this.spinner[this.spinnerIdx++ % this.spinner.length] ?? "·";
    const status = `${ansi.dim(`${frame} thinking (${this.thinkingLines} lines, ~${formatTokens(this.thinkingChars / 3.8)} tok)`)} ${ansi.gray(this.thinkingTail)}`;
    this.out.write(`\r\x1b[2K${status}`);
  }

  private finishThinking(): void {
    if (!this.thinkingActive) return;
    this.thinkingActive = false;
    if (this.showFullThinking) {
      this.out.write(ansi.dim("\n└─\n"));
    } else if (this.isTty) {
      this.out.write(
        `\r\x1b[2K${ansi.dim(`∴ thought (${this.thinkingLines} lines, ~${formatTokens(this.thinkingChars / 3.8)} tok)`)}\n`,
      );
    }
  }

  onContent(text: string): void {
    const clean = sanitizeTerminalText(text);
    if (!clean) return;
    if (this.thinkingActive) this.finishThinking();
    if (!this.contentStarted) {
      this.contentStarted = true;
    }

    if (!ansi.enabled()) {
      this.out.write(clean);
      return;
    }

    this.contentLineBuf += clean;
    let newlineIdx = this.contentLineBuf.indexOf("\n");
    while (newlineIdx !== -1) {
      const line = this.contentLineBuf.slice(0, newlineIdx);
      this.contentLineBuf = this.contentLineBuf.slice(newlineIdx + 1);
      this.writeFormattedLine(line, true);
      newlineIdx = this.contentLineBuf.indexOf("\n");
    }
  }

  private writeFormattedLine(line: string, newline: boolean): void {
    const suffix = newline ? "\n" : "";
    if (line.trimStart().startsWith("```")) {
      this.inCodeBlock = !this.inCodeBlock;
      this.out.write(ansi.dim(line) + suffix);
      return;
    }
    if (this.inCodeBlock) {
      this.out.write(ansi.cyan(line) + suffix);
      return;
    }
    this.out.write(formatInlineMarkdown(line) + suffix);
  }

  flush(): void {
    if (this.thinkingActive) this.finishThinking();
    if (this.contentLineBuf.length > 0) {
      this.writeFormattedLine(this.contentLineBuf, false);
      this.contentLineBuf = "";
    }
    if (this.contentStarted) {
      this.out.write("\n");
      this.contentStarted = false;
    }
  }

  printToolStart(name: string, args: Record<string, unknown>): void {
    this.flush();
    const detail = summarizeToolArgs(name, args);
    this.out.write(`${ansi.cyan("▸")} ${ansi.bold(name)}${detail ? ` ${ansi.dim(detail)}` : ""}\n`);
  }

  printToolResult(result: ToolResult): void {
    const mark = result.ok ? ansi.green("✓") : ansi.red("✗");
    const safeSummary = sanitizeTerminalText(result.summary);
    this.out.write(`  ${mark} ${result.ok ? ansi.dim(safeSummary) : ansi.red(safeSummary)}\n`);
  }

  printFooter(metrics: TurnMetrics, contextWindow: number): void {
    const ctxPct = contextWindow > 0 ? Math.round((metrics.promptTokens / contextWindow) * 100) : 0;
    const cacheStr = metrics.promptTokens > 0 ? `${Math.round(metrics.cacheHitRate * 100)}%` : "n/a";
    const speedStr = metrics.tokensPerSec > 0 ? `${Math.round(metrics.tokensPerSec)} tok/s` : "n/a";
    const line = [
      `effort: ${metrics.effort}`,
      `TTFT ${formatDuration(metrics.ttftMs)}`,
      speedStr,
      `cache ${cacheStr}`,
      `ctx ${formatTokens(metrics.promptTokens)}/${formatTokens(contextWindow)} (${ctxPct}%)`,
    ].join(" | ");
    this.out.write(`${ansi.dim(`[${line}]`)}\n\n`);
  }
}

export function summarizeToolArgs(name: string, args: Record<string, unknown>): string {
  const str = (k: string): string =>
    typeof args[k] === "string" ? sanitizeTerminalText(args[k]) : "";
  switch (name) {
    case "read_file": {
      const p = str("path");
      const offset = typeof args.offset === "number" ? args.offset : undefined;
      const limit = typeof args.limit === "number" ? args.limit : undefined;
      if (offset && limit) return `${p} (${offset}–${offset + limit - 1})`;
      if (offset) return `${p} (from ${offset})`;
      return p;
    }
    case "edit_file":
    case "multi_edit":
    case "write_file":
      return str("path");
    case "glob":
      return str("pattern") + (str("path") ? ` in ${str("path")}` : "");
    case "grep":
      return `"${str("pattern")}"${str("path") ? ` in ${str("path")}` : ""}`;
    case "bash": {
      const cmd = str("command").replace(/\s+/g, " ");
      return cmd.length > 72 ? `${cmd.slice(0, 69)}...` : cmd;
    }
    case "repo_map":
      return str("path") || ".";
    case "git_inspect":
      return `${str("action") || "status"}${str("path") ? ` ${str("path")}` : ""}`;
    case "todo_write": {
      const items = Array.isArray(args.items) ? args.items.length : 0;
      return `${items} items`;
    }
    case "explore": {
      const q = str("question");
      return q.length > 64 ? `${q.slice(0, 61)}...` : q;
    }
    default:
      return "";
  }
}

export function renderTodoList(items: TodoItem[]): string {
  if (items.length === 0) return ansi.dim("(no tasks)");
  return items
    .map((item) => {
      const mark =
        item.status === "completed"
          ? ansi.green("☑")
          : item.status === "in_progress"
            ? ansi.cyan("◐")
            : ansi.dim("☐");
      const cleanContent = sanitizeTerminalText(item.content);
      const label = item.status === "completed" ? ansi.dim(cleanContent) : cleanContent;
      return `${mark} ${label}`;
    })
    .join("\n");
}
