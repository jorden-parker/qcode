import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import type { UndoManager } from "../agent/undo.ts";
import type { LocalLlmClient } from "../llm/client.ts";
import { repairJsonArgs } from "../llm/parser.ts";
import type { ChatMessage, TodoItem, ToolResult, ToolSchema } from "../types.ts";
import { createUnifiedDiff } from "../ui/diff.ts";
import { findClosestMatch } from "./fuzzy.ts";
import { buildRepoMap, listWorkspaceFiles } from "./repo-map.ts";
import {
  buildSafeEnv,
  buildSafeGitEnv,
  canonicalizeWorkspaceRoot,
  filterSecretDiffHunks,
  isProtectedWorkspaceWritePath,
  isSecretPath,
  resolveWorkspacePath,
  SAFE_GIT_CONFIG_ARGS,
  SECRET_RG_EXCLUDE_GLOBS,
} from "./security.ts";

const MAX_TEXT_FILE_BYTES = 10 * 1024 * 1024;
const MAX_CAPTURE_BYTES = 512 * 1024;
const CAPTURE_HEAD_BYTES = 16 * 1024;
const CAPTURE_TAIL_BYTES = 32 * 1024;

export const READ_ONLY_TOOLS = new Set([
  "read_file",
  "glob",
  "grep",
  "repo_map",
  "git_inspect",
  "explore",
]);

export interface ToolContext {
  workspaceRoot: string;
  allowSecrets: boolean;
  keepEnv: boolean;
  undo: UndoManager;
  getTodos: () => TodoItem[];
  setTodos: (items: TodoItem[]) => void;
  client?: LocalLlmClient;
  fastModel?: string;
  signal?: AbortSignal;
}

export const TOOL_SCHEMAS: ToolSchema[] = [
  {
    type: "function",
    function: {
      name: "read_file",
      description: "Read a workspace file with line numbers (default 250 lines, 12 KB cap).",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string", description: "Relative or workspace-contained path." },
          offset: { type: "number", description: "1-based start line (default 1)." },
          limit: { type: "number", description: "Max lines to read (default 250, max 1000)." },
        },
        required: ["path"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "edit_file",
      description: "Replace an exact string in an existing file. Read the file first.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string", description: "File path to modify." },
          old_string: { type: "string", description: "Exact existing text to match." },
          new_string: { type: "string", description: "Replacement text." },
          replace_all: { type: "boolean", description: "Replace all occurrences (default false)." },
        },
        required: ["path", "old_string", "new_string"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "multi_edit",
      description: "Apply multiple exact edits to one file atomically (all succeed or none written).",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string", description: "File path to modify." },
          edits: {
            type: "array",
            items: {
              type: "object",
              properties: {
                old_string: { type: "string" },
                new_string: { type: "string" },
                replace_all: { type: "boolean" },
              },
              required: ["old_string", "new_string"],
            },
          },
        },
        required: ["path", "edits"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "write_file",
      description: "Create a new file or overwrite an existing file (creates parent directories).",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          content: { type: "string" },
        },
        required: ["path", "content"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "glob",
      description: "List workspace files matching a glob pattern (e.g. 'src/**/*.ts').",
      parameters: {
        type: "object",
        properties: {
          pattern: { type: "string" },
          path: { type: "string", description: "Optional subdirectory filter." },
          limit: { type: "number", description: "Max files returned (default 200)." },
        },
        required: ["pattern"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "grep",
      description: "Search file contents by regex (uses ripgrep when available).",
      parameters: {
        type: "object",
        properties: {
          pattern: { type: "string" },
          path: { type: "string" },
          glob: { type: "string", description: "Optional file glob filter, e.g. '*.ts'." },
          case_insensitive: { type: "boolean" },
          files_only: { type: "boolean" },
          context: { type: "number", description: "Lines of context around matches." },
          limit: { type: "number", description: "Max output lines (default 100)." },
        },
        required: ["pattern"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "bash",
      description: "Run a shell command in the workspace (timeout default 60s, max 300s).",
      parameters: {
        type: "object",
        properties: {
          command: { type: "string" },
          timeout_ms: { type: "number" },
          cwd: { type: "string", description: "Optional subdirectory within workspace." },
        },
        required: ["command"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "repo_map",
      description: "Return a compact structural map of files and top-level symbols.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string", description: "Optional subdirectory." },
          max_files: { type: "number", description: "Max files (default 160)." },
        },
      },
    },
  },
  {
    type: "function",
    function: {
      name: "git_inspect",
      description: "Read-only git inspection (status, diff, log, or blame).",
      parameters: {
        type: "object",
        properties: {
          action: { type: "string", enum: ["status", "diff", "log", "blame"] },
          path: { type: "string" },
          staged: { type: "boolean" },
          limit: { type: "number" },
        },
        required: ["action"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "todo_write",
      description: "Replace the session task checklist to track multi-step work.",
      parameters: {
        type: "object",
        properties: {
          items: {
            type: "array",
            items: {
              type: "object",
              properties: {
                id: { type: "string" },
                content: { type: "string" },
                status: { type: "string", enum: ["pending", "in_progress", "completed"] },
              },
              required: ["id", "content", "status"],
            },
          },
        },
        required: ["items"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "explore",
      description:
        "Run a focused read-only sub-loop (max 8 turns, low effort) to answer a codebase question without bloating the main context.",
      parameters: {
        type: "object",
        properties: {
          question: { type: "string" },
          path: { type: "string", description: "Optional subdirectory focus." },
        },
        required: ["question"],
      },
    },
  },
];

export const READ_ONLY_SCHEMAS: ToolSchema[] = TOOL_SCHEMAS.filter(
  (s) => s.function.name !== "explore" && READ_ONLY_TOOLS.has(s.function.name),
);

function globToRegex(pattern: string): RegExp {
  const normalized = pattern.replace(/\\/g, "/").replace(/^\.\//, "");
  let re = "^";
  for (let i = 0; i < normalized.length; i++) {
    const ch = normalized[i]!;
    if (ch === "*") {
      if (normalized[i + 1] === "*") {
        if (normalized[i + 2] === "/") {
          re += "(?:.*/)?";
          i += 2;
        } else {
          re += ".*";
          i += 1;
        }
      } else {
        re += "[^/]*";
      }
    } else if (ch === "?") {
      re += "[^/]";
    } else if (".+^${}()|[]\\".includes(ch)) {
      re += `\\${ch}`;
    } else {
      re += ch;
    }
  }
  re += "$";
  return new RegExp(re);
}

function findMatchLineNumbers(content: string, needle: string): number[] {
  const lines: number[] = [];
  if (!needle) return lines;
  let idx = content.indexOf(needle);
  while (idx !== -1) {
    const lineNum = content.slice(0, idx).split("\n").length;
    lines.push(lineNum);
    idx = content.indexOf(needle, idx + Math.max(1, needle.length));
  }
  return lines;
}

function countOccurrences(content: string, needle: string): number {
  if (!needle) return 0;
  let count = 0;
  let idx = content.indexOf(needle);
  while (idx !== -1) {
    count++;
    idx = content.indexOf(needle, idx + needle.length);
  }
  return count;
}

function capHeadTail(text: string, headBytes = 4096, tailBytes = 8192): string {
  if (text.length <= headBytes + tailBytes + 64) return text;
  const omitted = text.length - headBytes - tailBytes;
  return `${text.slice(0, headBytes)}\n... (${omitted} bytes omitted) ...\n${text.slice(-tailBytes)}`;
}

function isLikelyBinary(buf: Buffer): boolean {
  const check = Math.min(buf.length, 4096);
  for (let i = 0; i < check; i++) {
    if (buf[i] === 0) return true;
  }
  return false;
}

function assertNotSecret(relPath: string, allowSecrets: boolean): void {
  if (!allowSecrets && isSecretPath(relPath)) {
    throw new Error(
      `Refusing to access secret file "${relPath}". Pass --allow-secrets only if intended.`,
    );
  }
}

function assertWritablePath(relPath: string): void {
  const blocked = isProtectedWorkspaceWritePath(relPath);
  if (blocked) {
    throw new Error(blocked);
  }
}

function createBoundedStreamCollector() {
  let totalBytes = 0;
  let headBuf = Buffer.alloc(0);
  let tailBuf = Buffer.alloc(0);
  let truncated = false;

  return {
    push(chunk: Buffer): void {
      totalBytes += chunk.length;
      if (!truncated && totalBytes <= MAX_CAPTURE_BYTES) {
        headBuf = Buffer.concat([headBuf, chunk]);
        return;
      }
      if (!truncated) {
        truncated = true;
        const combined = Buffer.concat([headBuf, chunk]);
        headBuf = combined.subarray(0, CAPTURE_HEAD_BYTES);
        tailBuf = combined.subarray(Math.max(CAPTURE_HEAD_BYTES, combined.length - CAPTURE_TAIL_BYTES));
        return;
      }
      const nextTail = Buffer.concat([tailBuf, chunk]);
      tailBuf =
        nextTail.length > CAPTURE_TAIL_BYTES
          ? nextTail.subarray(nextTail.length - CAPTURE_TAIL_BYTES)
          : nextTail;
    },
    text(): string {
      if (!truncated) return headBuf.toString("utf8");
      const omitted = Math.max(0, totalBytes - headBuf.length - tailBuf.length);
      return `${headBuf.toString("utf8")}\n... (${omitted} bytes omitted) ...\n${tailBuf.toString("utf8")}`;
    },
  };
}

function killChildProcessGroup(child: ReturnType<typeof spawn>, signal: NodeJS.Signals): void {
  if (process.platform !== "win32" && child.pid) {
    try {
      process.kill(-child.pid, signal);
      return;
    } catch {
      // Fall through to direct child kill.
    }
  }
  try {
    child.kill(signal);
  } catch {
    // Process already exited.
  }
}

function extractRgLinePath(line: string, filesOnly: boolean): string {
  if (filesOnly) return line;
  const match = line.match(/^(.*?)(?::\d+:|-\d+-|--)/);
  return match?.[1] ?? line;
}

export async function runReadFile(args: Record<string, unknown>, ctx: ToolContext): Promise<ToolResult> {
  const inputPath = typeof args.path === "string" ? args.path : "";
  const { absPath, relPath } = resolveWorkspacePath(ctx.workspaceRoot, inputPath);
  assertNotSecret(relPath, ctx.allowSecrets);

  if (!fs.existsSync(absPath)) {
    return { ok: false, output: `File not found: ${relPath}`, summary: `not found: ${relPath}` };
  }
  const stat = fs.statSync(absPath);
  if (stat.isDirectory()) {
    return { ok: false, output: `"${relPath}" is a directory.`, summary: `is a directory: ${relPath}` };
  }
  if (!stat.isFile()) {
    return { ok: false, output: `"${relPath}" is not a regular file.`, summary: `not a regular file: ${relPath}` };
  }
  if (stat.size > MAX_TEXT_FILE_BYTES) {
    return {
      ok: false,
      output: `File "${relPath}" is too large (${Math.round(stat.size / (1024 * 1024))} MB; max 10 MB).`,
      summary: `file too large: ${relPath}`,
    };
  }

  const rawBuf = fs.readFileSync(absPath);
  if (isLikelyBinary(rawBuf)) {
    return { ok: false, output: `Cannot read binary file: ${relPath}`, summary: `binary file: ${relPath}` };
  }

  const offset = Math.max(1, Math.floor(typeof args.offset === "number" ? args.offset : 1));
  const limit = Math.min(1000, Math.max(1, Math.floor(typeof args.limit === "number" ? args.limit : 250)));
  const lines = rawBuf.toString("utf8").split("\n");
  const slice = lines.slice(offset - 1, offset - 1 + limit);

  let output = "";
  let emittedLines = 0;
  let truncatedByBytes = false;
  for (let i = 0; i < slice.length; i++) {
    const formatted = `${offset + i}\t${slice[i] ?? ""}`;
    if (output.length + formatted.length + 1 > 12_288 && emittedLines > 0) {
      truncatedByBytes = true;
      break;
    }
    output += (emittedLines > 0 ? "\n" : "") + formatted;
    emittedLines++;
  }

  const hasMore = offset - 1 + emittedLines < lines.length;
  if (hasMore) {
    const nextOffset = offset + emittedLines;
    output += `\n... (${lines.length - (offset - 1 + emittedLines)} more lines; call read_file with offset=${nextOffset}${truncatedByBytes ? " [byte cap]" : ""})`;
  }

  return {
    ok: true,
    output: output || "(empty file)",
    summary: `${emittedLines} lines${hasMore ? ` of ${lines.length}` : ""}`,
  };
}

function leadingIndent(line: string): string {
  const m = line.match(/^[ \t]*/);
  return m?.[0] ?? "";
}

function tryIndentNormalizedMatch(
  content: string,
  oldStr: string,
  newStr: string,
  relPath: string,
):
  | { kind: "none" }
  | { kind: "duplicate"; error: string }
  | { kind: "matched"; next: string } {
  const contentLines = content.split("\n");
  const oldLines = oldStr.split("\n");
  if (oldLines.length === 0 || oldLines.length > contentLines.length) return { kind: "none" };
  if (oldLines.every((l) => l.trim() === "")) return { kind: "none" };

  const matches: number[] = [];
  for (let start = 0; start <= contentLines.length - oldLines.length; start++) {
    let allEqual = true;
    for (let i = 0; i < oldLines.length; i++) {
      if ((contentLines[start + i] ?? "").trim() !== (oldLines[i] ?? "").trim()) {
        allEqual = false;
        break;
      }
    }
    if (allEqual) matches.push(start);
  }

  if (matches.length === 0) return { kind: "none" };
  if (matches.length > 1) {
    return {
      kind: "duplicate",
      error: `old_string matched ${matches.length} times (ignoring indentation) in ${relPath} (lines ${matches.map((m) => m + 1).join(", ")}). Provide more surrounding context.`,
    };
  }

  const start = matches[0]!;
  const firstNonEmptyIdx = oldLines.findIndex((l) => l.trim().length > 0);
  const fileIndent = leadingIndent(contentLines[start + firstNonEmptyIdx] ?? "");
  const oldIndent = leadingIndent(oldLines[firstNonEmptyIdx] ?? "");

  const reindented = newStr.split("\n").map((line) => {
    if (line.trim().length === 0) return line;
    const stripped = oldIndent && line.startsWith(oldIndent) ? line.slice(oldIndent.length) : line;
    return fileIndent + stripped;
  });

  const nextLines = [
    ...contentLines.slice(0, start),
    ...reindented,
    ...contentLines.slice(start + oldLines.length),
  ];
  return { kind: "matched", next: nextLines.join("\n") };
}

function applySingleEdit(
  content: string,
  relPath: string,
  oldStr: string,
  newStr: string,
  replaceAll: boolean,
): { ok: true; next: string; replacements: number; indentNormalized?: boolean } | { ok: false; error: string } {
  if (!oldStr) {
    return { ok: false, error: "old_string must not be empty." };
  }
  const occurrences = countOccurrences(content, oldStr);
  if (occurrences === 0) {
    if (!replaceAll) {
      const normalized = tryIndentNormalizedMatch(content, oldStr, newStr, relPath);
      if (normalized.kind === "matched") {
        return { ok: true, next: normalized.next, replacements: 1, indentNormalized: true };
      }
      if (normalized.kind === "duplicate") {
        return { ok: false, error: normalized.error };
      }
    }
    const closest = findClosestMatch(content, oldStr);
    const hint = closest
      ? `\nClosest match (lines ${closest.startLine}-${closest.endLine}, similarity ${closest.score}):\n${closest.snippet}`
      : "";
    return {
      ok: false,
      error: `old_string not found in ${relPath}.${hint}`,
    };
  }
  if (occurrences > 1 && !replaceAll) {
    const lines = findMatchLineNumbers(content, oldStr);
    return {
      ok: false,
      error: `old_string matched ${occurrences} times in ${relPath} (lines ${lines.join(", ")}). Provide more surrounding context or set replace_all=true.`,
    };
  }
  const next = replaceAll ? content.split(oldStr).join(newStr) : content.replace(oldStr, () => newStr);
  return { ok: true, next, replacements: replaceAll ? occurrences : 1 };
}

export async function runEditFile(args: Record<string, unknown>, ctx: ToolContext): Promise<ToolResult> {
  const inputPath = typeof args.path === "string" ? args.path : "";
  const oldStr = typeof args.old_string === "string" ? args.old_string : "";
  const newStr = typeof args.new_string === "string" ? args.new_string : "";
  const replaceAll = Boolean(args.replace_all);

  const { absPath, relPath } = resolveWorkspacePath(ctx.workspaceRoot, inputPath);
  assertWritablePath(relPath);
  assertNotSecret(relPath, ctx.allowSecrets);

  if (!fs.existsSync(absPath)) {
    return { ok: false, output: `File not found: ${relPath}`, summary: `not found: ${relPath}` };
  }
  const stat = fs.statSync(absPath);
  if (!stat.isFile()) {
    return { ok: false, output: `"${relPath}" is not a regular file.`, summary: `not a regular file: ${relPath}` };
  }
  if (stat.size > MAX_TEXT_FILE_BYTES) {
    return {
      ok: false,
      output: `File "${relPath}" is too large to edit (${Math.round(stat.size / (1024 * 1024))} MB; max 10 MB).`,
      summary: `file too large: ${relPath}`,
    };
  }

  const original = fs.readFileSync(absPath, "utf8");
  const applied = applySingleEdit(original, relPath, oldStr, newStr, replaceAll);
  if (!applied.ok) {
    return { ok: false, output: applied.error, summary: `no match in ${relPath}` };
  }

  ctx.undo.recordBeforeWrite(absPath);
  fs.writeFileSync(absPath, applied.next, "utf8");
  const diff = createUnifiedDiff(relPath, original, applied.next);
  const normTag = applied.indentNormalized ? " (indent-normalized)" : "";

  return {
    ok: true,
    output: diff || `Updated ${relPath} (${applied.replacements} replacement(s), no textual delta).`,
    summary: `edited ${relPath} (${applied.replacements} replacement${applied.replacements === 1 ? "" : "s"})${normTag}`,
    diff,
    mutated: true,
  };
}

export async function runMultiEdit(args: Record<string, unknown>, ctx: ToolContext): Promise<ToolResult> {
  const inputPath = typeof args.path === "string" ? args.path : "";
  const editsRaw = args.edits;
  if (!Array.isArray(editsRaw) || editsRaw.length === 0) {
    return { ok: false, output: "edits must be a non-empty array.", summary: "invalid edits" };
  }

  const { absPath, relPath } = resolveWorkspacePath(ctx.workspaceRoot, inputPath);
  assertWritablePath(relPath);
  assertNotSecret(relPath, ctx.allowSecrets);

  if (!fs.existsSync(absPath)) {
    return { ok: false, output: `File not found: ${relPath}`, summary: `not found: ${relPath}` };
  }
  const stat = fs.statSync(absPath);
  if (!stat.isFile()) {
    return { ok: false, output: `"${relPath}" is not a regular file.`, summary: `not a regular file: ${relPath}` };
  }
  if (stat.size > MAX_TEXT_FILE_BYTES) {
    return {
      ok: false,
      output: `File "${relPath}" is too large to edit (${Math.round(stat.size / (1024 * 1024))} MB; max 10 MB).`,
      summary: `file too large: ${relPath}`,
    };
  }

  const original = fs.readFileSync(absPath, "utf8");
  let working = original;
  let totalReplacements = 0;
  let anyIndentNormalized = false;

  for (let i = 0; i < editsRaw.length; i++) {
    const entry = editsRaw[i] as Record<string, unknown> | undefined;
    const oldStr = typeof entry?.old_string === "string" ? entry.old_string : "";
    const newStr = typeof entry?.new_string === "string" ? entry.new_string : "";
    const replaceAll = Boolean(entry?.replace_all);
    const applied = applySingleEdit(working, relPath, oldStr, newStr, replaceAll);
    if (!applied.ok) {
      return {
        ok: false,
        output: `multi_edit aborted (no changes written). Edit #${i + 1} failed: ${applied.error}`,
        summary: `edit #${i + 1} failed (aborted)`,
      };
    }
    working = applied.next;
    totalReplacements += applied.replacements;
    if (applied.indentNormalized) anyIndentNormalized = true;
  }

  ctx.undo.recordBeforeWrite(absPath);
  fs.writeFileSync(absPath, working, "utf8");
  const diff = createUnifiedDiff(relPath, original, working);
  const normTag = anyIndentNormalized ? " (indent-normalized)" : "";

  return {
    ok: true,
    output: diff || `Applied ${editsRaw.length} edits to ${relPath}.`,
    summary: `applied ${editsRaw.length} edits (${totalReplacements} replacements) to ${relPath}${normTag}`,
    diff,
    mutated: true,
  };
}

export async function runWriteFile(args: Record<string, unknown>, ctx: ToolContext): Promise<ToolResult> {
  const inputPath = typeof args.path === "string" ? args.path : "";
  const content = typeof args.content === "string" ? args.content : "";
  const { absPath, relPath } = resolveWorkspacePath(ctx.workspaceRoot, inputPath);
  assertWritablePath(relPath);
  assertNotSecret(relPath, ctx.allowSecrets);

  const existed = fs.existsSync(absPath);
  let previous = "";
  if (existed) {
    const stat = fs.statSync(absPath);
    if (!stat.isFile()) {
      return { ok: false, output: `"${relPath}" is not a regular file.`, summary: `not a regular file: ${relPath}` };
    }
    if (stat.size <= MAX_TEXT_FILE_BYTES) {
      previous = fs.readFileSync(absPath, "utf8");
    }
  }
  ctx.undo.recordBeforeWrite(absPath);
  fs.mkdirSync(path.dirname(absPath), { recursive: true });
  fs.writeFileSync(absPath, content, "utf8");

  const diff = createUnifiedDiff(relPath, previous, content);
  const lineCount = content.split("\n").length;

  return {
    ok: true,
    output: existed ? diff || `Overwrote ${relPath} (identical content).` : `Created ${relPath} (${lineCount} lines).`,
    summary: `${existed ? "overwrote" : "created"} ${relPath} (${lineCount} lines)`,
    diff,
    mutated: true,
  };
}

export async function runGlob(args: Record<string, unknown>, ctx: ToolContext): Promise<ToolResult> {
  const pattern = typeof args.pattern === "string" ? args.pattern : "";
  if (!pattern) return { ok: false, output: "pattern is required.", summary: "missing pattern" };

  const subdir = typeof args.path === "string" && args.path.trim() ? args.path.trim() : "";
  const normalizedSub = subdir
    ? resolveWorkspacePath(ctx.workspaceRoot, subdir).relPath.replace(/\\/g, "/").replace(/^\.$/, "")
    : "";
  const limit = Math.min(500, Math.max(1, Math.floor(typeof args.limit === "number" ? args.limit : 200)));
  const re = globToRegex(pattern);
  const files = listWorkspaceFiles(ctx.workspaceRoot, 5000, {
    allowSecrets: ctx.allowSecrets,
    keepEnv: ctx.keepEnv,
  });

  const matches: string[] = [];
  for (const rel of files) {
    if (!ctx.allowSecrets && isSecretPath(rel)) continue;
    let candidate = rel;
    if (normalizedSub) {
      if (!rel.startsWith(`${normalizedSub}/`)) continue;
      candidate = rel.slice(normalizedSub.length + 1);
    }
    if (re.test(candidate) || re.test(rel)) {
      matches.push(rel);
      if (matches.length >= limit) break;
    }
  }

  return {
    ok: true,
    output: matches.length > 0 ? matches.join("\n") : "(no files matched)",
    summary: `${matches.length} file${matches.length === 1 ? "" : "s"}`,
  };
}

function hasRipgrep(): boolean {
  try {
    execFileSync("rg", ["--version"], { stdio: "ignore" });
    return true;
  } catch {
    return false;
  }
}

export async function runGrep(args: Record<string, unknown>, ctx: ToolContext): Promise<ToolResult> {
  const pattern = typeof args.pattern === "string" ? args.pattern : "";
  if (!pattern) return { ok: false, output: "pattern is required.", summary: "missing pattern" };

  const target =
    typeof args.path === "string" && args.path.trim()
      ? resolveWorkspacePath(ctx.workspaceRoot, args.path.trim())
      : { absPath: canonicalizeWorkspaceRoot(ctx.workspaceRoot), relPath: "." };
  const targetRel = target.relPath;
  assertNotSecret(targetRel, ctx.allowSecrets);

  if (fs.existsSync(target.absPath)) {
    const stat = fs.statSync(target.absPath);
    if (!stat.isDirectory() && !stat.isFile()) {
      return {
        ok: false,
        output: `"${targetRel}" is not a regular file or directory.`,
        summary: `unsupported path: ${targetRel}`,
      };
    }
  }

  const limit = Math.min(500, Math.max(1, Math.floor(typeof args.limit === "number" ? args.limit : 100)));
  const caseInsensitive = Boolean(args.case_insensitive);
  const filesOnly = Boolean(args.files_only);
  const contextLines =
    typeof args.context === "number" && args.context > 0 ? Math.min(10, Math.floor(args.context)) : 0;
  const globFilter = typeof args.glob === "string" ? args.glob.trim() : "";

  if (hasRipgrep()) {
    const rgArgs = ["--no-heading", "--line-number", "--color=never"];
    if (caseInsensitive) rgArgs.push("-i");
    if (filesOnly) rgArgs.push("-l");
    if (contextLines > 0 && !filesOnly) rgArgs.push("-C", String(contextLines));
    if (globFilter) rgArgs.push("--glob", globFilter);
    if (!ctx.allowSecrets) {
      for (const excludeGlob of SECRET_RG_EXCLUDE_GLOBS) {
        rgArgs.push("--glob", excludeGlob);
      }
    }
    rgArgs.push("--", pattern, targetRel);

    try {
      const stdout = execFileSync("rg", rgArgs, {
        cwd: ctx.workspaceRoot,
        env: buildSafeEnv(ctx.keepEnv),
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
        maxBuffer: 8 * 1024 * 1024,
        timeout: 15_000,
      });
      const lines = stdout
        .split("\n")
        .filter(Boolean)
        .filter((line) => {
          if (ctx.allowSecrets) return true;
          if (line === "--") return true;
          const filePart = extractRgLinePath(line, filesOnly);
          return !isSecretPath(filePart);
        });
      const shown = lines.slice(0, limit);
      const truncated = lines.length > limit;
      return {
        ok: true,
        output:
          shown.join("\n") + (truncated ? `\n... (${lines.length - limit} more lines omitted)` : ""),
        summary: `${lines.length} match line${lines.length === 1 ? "" : "s"}`,
      };
    } catch (err) {
      const execErr = err as { status?: number; stderr?: string; message?: string };
      if (execErr.status === 1) {
        return { ok: true, output: "(no matches)", summary: "0 matches" };
      }
      return {
        ok: false,
        output: execErr.stderr?.trim() || execErr.message || "grep failed",
        summary: "grep error",
      };
    }
  }

  // Pure-Node fallback when ripgrep is unavailable.
  if (pattern.length > 500) {
    return {
      ok: false,
      output: "Regex pattern is too long for fallback grep (max 500 chars).",
      summary: "pattern too long",
    };
  }
  let regex: RegExp;
  try {
    regex = new RegExp(pattern, caseInsensitive ? "i" : "");
  } catch (err) {
    return { ok: false, output: `Invalid regex: ${err instanceof Error ? err.message : String(err)}`, summary: "invalid regex" };
  }

  const deadline = Date.now() + 5000;
  const globRe = globFilter ? globToRegex(globFilter) : null;
  const files = listWorkspaceFiles(ctx.workspaceRoot, 3000, {
    allowSecrets: ctx.allowSecrets,
    keepEnv: ctx.keepEnv,
  });
  const outLines: string[] = [];

  for (const rel of files) {
    if (outLines.length >= limit) break;
    if (Date.now() > deadline) {
      outLines.push("... (grep fallback timed out after 5s)");
      break;
    }
    if (targetRel !== "." && rel !== targetRel && !rel.startsWith(`${targetRel}/`)) continue;
    if (!ctx.allowSecrets && isSecretPath(rel)) continue;
    if (globRe && !globRe.test(rel) && !globRe.test(path.basename(rel))) continue;

    let abs: string;
    try {
      const resolved = resolveWorkspacePath(ctx.workspaceRoot, rel);
      if (!ctx.allowSecrets && isSecretPath(resolved.relPath)) continue;
      abs = resolved.absPath;
    } catch {
      continue;
    }
    let buf: Buffer;
    try {
      const stat = fs.statSync(abs);
      if (!stat.isFile() || stat.size > 1024 * 1024) continue;
      buf = fs.readFileSync(abs);
    } catch {
      continue;
    }
    if (isLikelyBinary(buf)) continue;

    const fileLines = buf.toString("utf8").split("\n");
    for (let i = 0; i < fileLines.length; i++) {
      if (Date.now() > deadline) break;
      if (regex.test(fileLines[i] ?? "")) {
        if (filesOnly) {
          outLines.push(rel);
          break;
        }
        outLines.push(`${rel}:${i + 1}:${fileLines[i] ?? ""}`);
        if (outLines.length >= limit) break;
      }
    }
  }

  return {
    ok: true,
    output: outLines.length > 0 ? outLines.join("\n") : "(no matches)",
    summary: `${outLines.length} match${outLines.length === 1 ? "" : "es"}`,
  };
}

export async function runBash(args: Record<string, unknown>, ctx: ToolContext): Promise<ToolResult> {
  const command = typeof args.command === "string" ? args.command : "";
  if (!command.trim()) return { ok: false, output: "command is required.", summary: "empty command" };

  const timeoutMs = Math.min(300_000, Math.max(1000, Math.floor(typeof args.timeout_ms === "number" ? args.timeout_ms : 60_000)));
  const cwd =
    typeof args.cwd === "string" && args.cwd.trim()
      ? resolveWorkspacePath(ctx.workspaceRoot, args.cwd.trim()).absPath
      : ctx.workspaceRoot;

  const shell = fs.existsSync("/bin/zsh") ? "/bin/zsh" : "/bin/sh";
  const shellArg = shell.endsWith("zsh") ? "-fc" : "-c";

  return await new Promise<ToolResult>((resolve) => {
    const stdoutCollector = createBoundedStreamCollector();
    const stderrCollector = createBoundedStreamCollector();
    let timedOut = false;
    let aborted = false;

    const child = spawn(shell, [shellArg, command], {
      cwd,
      env: buildSafeEnv(ctx.keepEnv),
      stdio: ["ignore", "pipe", "pipe"],
      detached: process.platform !== "win32",
    });

    const timer = setTimeout(() => {
      timedOut = true;
      killChildProcessGroup(child, "SIGTERM");
      setTimeout(() => killChildProcessGroup(child, "SIGKILL"), 2000).unref();
    }, timeoutMs);

    const onAbort = () => {
      aborted = true;
      killChildProcessGroup(child, "SIGTERM");
      setTimeout(() => killChildProcessGroup(child, "SIGKILL"), 1500).unref();
    };
    ctx.signal?.addEventListener("abort", onAbort, { once: true });

    child.stdout?.on("data", (d: Buffer) => {
      stdoutCollector.push(d);
    });
    child.stderr?.on("data", (d: Buffer) => {
      stderrCollector.push(d);
    });

    child.on("close", (code) => {
      clearTimeout(timer);
      ctx.signal?.removeEventListener("abort", onAbort);
      const stdout = stdoutCollector.text();
      const stderr = stderrCollector.text();
      const combined = [stdout.trimEnd(), stderr.trimEnd() ? `[stderr]\n${stderr.trimEnd()}` : ""]
        .filter(Boolean)
        .join("\n");
      const capped = capHeadTail(combined || "(no output)");
      if (aborted) {
        resolve({ ok: false, output: `Command aborted.\n${capped}`, summary: "aborted", mutated: true });
      } else if (timedOut) {
        resolve({
          ok: false,
          output: `Command timed out after ${timeoutMs}ms.\n${capped}`,
          summary: `timed out (${Math.round(timeoutMs / 1000)}s)`,
          mutated: true,
        });
      } else if (code === 0) {
        resolve({ ok: true, output: capped, summary: "exit 0", mutated: true });
      } else {
        resolve({ ok: false, output: `Exit code ${code}\n${capped}`, summary: `exit ${code}`, mutated: true });
      }
    });

    child.on("error", (err) => {
      clearTimeout(timer);
      ctx.signal?.removeEventListener("abort", onAbort);
      resolve({ ok: false, output: err.message, summary: "spawn error" });
    });
  });
}

export async function runRepoMap(args: Record<string, unknown>, ctx: ToolContext): Promise<ToolResult> {
  const subdir =
    typeof args.path === "string" && args.path.trim()
      ? resolveWorkspacePath(ctx.workspaceRoot, args.path.trim()).relPath
      : undefined;
  const maxFiles = typeof args.max_files === "number" ? Math.min(400, Math.max(10, Math.floor(args.max_files))) : 160;
  const map = buildRepoMap(ctx.workspaceRoot, {
    subdir: subdir === "." ? undefined : subdir,
    maxFiles,
    allowSecrets: ctx.allowSecrets,
    keepEnv: ctx.keepEnv,
  });
  const lines = map.split("\n").length;
  return { ok: true, output: map, summary: `${lines} entries` };
}

export async function runGitInspect(args: Record<string, unknown>, ctx: ToolContext): Promise<ToolResult> {
  const action = typeof args.action === "string" ? args.action : "status";
  const targetRel =
    typeof args.path === "string" && args.path.trim()
      ? resolveWorkspacePath(ctx.workspaceRoot, args.path.trim()).relPath
      : undefined;
  if (targetRel) {
    assertNotSecret(targetRel, ctx.allowSecrets);
  }
  const limit = typeof args.limit === "number" ? Math.min(50, Math.max(1, Math.floor(args.limit))) : 15;

  let gitArgs: string[];
  switch (action) {
    case "status":
      gitArgs = [...SAFE_GIT_CONFIG_ARGS, "status", "-sb"];
      break;
    case "diff":
      gitArgs = [
        ...SAFE_GIT_CONFIG_ARGS,
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        ...(args.staged ? ["--staged"] : []),
        ...(targetRel ? ["--", targetRel] : []),
      ];
      break;
    case "log":
      gitArgs = [
        ...SAFE_GIT_CONFIG_ARGS,
        "log",
        "--oneline",
        "-n",
        String(limit),
        ...(targetRel ? ["--", targetRel] : []),
      ];
      break;
    case "blame":
      if (!targetRel) return { ok: false, output: "path is required for git blame.", summary: "missing path" };
      gitArgs = [
        ...SAFE_GIT_CONFIG_ARGS,
        "blame",
        "-L",
        `1,${Math.min(200, limit > 15 ? limit : 120)}`,
        "--",
        targetRel,
      ];
      break;
    default:
      return { ok: false, output: `Unknown git_inspect action: "${action}"`, summary: "invalid action" };
  }

  try {
    const rawOut = execFileSync("git", gitArgs, {
      cwd: ctx.workspaceRoot,
      env: buildSafeGitEnv(ctx.keepEnv),
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
      maxBuffer: 4 * 1024 * 1024,
      timeout: 15_000,
    });
    const out = action === "diff" ? filterSecretDiffHunks(rawOut, ctx.allowSecrets) : rawOut;
    const capped = capHeadTail(out.trim() || "(clean / empty output)");
    return { ok: true, output: capped, summary: `git ${action}` };
  } catch (err) {
    const execErr = err as { stderr?: string; message?: string };
    return {
      ok: false,
      output: execErr.stderr?.trim() || execErr.message || `git ${action} failed`,
      summary: `git ${action} failed`,
    };
  }
}

export async function runTodoWrite(args: Record<string, unknown>, ctx: ToolContext): Promise<ToolResult> {
  if (!Array.isArray(args.items)) {
    return { ok: false, output: "items must be an array.", summary: "invalid items" };
  }
  const items: TodoItem[] = [];
  for (const raw of args.items) {
    const entry = raw as Record<string, unknown> | undefined;
    const id = typeof entry?.id === "string" ? entry.id : String(items.length + 1);
    const content = typeof entry?.content === "string" ? entry.content.trim() : "";
    const status =
      entry?.status === "in_progress" || entry?.status === "completed" ? entry.status : "pending";
    if (content) items.push({ id, content, status });
  }
  ctx.setTodos(items);
  const done = items.filter((i) => i.status === "completed").length;
  return {
    ok: true,
    output: `Updated todo list (${done}/${items.length} completed).`,
    summary: `${done}/${items.length} completed`,
  };
}

export async function runExplore(args: Record<string, unknown>, ctx: ToolContext): Promise<ToolResult> {
  const question = typeof args.question === "string" ? args.question.trim() : "";
  if (!question) {
    return { ok: false, output: "question is required.", summary: "missing question" };
  }
  if (!ctx.client) {
    return { ok: false, output: "LLM client unavailable for explore sub-loop.", summary: "unavailable" };
  }

  let scope = "";
  if (typeof args.path === "string" && args.path.trim()) {
    const resolved = resolveWorkspacePath(ctx.workspaceRoot, args.path.trim());
    assertNotSecret(resolved.relPath, ctx.allowSecrets);
    scope = ` Focus on "${resolved.relPath}".`;
  }
  const messages: ChatMessage[] = [
    {
      role: "system",
      content:
        "You are a fast read-only codebase explorer. Use read_file, glob, grep, repo_map, and git_inspect to answer the question accurately and concisely. Cite file paths and line numbers. Do not suggest speculative code that you did not read.",
    },
    { role: "user", content: `${question}${scope}` },
  ];

  const maxTurns = 8;
  for (let turn = 0; turn < maxTurns; turn++) {
    const response = await ctx.client.streamChat(
      {
        model: ctx.fastModel,
        messages,
        tools: READ_ONLY_SCHEMAS,
        effort: "low",
        effortReason: "explore sub-loop",
        maxTokens: 2048,
      },
      {},
      ctx.signal,
    );
    messages.push(response.message);

    if (response.toolCalls.length === 0) {
      return {
        ok: true,
        output: response.content || "(explorer produced no answer)",
        summary: `explored in ${turn + 1} turn${turn === 0 ? "" : "s"}`,
      };
    }

    for (const call of response.toolCalls) {
      const name = call.function.name;
      if (!READ_ONLY_TOOLS.has(name) || name === "explore") {
        messages.push({
          role: "tool",
          tool_call_id: call.id,
          name,
          content: `Tool "${name}" is not available in read-only explore mode.`,
        });
        continue;
      }
      const parsedArgs = repairJsonArgs(call.function.arguments);
      const res = await executeTool(name, parsedArgs, ctx);
      messages.push({
        role: "tool",
        tool_call_id: call.id,
        name,
        content: res.output,
      });
    }
  }

  return {
    ok: true,
    output: "Explore reached the 8-turn limit before finishing. Narrow the question or path and try again.",
    summary: "hit 8-turn limit",
  };
}

export async function executeTool(
  name: string,
  args: Record<string, unknown>,
  ctx: ToolContext,
): Promise<ToolResult> {
  if (typeof args.__parseError === "string") {
    return {
      ok: false,
      output: `Malformed JSON arguments for ${name}: ${args.__parseError}. Please resend valid JSON.`,
      summary: "invalid JSON args",
    };
  }

  try {
    switch (name) {
      case "read_file":
        return await runReadFile(args, ctx);
      case "edit_file":
        return await runEditFile(args, ctx);
      case "multi_edit":
        return await runMultiEdit(args, ctx);
      case "write_file":
        return await runWriteFile(args, ctx);
      case "glob":
        return await runGlob(args, ctx);
      case "grep":
        return await runGrep(args, ctx);
      case "bash":
        return await runBash(args, ctx);
      case "repo_map":
        return await runRepoMap(args, ctx);
      case "git_inspect":
        return await runGitInspect(args, ctx);
      case "todo_write":
        return await runTodoWrite(args, ctx);
      case "explore":
        return await runExplore(args, ctx);
      default:
        return { ok: false, output: `Unknown tool: "${name}"`, summary: `unknown tool: ${name}` };
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return { ok: false, output: msg, summary: msg.slice(0, 80) };
  }
}
