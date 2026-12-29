import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import {
  buildSafeGitEnv,
  canonicalizeWorkspaceRoot,
  isSecretPath,
  resolveWorkspacePath,
  SAFE_GIT_CONFIG_ARGS,
} from "./security.ts";

const SKIP_DIRS = new Set([
  ".git",
  "node_modules",
  "dist",
  "build",
  ".venv",
  "venv",
  "target",
  "__pycache__",
  ".next",
  ".turbo",
  "coverage",
]);

export interface ListFilesOptions {
  keepEnv?: boolean;
  allowSecrets?: boolean;
}

function walkFiles(
  root: string,
  dir: string,
  out: string[],
  maxFiles: number,
  allowSecrets: boolean,
): void {
  if (out.length >= maxFiles) return;
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return;
  }
  entries.sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    if (out.length >= maxFiles) return;
    if (SKIP_DIRS.has(entry.name)) continue;
    if (entry.isSymbolicLink()) continue;
    const abs = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walkFiles(root, abs, out, maxFiles, allowSecrets);
    } else if (entry.isFile()) {
      const rel = path.relative(root, abs);
      if (!allowSecrets && isSecretPath(rel)) continue;
      out.push(rel);
    }
  }
}

export function listWorkspaceFiles(
  workspaceRoot: string,
  maxFiles = 2000,
  opts: ListFilesOptions = {},
): string[] {
  const allowSecrets = Boolean(opts.allowSecrets);
  const keepEnv = Boolean(opts.keepEnv);
  let root: string;
  try {
    root = canonicalizeWorkspaceRoot(workspaceRoot);
  } catch {
    root = path.resolve(workspaceRoot);
  }

  try {
    const output = execFileSync(
      "git",
      [...SAFE_GIT_CONFIG_ARGS, "ls-files", "--cached", "--others", "--exclude-standard"],
      {
        cwd: root,
        env: buildSafeGitEnv(keepEnv),
        encoding: "utf8",
        stdio: ["ignore", "pipe", "ignore"],
        maxBuffer: 8 * 1024 * 1024,
        timeout: 10_000,
      },
    );
    const files: string[] = [];
    for (const rawLine of output.split("\n")) {
      if (files.length >= maxFiles) break;
      const candidate = rawLine.trim();
      if (!candidate) continue;
      try {
        const resolved = resolveWorkspacePath(root, candidate);
        const norm = resolved.relPath.replace(/\\/g, "/");
        if (norm === ".git" || norm.startsWith(".git/")) continue;
        if (!allowSecrets && isSecretPath(resolved.relPath)) continue;
        if (!fs.existsSync(resolved.absPath)) continue;
        const stat = fs.statSync(resolved.absPath);
        if (!stat.isFile()) continue;
        files.push(resolved.relPath);
      } catch {
        // Skip symlinks escaping the workspace or invalid paths.
      }
    }
    if (files.length > 0) return files;
  } catch {
    // Fallback to filesystem walk for non-git folders.
  }

  const out: string[] = [];
  walkFiles(root, root, out, maxFiles, allowSecrets);
  return out;
}

const SYMBOL_PATTERNS: Record<string, RegExp[]> = {
  ts: [
    /^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)/,
    /^\s*(?:export\s+)?(?:abstract\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)/,
    /^\s*(?:export\s+)?interface\s+([A-Za-z_][A-Za-z0-9_]*)/,
    /^\s*(?:export\s+)?type\s+([A-Za-z_][A-Za-z0-9_]*)\s*=/,
    /^\s*(?:export\s+)?const\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>/,
  ],
  py: [
    /^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)/,
    /^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)/,
  ],
  go: [
    /^func\s+(?:\([^)]+\)\s*)?([A-Za-z_][A-Za-z0-9_]*)/,
    /^type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(?:struct|interface)\b/,
  ],
  rs: [
    /^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)/,
    /^\s*(?:pub\s+)?(?:struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)/,
    /^\s*impl(?:<[^>]+>)?\s+([A-Za-z_][A-Za-z0-9_]*)/,
  ],
  swift: [
    /^\s*(?:public|private|internal|open)?\s*(?:func|class|struct|enum|protocol)\s+([A-Za-z_][A-Za-z0-9_]*)/,
  ],
};

function patternsForExt(filePath: string): RegExp[] | null {
  const ext = path.extname(filePath).toLowerCase();
  if ([".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs"].includes(ext)) {
    return SYMBOL_PATTERNS.ts ?? null;
  }
  if (ext === ".py") return SYMBOL_PATTERNS.py ?? null;
  if (ext === ".go") return SYMBOL_PATTERNS.go ?? null;
  if (ext === ".rs") return SYMBOL_PATTERNS.rs ?? null;
  if (ext === ".swift") return SYMBOL_PATTERNS.swift ?? null;
  return null;
}

function extractSymbols(
  workspaceRoot: string,
  relPath: string,
  allowSecrets: boolean,
  maxSymbols = 8,
): string[] {
  const patterns = patternsForExt(relPath);
  if (!patterns) return [];
  let absPath: string;
  try {
    const resolved = resolveWorkspacePath(workspaceRoot, relPath);
    if (!allowSecrets && isSecretPath(resolved.relPath)) return [];
    absPath = resolved.absPath;
  } catch {
    return [];
  }
  let stat: fs.Stats;
  try {
    stat = fs.statSync(absPath);
  } catch {
    return [];
  }
  if (!stat.isFile() || stat.size > 256 * 1024) return [];
  let text: string;
  try {
    text = fs.readFileSync(absPath, "utf8");
  } catch {
    return [];
  }
  const seen = new Set<string>();
  const symbols: string[] = [];
  for (const line of text.split("\n")) {
    for (const re of patterns) {
      const m = line.match(re);
      const name = m?.[1];
      if (name && !seen.has(name)) {
        seen.add(name);
        symbols.push(name);
        if (symbols.length >= maxSymbols) return symbols;
      }
    }
  }
  return symbols;
}

export function buildRepoMap(
  workspaceRoot: string,
  opts: {
    subdir?: string;
    maxFiles?: number;
    maxChars?: number;
    allowSecrets?: boolean;
    keepEnv?: boolean;
  } = {},
): string {
  const maxFiles = opts.maxFiles ?? 160;
  const maxChars = opts.maxChars ?? 6000;
  const allowSecrets = Boolean(opts.allowSecrets);
  const allFiles = listWorkspaceFiles(workspaceRoot, 3000, {
    allowSecrets,
    keepEnv: opts.keepEnv,
  });
  const prefix = opts.subdir ? opts.subdir.replace(/\\/g, "/").replace(/^\/+|\/+$/g, "") : "";
  const filtered = prefix
    ? allFiles.filter((f) => f === prefix || f.startsWith(`${prefix}/`))
    : allFiles;

  if (filtered.length === 0) {
    return "(no matching files found)";
  }

  const shown = filtered.slice(0, maxFiles);
  const lines: string[] = [];
  let totalChars = 0;

  for (const rel of shown) {
    const syms = extractSymbols(workspaceRoot, rel, allowSecrets);
    const line = syms.length > 0 ? `${rel}: ${syms.join(", ")}` : rel;
    if (totalChars + line.length + 1 > maxChars) {
      lines.push(`... (${filtered.length - lines.length} more files omitted)`);
      break;
    }
    lines.push(line);
    totalChars += line.length + 1;
  }

  if (filtered.length > shown.length && !lines[lines.length - 1]?.startsWith("... (")) {
    lines.push(`... (${filtered.length - shown.length} more files omitted)`);
  }

  return lines.join("\n");
}