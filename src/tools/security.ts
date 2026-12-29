import fs from "node:fs";
import path from "node:path";

const MAX_SYMLINK_HOPS = 20;

export function canonicalizeWorkspaceRoot(workspaceRoot: string): string {
  return fs.realpathSync(path.resolve(workspaceRoot));
}

function isWithinRoot(canonicalRoot: string, candidate: string): boolean {
  const rel = path.relative(canonicalRoot, candidate);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

export function resolveWorkspacePath(
  workspaceRoot: string,
  inputPath: string,
): { absPath: string; relPath: string } {
  const root = canonicalizeWorkspaceRoot(workspaceRoot);
  if (inputPath.includes("\0")) {
    throw new Error(`Path "${inputPath}" contains invalid NUL byte.`);
  }
  const raw = inputPath.trim();
  if (!raw) {
    throw new Error("Path must not be empty.");
  }

  let current = path.isAbsolute(raw) ? path.resolve(raw) : path.resolve(root, raw);

  for (let hop = 0; hop <= MAX_SYMLINK_HOPS; hop++) {
    if (fs.existsSync(current)) {
      const resolved = fs.realpathSync(current);
      if (!isWithinRoot(root, resolved)) {
        throw new Error(`Path "${inputPath}" resolves outside workspace root (${root}).`);
      }
      const rel = path.relative(root, resolved) || ".";
      return { absPath: resolved, relPath: rel };
    }

    const currentStat = fs.lstatSync(current, { throwIfNoEntry: false });
    if (currentStat?.isSymbolicLink()) {
      const target = fs.readlinkSync(current);
      current = path.resolve(path.dirname(current), target);
      continue;
    }

    // Walk up to the deepest existing (or symlink) ancestor to catch dangling/chained directory symlinks.
    let ancestor = path.dirname(current);
    const tail: string[] = [path.basename(current)];
    let ancestorStat = fs.lstatSync(ancestor, { throwIfNoEntry: false });

    while (!ancestorStat) {
      const parent = path.dirname(ancestor);
      if (parent === ancestor) break;
      tail.unshift(path.basename(ancestor));
      ancestor = parent;
      ancestorStat = fs.lstatSync(ancestor, { throwIfNoEntry: false });
    }

    if (ancestorStat?.isSymbolicLink()) {
      const target = fs.readlinkSync(ancestor);
      current = path.join(path.resolve(path.dirname(ancestor), target), ...tail);
      continue;
    }

    let resolvedAncestor: string;
    try {
      resolvedAncestor = fs.realpathSync(ancestor);
    } catch {
      throw new Error(`Cannot resolve parent directory for "${inputPath}".`);
    }

    if (!isWithinRoot(root, resolvedAncestor)) {
      throw new Error(`Path "${inputPath}" escapes workspace root via "${ancestor}".`);
    }

    const finalAbs = path.join(resolvedAncestor, ...tail);
    if (!isWithinRoot(root, finalAbs)) {
      throw new Error(`Path "${inputPath}" resolves outside workspace root (${root}).`);
    }

    return { absPath: finalAbs, relPath: path.relative(root, finalAbs) || "." };
  }

  throw new Error(`Too many levels of symbolic links in "${inputPath}".`);
}

const SAFE_ENV_EXAMPLES = new Set([".env.example", ".env.sample", ".env.template", ".env.dist"]);

const SECRET_EXTENSIONS = [
  ".pem",
  ".key",
  ".p12",
  ".pfx",
  ".jks",
  ".keystore",
  ".kdbx",
  ".ppk",
  ".tfvars",
  ".tfstate",
  ".tfstate.backup",
];

const SECRET_BASENAMES = new Set([
  ".npmrc",
  ".netrc",
  ".pypirc",
  ".pgpass",
  ".my.cnf",
  ".git-credentials",
  ".vault-token",
  ".dockercfg",
  "credentials.json",
  "secrets.json",
  "secrets.yaml",
  "secrets.yml",
  "kubeconfig",
]);

const SSH_KEY_PREFIXES = ["id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", "id_xmss"];

export function isSecretPath(relPath: string): boolean {
  const lowerNorm = relPath.replace(/\\/g, "/").toLowerCase();
  const base = path.posix.basename(lowerNorm);
  if (SAFE_ENV_EXAMPLES.has(base)) return false;

  if (base === ".env" || base.startsWith(".env.")) return true;
  if (SECRET_EXTENSIONS.some((ext) => base.endsWith(ext))) return true;
  if (SSH_KEY_PREFIXES.some((prefix) => base.startsWith(prefix))) return true;
  if (SECRET_BASENAMES.has(base)) return true;
  if (
    base.endsWith(".json") &&
    (base.includes("service-account") || base.includes("service_account"))
  ) {
    return true;
  }

  if (lowerNorm.includes("/.aws/credentials") || lowerNorm === ".aws/credentials") return true;
  if (lowerNorm.includes("/.aws/config") || lowerNorm === ".aws/config") return true;
  if (lowerNorm.includes("/.ssh/") || lowerNorm.startsWith(".ssh/")) return true;
  if (lowerNorm.includes("/.kube/config") || lowerNorm === ".kube/config") return true;
  if (lowerNorm.includes("/.docker/config.json") || lowerNorm === ".docker/config.json") return true;
  if (lowerNorm.includes("/.config/gh/hosts.yml") || lowerNorm === ".config/gh/hosts.yml") return true;
  return false;
}

export const SECRET_RG_EXCLUDE_GLOBS: readonly string[] = [
  "!.env",
  "!.env.*",
  "!*.pem",
  "!*.key",
  "!*.p12",
  "!*.pfx",
  "!*.jks",
  "!*.keystore",
  "!*.kdbx",
  "!*.ppk",
  "!*.tfvars",
  "!*.tfstate",
  "!*.tfstate.backup",
  "!id_rsa*",
  "!id_ed25519*",
  "!id_ecdsa*",
  "!id_dsa*",
  "!id_xmss*",
  "!.npmrc",
  "!.netrc",
  "!.pypirc",
  "!.pgpass",
  "!.my.cnf",
  "!.git-credentials",
  "!.vault-token",
  "!.dockercfg",
  "!credentials.json",
  "!secrets.json",
  "!secrets.yaml",
  "!secrets.yml",
  "!kubeconfig",
  "!*service-account*.json",
  "!*service_account*.json",
  "!**/.aws/credentials",
  "!**/.aws/config",
  "!**/.ssh/**",
  "!**/.kube/config",
  "!**/.docker/config.json",
  "!**/.config/gh/hosts.yml",
];

export function isProtectedWorkspaceWritePath(relPath: string): string | null {
  const normalized = relPath.replace(/\\/g, "/").replace(/^\.\/+/, "").toLowerCase();
  if (normalized === ".git" || normalized.startsWith(".git/")) {
    return `Refusing to modify "${relPath}" (protected .git metadata).`;
  }
  if (normalized === ".qcode" || normalized.startsWith(".qcode/")) {
    return `Refusing to modify "${relPath}" (protected .qcode configuration).`;
  }
  if (normalized === ".claude" || normalized.startsWith(".claude/")) {
    return `Refusing to modify "${relPath}" (protected .claude configuration).`;
  }
  return null;
}

export const SAFE_GIT_CONFIG_ARGS: readonly string[] = [
  "-c",
  "core.fsmonitor=false",
  "-c",
  "core.pager=cat",
  "-c",
  "diff.external=",
  "-c",
  "core.sshCommand=false",
];

export function filterSecretDiffHunks(diffText: string, allowSecrets: boolean): string {
  if (allowSecrets || !diffText) return diffText;
  if (!diffText.includes("diff --git ")) return diffText;

  const parts = diffText.split(/^(?=diff --git )/m);
  const kept: string[] = [];

  for (const part of parts) {
    if (!part.startsWith("diff --git ")) {
      kept.push(part);
      continue;
    }
    const firstLineEnd = part.indexOf("\n");
    const header = firstLineEnd === -1 ? part : part.slice(0, firstLineEnd);
    const match = header.match(/^diff --git a\/(.+?) b\/(.+)$/);
    const pathA = match?.[1] ?? "";
    const pathB = match?.[2] ?? "";
    const secretTarget =
      (pathB && isSecretPath(pathB) ? pathB : "") || (pathA && isSecretPath(pathA) ? pathA : "");
    if (secretTarget) {
      kept.push(`[redacted secret diff: ${secretTarget}]\n`);
    } else {
      kept.push(part);
    }
  }

  return kept.join("");
}

export interface CommandRisk {
  risk: "low" | "medium" | "high";
  reasons: string[];
}

export function classifyBashCommand(command: string): CommandRisk {
  const reasons: string[] = [];
  const trimmed = command.trim();

  const highPatterns: Array<[RegExp, string]> = [
    [/(^|\s|;|&|\||\/|\\)sudo(\s|$)/, "uses sudo"],
    [/(^|\s|;|&|\|)doas(\s|$)/, "uses doas"],
    [/\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*|--recursive|--force)/, "recursive or forced deletion"],
    [/\bfind\b[^\n]*\s-delete\b/, "deletes files via find -delete"],
    [/\b(shred|srm)\b/, "secure file deletion"],
    [
      /\bgit\s+push\b[^\n]*(--force\b|-f\b|--force-with-lease\b|\s\+[A-Za-z0-9_./-]+|:\+)/,
      "force git push",
    ],
    [/\bgit\s+reset\s+--hard\b/, "hard git reset"],
    [/\bgit\s+clean\s+-[a-zA-Z]*f/, "destructive git clean"],
    [/\bgit\s+config\b[^\n]*(--global|--system)/, "modifies global or system git config"],
    [/\bchmod\s+(-R\s+)?(0?777|a\+rwx|\+s)\b/, "dangerous chmod permissions"],
    [/\bchown\b/, "changes file ownership"],
    [/\b(mkfs|fdisk|diskutil\s+erase)/, "disk formatting command"],
    [/\bdd\s+if=/, "raw dd disk write"],
    [
      /\b(curl|wget)\b[^|]*\|\s*(sh|bash|zsh|python3?|node|bun|perl|ruby)\b/,
      "pipes remote script into interpreter",
    ],
    [/\b(sh|bash|zsh)\s+<\(\s*(curl|wget)\b/, "executes remote script via process substitution"],
    [/\bbase64\b[^|]*\|\s*(sh|bash|zsh)\b/, "executes base64-decoded shell script"],
    [/(^|\s|;|&|\|)eval\s/, "uses shell eval"],
    [/\bsecurity\s+(find-|dump-|export|unlock|add-)/, "accesses macOS Keychain"],
    [/\blaunchctl\b/, "modifies macOS launchd services"],
    [/\bosascript\b/, "runs AppleScript"],
    [/\bpbpaste\b/, "reads clipboard contents"],
    [
      /(\.ssh(?:\/|$|[\s"';|&)])|\.aws\/credentials|\.npmrc\b|\.netrc\b|\bid_rsa\b|\bid_ed25519\b|credentials\.json\b|\.kube\/config\b)/i,
      "references secret or credential file",
    ],
    [
      /(^|[\s/"'=])\.env(?!\.(?:example|sample|template|dist)(?:$|[\s"';|&)]))(?:\.[a-z0-9_-]+)*($|[\s"';|&)])/i,
      "references .env secret file",
    ],
  ];

  for (const [re, reason] of highPatterns) {
    if (re.test(trimmed)) reasons.push(reason);
  }
  if (reasons.length > 0) return { risk: "high", reasons };

  const mediumPatterns: Array<[RegExp, string]> = [
    [
      /\b(curl|wget|nc|ncat|netcat|scp|sftp|rsync|ssh|ftp|telnet|dig|nslookup)\b/,
      "performs network or remote access",
    ],
    [/\b(python3?|node|bun|deno|perl|ruby|php)\s+(-c|-e|--eval)\b/, "executes inline script code"],
    [/\b(sh|bash|zsh)\s+-[a-zA-Z]*c\b/, "executes nested shell command"],
    [/(^|\s)\/(etc|usr|var|opt|Library|System|Users|private)\//, "references system or user path"],
    [/(^|\s)~\//, "references home directory"],
    [/(\$HOME\b|\$\{HOME\})/, "references HOME directory"],
    [/(^|\s|\/)\.\.\//, "references parent directory (../)"],
    [/\bnpx\b/, "executes remote/unpinned package via npx"],
    [/\b(npm|pnpm|bun|yarn)\s+(install|add|publish|exec|dlx)\b/, "modifies, runs, or publishes packages"],
    [/\b(pip|pip3|uv)\s+install\b/, "installs python packages"],
    [/\bbrew\s+(install|uninstall|upgrade|tap)\b/, "modifies Homebrew packages or taps"],
    [/\b(kill|killall|pkill)\b/, "terminates processes"],
    [/\bdefaults\s+write\b/, "modifies macOS defaults"],
    [/\bgit\s+config\b/, "modifies git configuration"],
  ];

  for (const [re, reason] of mediumPatterns) {
    if (re.test(trimmed)) reasons.push(reason);
  }
  if (reasons.length > 0) return { risk: "medium", reasons };

  return { risk: "low", reasons: [] };
}

const EXACT_SAFE_ENV_KEYS = new Set([
  "PATH",
  "HOME",
  "USER",
  "LOGNAME",
  "SHELL",
  "TERM",
  "TMPDIR",
  "TZ",
  "LANG",
  "FORCE_COLOR",
  "NO_COLOR",
  "CI",
]);

export function buildSafeEnv(keepEnv: boolean, source: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  if (keepEnv) return { ...source };
  const safe: NodeJS.ProcessEnv = {};
  for (const [key, value] of Object.entries(source)) {
    if (value === undefined) continue;
    if (EXACT_SAFE_ENV_KEYS.has(key) || key.startsWith("LC_")) {
      safe[key] = value;
    }
  }
  return safe;
}

export function buildSafeGitEnv(keepEnv: boolean, source: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  return {
    ...buildSafeEnv(keepEnv, source),
    GIT_TERMINAL_PROMPT: "0",
  };
}