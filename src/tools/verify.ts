import { spawn } from "node:child_process";
import fs from "node:fs";
import { buildSafeEnv, resolveWorkspacePath } from "./security.ts";

export interface ProjectCheck {
  name: string;
  command: string;
}

export interface CheckOutcome {
  name: string;
  command: string;
  ok: boolean;
  exitCode: number | null;
  durationMs: number;
  output: string;
}

const MAX_CONFIG_FILE_BYTES = 1024 * 1024;
const MAX_CAPTURE_BYTES = 512 * 1024;
const CAPTURE_HEAD_BYTES = 16 * 1024;
const CAPTURE_TAIL_BYTES = 32 * 1024;

function safeReadWorkspaceFile(workspaceRoot: string, relPath: string): string | null {
  try {
    const { absPath } = resolveWorkspacePath(workspaceRoot, relPath);
    if (!fs.existsSync(absPath)) return null;
    const stat = fs.statSync(absPath);
    if (!stat.isFile() || stat.size > MAX_CONFIG_FILE_BYTES) return null;
    return fs.readFileSync(absPath, "utf8");
  } catch {
    return null;
  }
}

function safeFileExists(workspaceRoot: string, relPath: string): boolean {
  try {
    const { absPath } = resolveWorkspacePath(workspaceRoot, relPath);
    return fs.existsSync(absPath);
  } catch {
    return false;
  }
}

function detectNodeRunner(workspaceRoot: string): string {
  if (safeFileExists(workspaceRoot, "bun.lock") || safeFileExists(workspaceRoot, "bun.lockb")) {
    return "bun run";
  }
  if (safeFileExists(workspaceRoot, "pnpm-lock.yaml")) {
    return "pnpm run";
  }
  if (safeFileExists(workspaceRoot, "yarn.lock")) {
    return "yarn";
  }
  return "npm run";
}

export function detectProjectChecks(workspaceRoot: string): ProjectCheck[] {
  const checks: ProjectCheck[] = [];
  const pkgRaw = safeReadWorkspaceFile(workspaceRoot, "package.json");
  if (pkgRaw !== null) {
    try {
      const pkg = JSON.parse(pkgRaw) as {
        scripts?: Record<string, string>;
      };
      const scripts = pkg.scripts ?? {};
      const runner = detectNodeRunner(workspaceRoot);
      for (const name of ["typecheck", "lint", "test"]) {
        if (typeof scripts[name] === "string" && scripts[name]!.trim()) {
          checks.push({ name, command: `${runner} ${name}` });
        }
      }
    } catch {
      // Ignore malformed package.json.
    }
  }

  const pyProjectRaw = safeReadWorkspaceFile(workspaceRoot, "pyproject.toml");
  if (pyProjectRaw !== null) {
    if (pyProjectRaw.includes("pytest") || safeFileExists(workspaceRoot, "tests")) {
      checks.push({ name: "pytest", command: "pytest" });
    }
  }

  if (safeFileExists(workspaceRoot, "Cargo.toml")) {
    checks.push({ name: "cargo-test", command: "cargo test" });
  }

  if (safeFileExists(workspaceRoot, "go.mod")) {
    checks.push({ name: "go-test", command: "go test ./..." });
  }

  if (checks.length === 0) {
    const makefileRaw = safeReadWorkspaceFile(workspaceRoot, "Makefile");
    if (makefileRaw !== null && /^test:/m.test(makefileRaw)) {
      checks.push({ name: "make-test", command: "make test" });
    }
  }

  return checks;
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
      // Fall through.
    }
  }
  try {
    child.kill(signal);
  } catch {
    // Already exited.
  }
}

function capOutput(text: string, maxChars = 4000): string {
  if (text.length <= maxChars) return text;
  const head = text.slice(0, 1400);
  const tail = text.slice(-(maxChars - 1500));
  return `${head}\n... (${text.length - maxChars} chars omitted) ...\n${tail}`;
}

export async function runProjectChecks(
  workspaceRoot: string,
  checks: ProjectCheck[],
  opts: { keepEnv?: boolean; timeoutMs?: number; signal?: AbortSignal } = {},
): Promise<CheckOutcome[]> {
  const outcomes: CheckOutcome[] = [];
  const timeoutMs = opts.timeoutMs ?? 120_000;
  const shell = fs.existsSync("/bin/zsh") ? "/bin/zsh" : "/bin/sh";
  const shellArg = shell.endsWith("zsh") ? "-fc" : "-c";

  for (const check of checks) {
    const start = performance.now();
    const outcome = await new Promise<CheckOutcome>((resolve) => {
      const stdoutCollector = createBoundedStreamCollector();
      const stderrCollector = createBoundedStreamCollector();
      let timedOut = false;

      const child = spawn(shell, [shellArg, check.command], {
        cwd: workspaceRoot,
        env: buildSafeEnv(Boolean(opts.keepEnv)),
        stdio: ["ignore", "pipe", "pipe"],
        detached: process.platform !== "win32",
      });

      const timer = setTimeout(() => {
        timedOut = true;
        killChildProcessGroup(child, "SIGTERM");
        setTimeout(() => killChildProcessGroup(child, "SIGKILL"), 2000).unref();
      }, timeoutMs);

      const onAbort = () => {
        killChildProcessGroup(child, "SIGTERM");
        setTimeout(() => killChildProcessGroup(child, "SIGKILL"), 1500).unref();
      };
      opts.signal?.addEventListener("abort", onAbort, { once: true });

      child.stdout?.on("data", (d: Buffer) => {
        stdoutCollector.push(d);
      });
      child.stderr?.on("data", (d: Buffer) => {
        stderrCollector.push(d);
      });

      child.on("close", (code) => {
        clearTimeout(timer);
        opts.signal?.removeEventListener("abort", onAbort);
        const combined = [stdoutCollector.text().trim(), stderrCollector.text().trim()]
          .filter(Boolean)
          .join("\n");
        resolve({
          name: check.name,
          command: check.command,
          ok: !timedOut && code === 0,
          exitCode: code,
          durationMs: Math.round(performance.now() - start),
          output: capOutput(timedOut ? `Timed out after ${timeoutMs}ms.\n${combined}` : combined),
        });
      });

      child.on("error", (err) => {
        clearTimeout(timer);
        opts.signal?.removeEventListener("abort", onAbort);
        resolve({
          name: check.name,
          command: check.command,
          ok: false,
          exitCode: null,
          durationMs: Math.round(performance.now() - start),
          output: err.message,
        });
      });
    });

    outcomes.push(outcome);
  }

  return outcomes;
}