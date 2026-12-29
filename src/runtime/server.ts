import { execFileSync, spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { assertLocalUrl, ensurePrivateDir, getPaths, writePrivateFile } from "../config.ts";
import { selectProfile } from "../hardware.ts";
import { LocalLlmClient } from "../llm/client.ts";
import type { QCodeConfig } from "../types.ts";
import { ansi } from "../ui/ansi.ts";
import { auditLocalModelDir, auditModelForBackend, formatModelAuditReport } from "./model-audit.ts";

export const MIN_LLAMA_BUILD_QWEN4 = 12974;

export interface LlamaServerVersion {
  raw: string;
  build: number | null;
  semver: string | null;
}

export function isQwen4Model(model: string): boolean {
  return /qwen4/i.test(model);
}

export function parseLlamaServerVersion(output: string): LlamaServerVersion {
  const raw =
    output
      .split(/\r?\n/)
      .map((l) => l.trim())
      .find(Boolean) ?? "";
  const modernMatch = raw.match(/version:\s*([0-9]+\.[0-9]+\.[0-9]+)\s*\(build\s*(\d+)/i);
  if (modernMatch) {
    return {
      raw,
      semver: modernMatch[1] ?? null,
      build: Number.parseInt(modernMatch[2] ?? "", 10),
    };
  }
  const legacyMatch = raw.match(/version:\s*(\d+)\b/i);
  if (legacyMatch) {
    return {
      raw,
      semver: null,
      build: Number.parseInt(legacyMatch[1] ?? "", 10),
    };
  }
  return { raw, semver: null, build: null };
}

export function detectLlamaServerVersion(cmd = "llama-server"): LlamaServerVersion | null {
  const res = spawnSync(cmd, ["--version"], {
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
    timeout: 5000,
  });
  if (res.error) return null;
  const combined = `${res.stdout ?? ""}\n${res.stderr ?? ""}`.trim();
  if (!combined) return null;
  return parseLlamaServerVersion(combined);
}

export function checkLlamaVersionForModel(
  model: string,
  version: LlamaServerVersion | null,
): { ok: boolean; reason?: string; fixCommand?: string } {
  if (!isQwen4Model(model)) return { ok: true };
  if (version && version.build !== null && version.build < MIN_LLAMA_BUILD_QWEN4) {
    return {
      ok: false,
      reason: `Installed llama-server (build ${version.build}${version.semver ? `, v${version.semver}` : ""}) is too old for Qwen4 (requires build >= ${MIN_LLAMA_BUILD_QWEN4}; older builds fail with "unknown pre-tokenizer type: 'qwen4'").`,
      fixCommand: "brew update && brew upgrade llama.cpp",
    };
  }
  return { ok: true };
}

export interface LlamaArgsOptions {
  model: string;
  alias?: string;
  host?: string;
  port: number;
  contextWindow: number;
  pleSsdOffload: boolean;
  kvCacheType?: string;
  cacheRamMb: number;
  slotSavePath: string;
  noSpec?: boolean;
  draftModelPath?: string;
  effort?: string;
}

export function buildLlamaServerArgs(opts: LlamaArgsOptions): string[] {
  const host = opts.host ?? "127.0.0.1";
  const isLocalPath = fs.existsSync(opts.model) || opts.model.startsWith("/") || opts.model.startsWith("./");
  const args: string[] = [
    "--host",
    host,
    "--port",
    String(opts.port),
    isLocalPath ? "-m" : "-hf",
    opts.model,
    "--alias",
    opts.alias ?? opts.model,
    "-c",
    String(opts.contextWindow),
    "-ngl",
    "99",
    "-fa",
    "on",
    "-ctk",
    opts.kvCacheType ?? "q8_0",
    "-ctv",
    opts.kvCacheType ?? "q8_0",
    "--lazy-mode",
    opts.pleSsdOffload ? "on" : "auto",
    "--parallel",
    "1",
    "-b",
    "2048",
    "-ub",
    "2048",
    "--cache-ram",
    String(opts.cacheRamMb),
    "--cache-reuse",
    "256",
    "--slot-save-path",
    opts.slotSavePath,
    "--jinja",
    "--reasoning-format",
    "deepseek",
    "--temp",
    "1.0",
    "--top-p",
    "0.95",
    "--top-k",
    "20",
    "--min-p",
    "0.0",
    "--presence-penalty",
    "0.0",
  ];

  if (!opts.noSpec) {
    if (opts.draftModelPath) {
      args.push("--spec-type", "draft-dflash2", "--model-draft", opts.draftModelPath);
    } else {
      args.push(
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "2",
        "--spec-draft-p-min",
        "0.75",
      );
    }
  }

  return args;
}

export function buildOmlxServeCommand(opts: {
  modelDir?: string;
  host?: string;
  port: number;
  env?: NodeJS.ProcessEnv;
}): { cmd: string; args: string[]; env: NodeJS.ProcessEnv } {
  const baseEnv = opts.env ?? process.env;
  const home = baseEnv.HOME || os.homedir();
  const modelDir = opts.modelDir ?? path.join(home, ".omlx", "models");
  const host = opts.host ?? "127.0.0.1";
  return {
    cmd: "omlx",
    args: ["serve", "--host", host, "--model-dir", modelDir, "--port", String(opts.port)],
    env: {
      ...baseEnv,
      MLX_METAL_FAST_SYNCH: "1",
    },
  };
}

function portFromUrl(urlString: string, fallback: number): number {
  try {
    const u = new URL(urlString);
    return u.port ? Number.parseInt(u.port, 10) : fallback;
  } catch {
    return fallback;
  }
}

export async function runServe(
  config: QCodeConfig,
  opts: {
    daemon?: boolean;
    port?: number;
    noSpec?: boolean;
    draftModel?: string;
    skipAudit?: boolean;
    revision?: string;
    allowModelCode?: boolean;
    llamaVersion?: LlamaServerVersion | null;
    env?: NodeJS.ProcessEnv;
  } = {},
): Promise<number> {
  assertLocalUrl(config.baseUrl, config.allowRemote);
  const env = opts.env ?? process.env;
  const paths = getPaths(env);
  const profile = selectProfile(0, config.profile);
  const defaultPort = config.backend === "omlx" ? 8000 : config.backend === "llama" ? 8080 : 1234;
  const port = opts.port ?? portFromUrl(config.baseUrl, defaultPort);

  let cmd: string;
  let args: string[];
  let childEnv: NodeJS.ProcessEnv = env;

  if (config.backend === "omlx") {
    const spec = buildOmlxServeCommand({ host: "127.0.0.1", port, env });
    cmd = spec.cmd;
    args = spec.args;
    childEnv = spec.env;
  } else if (config.backend === "llama") {
    const llamaVer = opts.llamaVersion !== undefined ? opts.llamaVersion : detectLlamaServerVersion();
    const verCheck = checkLlamaVersionForModel(config.model, llamaVer);
    if (!verCheck.ok) {
      process.stderr.write(`${ansi.red(verCheck.reason ?? "Installed llama-server is too old for this model.")}\n`);
      if (verCheck.fixCommand) {
        process.stderr.write(`Fix: ${ansi.cyan(verCheck.fixCommand)}\n`);
      }
      return 1;
    }

    if (!opts.skipAudit) {
      if (fs.existsSync(config.model)) {
        const localReport = auditLocalModelDir(config.model, {
          backend: "llama",
          allowModelCode: opts.allowModelCode,
        });
        if (!localReport.ok) {
          process.stdout.write(`${formatModelAuditReport(localReport)}\n`);
          process.stderr.write(
            `${ansi.red("Refusing to start llama-server: local model failed security audit.")}\n`,
          );
          return 1;
        }
      } else {
        try {
          const remoteReport = await auditModelForBackend("llama", config.model, {
            revision: opts.revision,
            allowModelCode: opts.allowModelCode,
          });
          if (!remoteReport.ok && remoteReport.fileCount > 0) {
            process.stdout.write(`${formatModelAuditReport(remoteReport)}\n`);
            process.stderr.write(
              `${ansi.red("Refusing to start llama-server: model failed pre-flight security audit.")}\n`,
            );
            return 1;
          }
          if (remoteReport.fileCount === 0) {
            process.stdout.write(
              `${ansi.yellow("Warning:")} Offline/unreachable: skipped remote model audit; pass --skip-audit to silence.\n`,
            );
          } else if (remoteReport.findings.some((f) => f.severity === "WARN")) {
            process.stdout.write(`${formatModelAuditReport(remoteReport)}\n`);
          } else {
            process.stdout.write(
              `${ansi.green("Model audit PASS:")} ${config.model}${remoteReport.revision ? ` (rev ${remoteReport.revision.slice(0, 12)})` : ""}\n`,
            );
          }
        } catch {
          process.stdout.write(
            `${ansi.yellow("Warning:")} Offline/unreachable: skipped remote model audit; pass --skip-audit to silence.\n`,
          );
        }
      }
    }

    ensurePrivateDir(paths.llamaCacheDir);
    cmd = "llama-server";
    args = buildLlamaServerArgs({
      model: config.model,
      alias: config.model,
      port,
      contextWindow: config.contextWindow,
      pleSsdOffload: profile.pleSsdOffload,
      kvCacheType: profile.kvCacheType,
      cacheRamMb: profile.cacheRamMb,
      slotSavePath: paths.llamaCacheDir,
      noSpec: opts.noSpec,
      draftModelPath: opts.draftModel,
    });
  } else if (config.backend === "ollama") {
    cmd = "ollama";
    args = ["serve"];
    childEnv = { ...env, OLLAMA_HOST: `127.0.0.1:${port}` };
  } else {
    process.stdout.write(
      `${ansi.cyan("LM Studio:")} Open LM Studio or run:\n  lms server start\n  lms load ${config.model} --context-length ${config.contextWindow} --gpu max --parallel 1\n`,
    );
    return 0;
  }

  process.stdout.write(`${ansi.bold("Starting:")} ${cmd} ${args.join(" ")}\n`);

  if (!opts.daemon) {
    return await new Promise<number>((resolve) => {
      const child = spawn(cmd, args, { env: childEnv, stdio: "inherit" });
      child.on("close", (code) => resolve(code ?? 0));
      child.on("error", (err) => {
        process.stderr.write(`${ansi.red(`Failed to start ${cmd}: ${err.message}`)}\n`);
        resolve(1);
      });
    });
  }

  ensurePrivateDir(paths.logsDir);
  const logFile = path.join(paths.logsDir, "server.log");
  const outFd = fs.openSync(logFile, "a", 0o600);
  try {
    fs.chmodSync(logFile, 0o600);
  } catch {
    // Best-effort.
  }
  const child = spawn(cmd, args, {
    env: childEnv,
    detached: true,
    stdio: ["ignore", outFd, outFd],
  });
  child.unref();

  if (!child.pid) {
    fs.closeSync(outFd);
    process.stderr.write(`${ansi.red(`Failed to spawn ${cmd} in background.`)}\n`);
    return 1;
  }

  writePrivateFile(paths.pidFile, `${child.pid}:${cmd}\n`);
  fs.closeSync(outFd);
  process.stdout.write(`${ansi.green("Spawned")} PID ${child.pid} (logs: ${logFile})\n`);

  // Poll readiness briefly (up to 25s).
  const checkConfig: QCodeConfig = { ...config, baseUrl: `http://127.0.0.1:${port}` };
  const client = new LocalLlmClient(checkConfig);
  const deadline = Date.now() + 25_000;
  while (Date.now() < deadline) {
    const h = await client.healthCheck(1500);
    if (h.ok) {
      process.stdout.write(
        `${ansi.green("Ready")} on http://127.0.0.1:${port} (${h.latencyMs}ms)${h.models.length ? ` — models: ${h.models.join(", ")}` : ""}\n`,
      );
      return 0;
    }
    await new Promise((r) => setTimeout(r, 1000));
  }

  process.stdout.write(
    `${ansi.yellow("Server is still starting/downloading model.")} Follow progress with: ${ansi.cyan("qcode logs")}\n`,
  );
  return 0;
}

const KNOWN_SERVER_COMMANDS = new Set(["omlx", "llama-server", "ollama"]);

function readProcessCommand(pid: number): string | null {
  try {
    const out = execFileSync("/bin/ps", ["-p", String(pid), "-o", "command="], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
      timeout: 3000,
    }).trim();
    return out || null;
  } catch {
    return null;
  }
}

function matchesExpectedServer(cmdline: string, expectedCmd?: string): boolean {
  const tokens = cmdline.split(/\s+/).filter(Boolean);
  const binBase = tokens[0] ? path.basename(tokens[0]) : "";
  if (expectedCmd) {
    return binBase === expectedCmd || tokens.some((t) => path.basename(t) === expectedCmd);
  }
  return KNOWN_SERVER_COMMANDS.has(binBase) || tokens.some((t) => KNOWN_SERVER_COMMANDS.has(path.basename(t)));
}

export function runStop(env: NodeJS.ProcessEnv = process.env): number {
  const { pidFile } = getPaths(env);
  if (!fs.existsSync(pidFile)) {
    process.stdout.write(`${ansi.dim("No background server PID file found.")}\n`);
    return 0;
  }
  const raw = fs.readFileSync(pidFile, "utf8").trim();
  const [pidPart = "", expectedCmdPart = ""] = raw.split(":");
  const pid = Number.parseInt(pidPart, 10);
  const expectedCmd = expectedCmdPart.trim() || undefined;
  if (!Number.isFinite(pid) || pid <= 0) {
    fs.unlinkSync(pidFile);
    process.stdout.write(`${ansi.dim("Removed stale PID file.")}\n`);
    return 0;
  }

  const cmdline = readProcessCommand(pid);
  if (!cmdline) {
    process.stdout.write(`${ansi.yellow(`Process ${pid} not running; cleaning up stale PID file.`)}\n`);
    fs.unlinkSync(pidFile);
    return 0;
  }
  if (!matchesExpectedServer(cmdline, expectedCmd)) {
    process.stdout.write(
      `${ansi.yellow(`Refusing to kill PID ${pid}: process does not look like a qcode-managed inference server (${expectedCmd ?? "omlx/llama-server/ollama"}). Removing stale PID file.`)}\n`,
    );
    fs.unlinkSync(pidFile);
    return 0;
  }

  try {
    process.kill(pid, "SIGTERM");
    process.stdout.write(`${ansi.green(`Sent SIGTERM to PID ${pid}.`)}\n`);
  } catch (err) {
    process.stdout.write(
      `${ansi.yellow(`Process ${pid} not running (${err instanceof Error ? err.message : String(err)}); cleaning up PID file.`)}\n`,
    );
  }
  fs.unlinkSync(pidFile);
  return 0;
}

export async function runLogs(env: NodeJS.ProcessEnv = process.env): Promise<number> {
  const logFile = path.join(getPaths(env).logsDir, "server.log");
  if (!fs.existsSync(logFile)) {
    process.stdout.write(`${ansi.dim(`No server log yet at ${logFile}`)}\n`);
    return 0;
  }
  return await new Promise<number>((resolve) => {
    const tail = spawn("tail", ["-n", "60", "-f", logFile], { stdio: "inherit" });
    tail.on("close", (code) => resolve(code ?? 0));
  });
}
