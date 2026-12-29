import path from "node:path";
import { fileURLToPath } from "node:url";
import { runInteractiveRepl, runPrintMode } from "./agent/repl.ts";
import { isBackendKind, isEffortMode, isPermissionMode, loadConfig, type ConfigOverrides } from "./config.ts";
import { isValidProfileId, selectProfile } from "./hardware.ts";
import { runBench } from "./runtime/bench.ts";
import { runClaudeBridge } from "./runtime/claude-bridge.ts";
import { runDoctor } from "./runtime/doctor.ts";
import { runInstall, runUninstall } from "./runtime/install.ts";
import { auditModelForBackend, formatModelAuditReport, resolveAuditTargets } from "./runtime/model-audit.ts";
import { runLogs, runServe, runStop } from "./runtime/server.ts";
import { runSetup } from "./runtime/setup.ts";
import { runTune } from "./runtime/tune.ts";
import { ansi } from "./ui/ansi.ts";

const VERSION = "0.1.0";

const SUBCOMMANDS = new Set([
  "setup",
  "audit-model",
  "serve",
  "stop",
  "logs",
  "doctor",
  "bench",
  "tune",
  "claude",
  "install",
  "uninstall",
]);

function printHelp(): void {
  process.stdout.write(`${ansi.bold(ansi.cyan("qcode"))} v${VERSION} — Fast, intelligent local coding agent for Apple Silicon (Qwen4-35B-A3B)

${ansi.bold("Usage:")}
  qcode [options] [prompt]         Start interactive REPL (or run initial prompt)
  qcode -p "prompt"                Run a single prompt non-interactively
  qcode setup [options]            Provision oMLX (+ Splash/DFlash2), llama.cpp, LM Studio, or Ollama
  qcode audit-model [model]        Audit model manifest, revision, files, .py hashes, and chat template
  qcode serve [--daemon]           Start the local inference server with tuned flags
  qcode stop                       Stop the background server
  qcode logs                       Tail background server logs
  qcode doctor                     Check hardware, wired memory cap, engines, and backend health
  qcode bench                      Measure cold/warm TTFT, cache hits, reasoning, and tool calling
  qcode tune [--apply|--reset]     Inspect or raise macOS Metal wired memory limit
  qcode claude [claude-args...]    Launch Claude Code isolated against the local backend
  qcode install [--prefix <dir>]   Symlink qcode into ~/.local/bin and install zsh completion
  qcode uninstall [--prefix <dir>] Remove symlink and zsh completion

${ansi.bold("Core Options:")}
  --backend <kind>     omlx | llama | lmstudio | ollama
  --model <id|path>    Model id, Hugging Face repo, or local model path
  --fast-model <id>    Small fast model for explore sub-loop / Claude Haiku alias
  --base-url <url>     Override local server URL (loopback only unless --allow-remote)
  --profile <id>       auto | m4-48gb | m-16gb | m-64gb
  --think <effort>     auto | off | low | medium | high | xhigh (default: auto)
  --mode <mode>        default | accept-edits | plan | yolo (default: default)
  --context <tokens>   Context window override (default: 131072 on M4 Pro 48 GB)
  --anti-loop          Enable min_p=0.01 + presence_penalty=1.5 for lower-bit quants
  --allow-remote       Allow non-loopback backend URLs
  --allow-secrets      Allow reading secret files (.env, *.pem, *.key)
  --keep-env           Pass full shell environment to bash tool
  --trust-repo         Load repo instructions/commands and skip /verify prompt
  --xml-tool-calls     Enable legacy XML <tool_call> fallback parsing
  --no-persist         Run without writing session JSONL or REPL history
  -y, --yes            Auto-approve all tool calls (alias for --mode yolo)
  -p, --print <text>   Non-interactive single-prompt execution
  --resume <id>        Resume a saved session id or prefix
  --max-turns <n>      Maximum tool turns per prompt (default: 30)

${ansi.bold("Setup / Serve / Tune Options:")}
  --dry-run            Preview setup actions without modifying the machine
  --revision <sha>     Pin or audit a specific Hugging Face commit SHA/revision
  --skip-audit         Skip pre-download model security audit during setup (unsafe)
  --allow-model-code   Allow unverified repo .py files or auto_map entries during audit/setup
  --no-splash          Configure oMLX in-process MTP instead of Splash + DFlash2
  --no-draft           Skip DFlash2 draft model
  --no-spec            Disable speculative decoding in llama-server
  --trust-remote-code  Enable trust_remote_code in oMLX model_settings.json (unsafe)
  --skip-download      Update configs without downloading models
  --daemon             Run serve in background with PID file
  --port <n>           Port override for serve
  --apply / --reset    Apply or reset iogpu.wired_limit_mb via sudo
  --mem-gb <n>         Override RAM size in GB for tune calculation
  --prefix <dir>       Install prefix override (default: ~/.local)
  -h, --help           Show this help
  -v, --version        Show version
`);
}

interface ParsedCli {
  subcommand?: string;
  positionals: string[];
  passthrough: string[];
  overrides: ConfigOverrides;
  printPrompt?: string;
  resumeId?: string;
  dryRun: boolean;
  revision?: string;
  skipAudit: boolean;
  allowModelCode: boolean;
  noSplash: boolean;
  noDraft: boolean;
  noSpec: boolean;
  trustRemoteCode: boolean;
  skipDownload: boolean;
  daemon: boolean;
  port?: number;
  apply: boolean;
  reset: boolean;
  memGb?: number;
  prefix?: string;
  help: boolean;
  version: boolean;
}

function parseArgs(argv: string[]): ParsedCli {
  const out: ParsedCli = {
    positionals: [],
    passthrough: [],
    overrides: {},
    dryRun: false,
    skipAudit: false,
    allowModelCode: false,
    noSplash: false,
    noDraft: false,
    noSpec: false,
    trustRemoteCode: false,
    skipDownload: false,
    daemon: false,
    apply: false,
    reset: false,
    help: false,
    version: false,
  };

  let i = 0;
  if (argv[0] && SUBCOMMANDS.has(argv[0])) {
    out.subcommand = argv[0];
    i = 1;
  }

  for (; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === "--") {
      out.passthrough.push(...argv.slice(i + 1));
      break;
    }

    const next = (): string => {
      const val = argv[++i];
      if (val === undefined) throw new Error(`Missing value for flag ${arg}`);
      return val;
    };

    switch (arg) {
      case "-h":
      case "--help":
        out.help = true;
        break;
      case "-v":
      case "--version":
        out.version = true;
        break;
      case "--backend": {
        const v = next();
        if (!isBackendKind(v)) throw new Error(`Invalid --backend "${v}". Expected omlx|llama|lmstudio|ollama.`);
        out.overrides.backend = v;
        break;
      }
      case "--model":
        out.overrides.model = next();
        break;
      case "--fast-model":
        out.overrides.fastModel = next();
        break;
      case "--base-url":
        out.overrides.baseUrl = next();
        break;
      case "--api-key":
        out.overrides.apiKey = next();
        break;
      case "--profile": {
        const v = next();
        if (v !== "auto" && !isValidProfileId(v)) {
          throw new Error(`Invalid --profile "${v}". Expected auto|m4-48gb|m-16gb|m-64gb.`);
        }
        out.overrides.profile = v;
        break;
      }
      case "--think": {
        const v = next();
        if (!isEffortMode(v)) throw new Error(`Invalid --think "${v}". Expected auto|off|low|medium|high|xhigh.`);
        out.overrides.effort = v;
        break;
      }
      case "--mode": {
        const v = next();
        if (!isPermissionMode(v)) throw new Error(`Invalid --mode "${v}". Expected default|accept-edits|plan|yolo.`);
        out.overrides.mode = v;
        break;
      }
      case "--context": {
        const n = Number.parseInt(next(), 10);
        if (!Number.isFinite(n) || n < 1024) throw new Error("--context must be an integer >= 1024.");
        out.overrides.contextWindow = n;
        break;
      }
      case "--max-turns": {
        const n = Number.parseInt(next(), 10);
        if (!Number.isFinite(n) || n < 1) throw new Error("--max-turns must be a positive integer.");
        out.overrides.maxTurnsPerPrompt = n;
        break;
      }
      case "--anti-loop":
        out.overrides.antiLoop = true;
        break;
      case "--allow-remote":
        out.overrides.allowRemote = true;
        break;
      case "--allow-secrets":
        out.overrides.allowSecrets = true;
        break;
      case "--keep-env":
        out.overrides.keepEnv = true;
        break;
      case "--trust-repo":
        out.overrides.trustRepo = true;
        break;
      case "--xml-tool-calls":
        out.overrides.xmlToolCalls = true;
        break;
      case "--no-persist":
        out.overrides.persistSession = false;
        break;
      case "--trust-remote-code":
        out.trustRemoteCode = true;
        break;
      case "-y":
      case "--yes":
        out.overrides.mode = "yolo";
        break;
      case "-p":
      case "--print":
        out.printPrompt = next();
        break;
      case "--resume":
        out.resumeId = next();
        break;
      case "--dry-run":
        out.dryRun = true;
        break;
      case "--revision":
        out.revision = next();
        break;
      case "--skip-audit":
        out.skipAudit = true;
        break;
      case "--allow-model-code":
        out.allowModelCode = true;
        break;
      case "--no-splash":
        out.noSplash = true;
        break;
      case "--no-draft":
        out.noDraft = true;
        break;
      case "--no-spec":
        out.noSpec = true;
        break;
      case "--skip-download":
        out.skipDownload = true;
        break;
      case "--daemon":
        out.daemon = true;
        break;
      case "--port": {
        const n = Number.parseInt(next(), 10);
        if (!Number.isFinite(n) || n <= 0 || n > 65535) throw new Error("--port must be 1–65535.");
        out.port = n;
        break;
      }
      case "--apply":
        out.apply = true;
        break;
      case "--reset":
        out.reset = true;
        break;
      case "--mem-gb": {
        const n = Number.parseInt(next(), 10);
        if (!Number.isFinite(n) || n < 8) throw new Error("--mem-gb must be >= 8.");
        out.memGb = n;
        break;
      }
      case "--prefix":
        out.prefix = next();
        break;
      default:
        if (out.subcommand === "claude") {
          out.passthrough.push(arg);
        } else if (arg.startsWith("-")) {
          throw new Error(`Unknown flag: ${arg} (run qcode --help)`);
        } else {
          out.positionals.push(arg);
        }
    }
  }

  return out;
}

async function readStdinIfPiped(): Promise<string> {
  if (process.stdin.isTTY) return "";
  const chunks: Buffer[] = [];
  for await (const chunk of process.stdin) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  }
  return Buffer.concat(chunks).toString("utf8").trim();
}

function getRepoRoot(): string {
  const thisFile = fileURLToPath(import.meta.url);
  return path.resolve(path.dirname(thisFile), "..");
}

async function main(): Promise<number> {
  let parsed: ParsedCli;
  try {
    parsed = parseArgs(process.argv.slice(2));
  } catch (err) {
    process.stderr.write(`${ansi.red(err instanceof Error ? err.message : String(err))}\n`);
    return 1;
  }

  if (parsed.help) {
    printHelp();
    return 0;
  }
  if (parsed.version) {
    process.stdout.write(`qcode ${VERSION}\n`);
    return 0;
  }

  const config = loadConfig(parsed.overrides);
  const repoRoot = getRepoRoot();

  switch (parsed.subcommand) {
    case "setup":
      return await runSetup({
        backend: parsed.overrides.backend ?? config.backend,
        profileOverride: parsed.overrides.profile ?? config.profileOverride,
        modelOverride: parsed.overrides.model,
        revision: parsed.revision,
        skipAudit: parsed.skipAudit,
        allowModelCode: parsed.allowModelCode,
        noSplash: parsed.noSplash,
        noDraft: parsed.noDraft,
        trustRemoteCode: parsed.trustRemoteCode,
        dryRun: parsed.dryRun,
        skipDownload: parsed.skipDownload,
      });
    case "audit-model": {
      const targetBackend = parsed.overrides.backend ?? config.backend;
      const profile = selectProfile(0, config.profile);
      const explicitTarget = parsed.positionals[0] ?? parsed.overrides.model;
      const allowModelCode = Boolean(parsed.allowModelCode || parsed.trustRemoteCode);
      const targets = resolveAuditTargets({
        backend: targetBackend,
        profile,
        configuredModel: config.model,
        explicitModel: explicitTarget,
        backendOverridden: Boolean(parsed.overrides.backend),
        profileOverridden: Boolean(parsed.overrides.profile),
        noSplash: parsed.noSplash,
        noDraft: parsed.noDraft,
      });

      let ok = true;
      for (let idx = 0; idx < targets.length; idx++) {
        const targetModel = targets[idx]!;
        const report = await auditModelForBackend(targetBackend, targetModel, {
          revision: idx === 0 ? parsed.revision : undefined,
          allowModelCode,
        });
        process.stdout.write(`${formatModelAuditReport(report)}\n`);
        ok = ok && report.ok;
      }

      return ok ? 0 : 1;
    }
    case "serve":
      return await runServe(config, {
        daemon: parsed.daemon,
        port: parsed.port,
        noSpec: parsed.noSpec,
        skipAudit: parsed.skipAudit,
        revision: parsed.revision,
        allowModelCode: Boolean(parsed.allowModelCode || parsed.trustRemoteCode),
      });
    case "stop":
      return runStop();
    case "logs":
      return await runLogs();
    case "doctor":
      return await runDoctor(config);
    case "bench":
      return await runBench(config);
    case "tune":
      return runTune({
        apply: parsed.apply,
        reset: parsed.reset,
        memGbOverride: parsed.memGb,
      });
    case "claude":
      return await runClaudeBridge(config, [...parsed.positionals, ...parsed.passthrough]);
    case "install":
      return runInstall({ repoRoot, prefix: parsed.prefix });
    case "uninstall":
      return runUninstall({ repoRoot, prefix: parsed.prefix });
    default: {
      const workspaceRoot = process.cwd();
      const piped = await readStdinIfPiped();
      if (parsed.printPrompt !== undefined) {
        const prompt = piped ? `${parsed.printPrompt}\n\n${piped}` : parsed.printPrompt;
        return await runPrintMode(config, prompt, workspaceRoot, parsed.resumeId);
      }
      if (!process.stdin.isTTY && (piped || parsed.positionals.length > 0)) {
        const prompt = [parsed.positionals.join(" "), piped].filter(Boolean).join("\n\n");
        return await runPrintMode(config, prompt, workspaceRoot, parsed.resumeId);
      }
      const initialPrompt = parsed.positionals.join(" ").trim() || undefined;
      return await runInteractiveRepl(config, workspaceRoot, {
        initialPrompt,
        resumeId: parsed.resumeId,
      });
    }
  }
}

main().then(
  (code) => process.exit(code),
  (err) => {
    process.stderr.write(`${ansi.red(`qcode fatal: ${err instanceof Error ? err.message : String(err)}`)}\n`);
    process.exit(1);
  },
);
