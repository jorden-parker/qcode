import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DEFAULT_BACKEND_URLS, ensurePrivateDir, saveConfig, writePrivateFile } from "../config.ts";
import { detectHardware, selectProfile } from "../hardware.ts";
import type { BackendKind, HardwareProfile, ProfileId } from "../types.ts";
import { ansi } from "../ui/ansi.ts";
import {
  auditLocalModelDir,
  auditModelForBackend,
  formatModelAuditReport,
  getPinnedHfRevision,
  PINNED_OLLAMA_MODELS,
  validateRevisionArg,
} from "./model-audit.ts";
import {
  checkLlamaVersionForModel,
  detectLlamaServerVersion,
  MIN_LLAMA_BUILD_QWEN4,
} from "./server.ts";

export interface SetupOptions {
  backend: BackendKind;
  profileOverride: ProfileId | "auto";
  modelOverride?: string;
  revision?: string;
  skipAudit?: boolean;
  allowModelCode?: boolean;
  noSplash?: boolean;
  noDraft?: boolean;
  trustRemoteCode?: boolean;
  dryRun?: boolean;
  skipDownload?: boolean;
  env?: NodeJS.ProcessEnv;
}

export interface SetupPlanStep {
  label: string;
  command?: string;
  note?: string;
}

export function findCommand(cmd: string): string | null {
  const res = spawnSync("which", [cmd], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
  if (res.status === 0 && res.stdout.trim()) {
    return res.stdout.trim().split("\n")[0] ?? null;
  }
  return null;
}

export function findExistingLocalModel(
  modelRepo: string,
  env: NodeJS.ProcessEnv = process.env,
): string | null {
  const home = env.HOME || os.homedir();
  const baseName = modelRepo.split("/").pop()?.toLowerCase() ?? "";
  if (!baseName) return null;

  const roots = [
    path.join(home, ".omlx", "models"),
    path.join(home, ".lmstudio", "models"),
    path.join(home, ".cache", "huggingface", "hub"),
  ];

  for (const root of roots) {
    if (!fs.existsSync(root)) continue;
    try {
      for (const entry of fs.readdirSync(root, { withFileTypes: true })) {
        if (!entry.isDirectory()) continue;
        const lower = entry.name.toLowerCase();
        if (lower === baseName || lower.endsWith(`--${baseName}`)) {
          return path.join(root, entry.name);
        }
        const nested = path.join(root, entry.name);
        if (!nested.includes(".cache")) {
          for (const sub of fs.readdirSync(nested, { withFileTypes: true })) {
            const subLower = sub.name.toLowerCase();
            if (sub.isDirectory() && (subLower === baseName || subLower.endsWith(`--${baseName}`))) {
              return path.join(nested, sub.name);
            }
          }
        }
      }
    } catch {
      continue;
    }
  }
  return null;
}

export function mergeOmlxSettings(
  existing: Record<string, unknown>,
  opts: { modelDir: string; port: number; pagedSsdCacheDir: string; host?: string },
): Record<string, unknown> {
  return {
    ...existing,
    host: opts.host ?? "127.0.0.1",
    model_dir: opts.modelDir,
    port: opts.port,
    paged_ssd_cache_dir: opts.pagedSsdCacheDir,
  };
}

export function mergeOmlxModelSettings(
  existing: Record<string, unknown>,
  opts: {
    modelKey: string;
    profile: HardwareProfile;
    useSplash: boolean;
    draftModelPath?: string;
    trustRemoteCode?: boolean;
  },
): Record<string, unknown> {
  const existingModels =
    existing.models && typeof existing.models === "object" && !Array.isArray(existing.models)
      ? (existing.models as Record<string, Record<string, unknown>>)
      : {};
  const priorEntry = existingModels[opts.modelKey] ?? {};

  const entry: Record<string, unknown> = {
    ...priorEntry,
    model_alias: priorEntry.model_alias ?? "qwen4",
    trust_remote_code: Boolean(opts.trustRemoteCode),
    qwen4_ple_ssd_offload: opts.profile.pleSsdOffload,
    turboquant_kv_enabled: true,
    turboquant_kv_scheme: opts.profile.kvCacheScheme,
    turboquant_kv_bits: 8,
    max_context_window: opts.profile.contextWindow,
    max_tokens: opts.profile.maxOutputTokens,
    temperature: 1.0,
    top_p: 0.95,
  };

  if (opts.useSplash && opts.draftModelPath) {
    entry.external_engine = "splash";
    entry.dflash_enabled = true;
    entry.dflash_draft_model = opts.draftModelPath;
    entry.mtp_enabled = false;
  } else {
    if (entry.external_engine === "splash" && !opts.useSplash) {
      delete entry.external_engine;
    }
    entry.dflash_enabled = false;
    entry.mtp_enabled = true;
    entry.mtp_adaptive_max_depth = 2;
  }

  return {
    ...existing,
    version: 3,
    models: {
      ...existingModels,
      [opts.modelKey]: entry,
    },
  };
}

function readJsonFile(filePath: string): Record<string, unknown> {
  if (!fs.existsSync(filePath)) return {};
  try {
    const parsed = JSON.parse(fs.readFileSync(filePath, "utf8")) as unknown;
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : {};
  } catch {
    return {};
  }
}

function writeJsonWithBackup(filePath: string, data: Record<string, unknown>): void {
  ensurePrivateDir(path.dirname(filePath));
  if (fs.existsSync(filePath)) {
    const bakPath = `${filePath}.bak`;
    fs.copyFileSync(filePath, bakPath);
    try {
      fs.chmodSync(bakPath, 0o600);
    } catch {
      // Best-effort.
    }
  }
  writePrivateFile(filePath, `${JSON.stringify(data, null, 2)}\n`);
}

function safeModelDirName(modelRepo: string, fallback: string): string {
  const last = modelRepo.split("/").pop()?.trim() ?? "";
  if (!last || last === "." || last === ".." || last.includes("\\") || last.includes("\0")) {
    return fallback;
  }
  return last;
}

function validateModelDownloadArg(modelRepo: string): string {
  const trimmed = modelRepo.trim();
  if (!trimmed || trimmed.startsWith("-")) {
    throw new Error(`Invalid model identifier "${modelRepo}".`);
  }
  return trimmed;
}

function pickHfDownloader(): string[] {
  if (findCommand("hf")) return ["hf"];
  if (findCommand("huggingface-cli")) return ["huggingface-cli"];
  return ["uvx", "--from", "huggingface_hub", "hf"];
}

export function planSetupActions(opts: SetupOptions): {
  profile: HardwareProfile;
  targetModel: string;
  targetRevision?: string;
  draftModel: string;
  draftRevision?: string;
  steps: SetupPlanStep[];
  useSplash: boolean;
} {
  const env = opts.env ?? process.env;
  const home = env.HOME || os.homedir();
  const hw = detectHardware();
  const profile = selectProfile(hw.totalMemGb, opts.profileOverride);
  const useSplash = opts.backend === "omlx" && !opts.noSplash && !opts.noDraft && Boolean(profile.omlxDraftModel);
  const explicitRev = opts.revision ? validateRevisionArg(opts.revision) : undefined;
  const steps: SetupPlanStep[] = [];

  if (opts.backend === "omlx") {
    const omlxDir = path.join(home, ".omlx");
    const modelDir = path.join(omlxDir, "models");
    const draftDir = path.join(omlxDir, "drafts");
    const targetModel = opts.modelOverride ?? (useSplash ? profile.omlxModel : profile.omlxMtpModel);
    const targetRevision = explicitRev ?? getPinnedHfRevision(targetModel);
    const draftModel = useSplash ? profile.omlxDraftModel : "";
    const draftRevision = draftModel ? getPinnedHfRevision(draftModel) : undefined;
    const modelLocal = opts.modelOverride && fs.existsSync(opts.modelOverride)
      ? opts.modelOverride
      : findExistingLocalModel(targetModel, env);
    const downloader = pickHfDownloader().join(" ");

    steps.push({
      label: "Install oMLX via Homebrew",
      command: "brew tap jundot/omlx https://github.com/jundot/omlx && brew install omlx",
    });

    if (useSplash) {
      steps.push({
        label: "Install Splash external engine (for DFlash2 block speculative decoding)",
        command: "brew install incoai/tap/splash",
      });
    }

    if (!opts.skipAudit) {
      steps.push({
        label: "Pre-download model security audit",
        note: `Checks manifest, file extensions, HF scan status, .py SHA-256, auto_map, and chat template${targetRevision ? ` (pinned rev ${targetRevision.slice(0, 12)})` : ""}`,
      });
    }

    if (!opts.skipDownload) {
      if (modelLocal) {
        steps.push({
          label: `Reuse existing local MLX model`,
          note: modelLocal,
        });
      } else {
        const dest = path.join(modelDir, targetModel.split("/").pop() ?? "qwen4");
        const revFlag = targetRevision ? ` --revision ${targetRevision}` : "";
        steps.push({
          label: `Download ${targetModel}${targetRevision ? ` @ ${targetRevision.slice(0, 12)}` : ""}`,
          command: `${downloader} download ${targetModel}${revFlag} --local-dir ${dest}`,
        });
      }

      if (useSplash && draftModel) {
        const existingDraft = findExistingLocalModel(draftModel, env);
        if (existingDraft) {
          steps.push({ label: "Reuse existing DFlash2 draft model", note: existingDraft });
        } else {
          const dest = path.join(draftDir, draftModel.split("/").pop() ?? "dflash2");
          const revFlag = draftRevision ? ` --revision ${draftRevision}` : "";
          steps.push({
            label: `Download DFlash2 draft model ${draftModel}${draftRevision ? ` @ ${draftRevision.slice(0, 12)}` : ""}`,
            command: `${downloader} download ${draftModel}${revFlag} --local-dir ${dest}`,
          });
        }
      }
    }

    steps.push({
      label: "Merge ~/.omlx/settings.json",
      note: `host=127.0.0.1, model_dir=${modelDir}, port=8000, paged_ssd_cache_dir=${path.join(omlxDir, "kv-cache")}`,
    });
    steps.push({
      label: "Merge ~/.omlx/model_settings.json",
      note: [
        `trust_remote_code=${Boolean(opts.trustRemoteCode)}`,
        `qwen4_ple_ssd_offload=${profile.pleSsdOffload}`,
        `turboquant_kv_scheme=${profile.kvCacheScheme}`,
        `max_context_window=${profile.contextWindow}`,
        useSplash ? "external_engine=splash, dflash_enabled=true" : "mtp_enabled=true, mtp_adaptive_max_depth=2",
      ].join(", "),
    });
    steps.push({
      label: "Save qcode config (~/.config/qcode/config.json)",
      note: `backend=omlx, model=${targetModel}, context=${profile.contextWindow}`,
    });

    return { profile, targetModel, targetRevision, draftModel, draftRevision, steps, useSplash };
  }

  if (opts.backend === "llama") {
    const targetModel = opts.modelOverride ?? profile.llamaModel;
    const targetRevision = explicitRev ?? getPinnedHfRevision(targetModel);
    const llamaFound = findCommand("llama-server");
    const llamaVer = llamaFound ? detectLlamaServerVersion(llamaFound) : null;
    const verCheck = llamaFound ? checkLlamaVersionForModel(targetModel, llamaVer) : { ok: true };
    if (llamaFound && !verCheck.ok) {
      steps.push({
        label: "Upgrade outdated llama.cpp via Homebrew",
        command: "brew update && brew upgrade llama.cpp",
        note: `Detected build ${llamaVer?.build ?? "unknown"}; Qwen4 requires build >= ${MIN_LLAMA_BUILD_QWEN4}.`,
      });
    } else {
      steps.push({
        label: "Install or upgrade llama.cpp via Homebrew",
        command: "brew install llama.cpp",
      });
    }
    if (!opts.skipAudit) {
      steps.push({
        label: "Pre-download model security audit",
        note: `Verifies GGUF quant, file types, HF scan status, and chat template${targetRevision ? ` (audited rev ${targetRevision.slice(0, 12)})` : ""}`,
      });
    }
    if (!opts.skipDownload) {
      steps.push({
        label: "Model downloads automatically on first `qcode serve`",
        note: `${targetModel}${targetRevision ? ` (audited rev ${targetRevision.slice(0, 12)})` : ""} (alt: ${profile.llamaAltModel})`,
      });
    }
    steps.push({
      label: "Save qcode config (~/.config/qcode/config.json)",
      note: `backend=llama, model=${targetModel}, context=${profile.contextWindow}, lazy-mode=${profile.pleSsdOffload ? "on" : "auto"}, spec=draft-mtp`,
    });
    return { profile, targetModel, targetRevision, draftModel: "", steps, useSplash: false };
  }

  if (opts.backend === "lmstudio") {
    const targetModel = opts.modelOverride ?? profile.lmstudioModel;
    if (!opts.skipAudit) {
      steps.push({
        label: "Pre-download model security audit",
        note: `Audits mapped upstream lmstudio-community Hugging Face repo for ${targetModel}`,
      });
    }
    steps.push({
      label: "Install LM Studio 0.4.30+ and download model",
      command: `lms get ${targetModel}`,
    });
    steps.push({
      label: "Load model with optimal Apple Silicon flags",
      command: `lms load ${targetModel} --context-length ${profile.contextWindow} --gpu max --parallel 1`,
      note: "In LM Studio preset enable Flash Attention, KV Cache Q8_0, and Draft MTP (max draft tokens = 2).",
    });
    steps.push({
      label: "Save qcode config (~/.config/qcode/config.json)",
      note: `backend=lmstudio, model=${targetModel}`,
    });
    return { profile, targetModel, targetRevision: explicitRev, draftModel: "", steps, useSplash: false };
  }

  const targetModel = opts.modelOverride ?? profile.ollamaModel;
  const pinnedOllama = PINNED_OLLAMA_MODELS[targetModel];
  if (!opts.skipAudit) {
    steps.push({
      label: "Pre-download model security audit",
      note: `Verifies Ollama manifest schema, layer media types, and digest${pinnedOllama ? ` (audited ${pinnedOllama.modelDigest.slice(0, 19)})` : ""}`,
    });
  }
  steps.push({
    label: "Pull model in Ollama",
    command: `ollama pull ${targetModel}`,
  });
  steps.push({
    label: "Save qcode config (~/.config/qcode/config.json)",
    note: `backend=ollama, model=${targetModel}`,
  });
  return { profile, targetModel, draftModel: "", steps, useSplash: false };
}

function runCommand(cmd: string, args: string[]): boolean {
  const res = spawnSync(cmd, args, { stdio: "inherit" });
  return res.status === 0;
}

export async function runSetup(opts: SetupOptions): Promise<number> {
  const env = opts.env ?? process.env;
  const home = env.HOME || os.homedir();
  const plan = planSetupActions(opts);

  process.stdout.write(
    `${ansi.bold(`qcode setup`)}  backend=${ansi.cyan(opts.backend)}  profile=${ansi.cyan(plan.profile.id)} (${plan.profile.label})\n`,
  );
  process.stdout.write(`${ansi.dim(plan.profile.notes)}\n\n`);

  for (let i = 0; i < plan.steps.length; i++) {
    const step = plan.steps[i]!;
    process.stdout.write(`${ansi.bold(`${i + 1}.`)} ${step.label}\n`);
    if (step.command) process.stdout.write(`   ${ansi.cyan(step.command)}\n`);
    if (step.note) process.stdout.write(`   ${ansi.dim(step.note)}\n`);
  }

  if (opts.dryRun) {
    process.stdout.write(`\n${ansi.yellow("Dry run complete — no changes written.")}\n`);
    return 0;
  }

  process.stdout.write("\n");

  const existingTargetForAudit =
    opts.backend === "omlx"
      ? opts.modelOverride && fs.existsSync(opts.modelOverride)
        ? opts.modelOverride
        : findExistingLocalModel(plan.targetModel, env)
      : opts.modelOverride && fs.existsSync(opts.modelOverride)
        ? opts.modelOverride
        : null;
  const existingDraftForAudit =
    opts.backend === "omlx" && plan.useSplash && plan.draftModel
      ? findExistingLocalModel(plan.draftModel, env)
      : null;

  if (!opts.skipAudit) {
    const allowModelCode = Boolean(opts.allowModelCode || opts.trustRemoteCode);
    const targetReport = existingTargetForAudit
      ? auditLocalModelDir(existingTargetForAudit, { backend: opts.backend, allowModelCode })
      : await auditModelForBackend(opts.backend, plan.targetModel, {
          revision: opts.revision,
          allowModelCode,
        });
    process.stdout.write(`${formatModelAuditReport(targetReport)}\n`);
    if (!targetReport.ok) {
      process.stderr.write(
        `${ansi.red("Setup aborted: target model failed pre-download security audit (no downloads or config changes made).")}\n`,
      );
      return 1;
    }

    if (opts.backend === "omlx" && plan.useSplash && plan.draftModel) {
      const draftReport = existingDraftForAudit
        ? auditLocalModelDir(existingDraftForAudit, { backend: opts.backend, allowModelCode })
        : await auditModelForBackend(opts.backend, plan.draftModel, { allowModelCode });
      process.stdout.write(`${formatModelAuditReport(draftReport)}\n`);
      if (!draftReport.ok) {
        process.stderr.write(
          `${ansi.red("Setup aborted: draft model failed pre-download security audit (no downloads or config changes made).")}\n`,
        );
        return 1;
      }
    }
  }

  if (opts.backend === "omlx") {
    if (!findCommand("omlx")) {
      if (!findCommand("brew")) {
        process.stderr.write(`${ansi.red("Homebrew not found. Install Homebrew first or use --backend llama/lmstudio.")}\n`);
        return 1;
      }
      process.stdout.write(
        `${ansi.yellow("Note:")} Installing third-party Homebrew tap jundot/omlx (unpinned). Verify against your IT/security policy.\n`,
      );
      if (
        !runCommand("brew", ["tap", "jundot/omlx", "https://github.com/jundot/omlx"]) ||
        !runCommand("brew", ["install", "omlx"])
      ) {
        process.stderr.write(`${ansi.red("Failed to install omlx.")}\n`);
        return 1;
      }
    }

    if (plan.useSplash && !findCommand("splash")) {
      process.stdout.write(
        `${ansi.yellow("Note:")} Installing third-party Homebrew formula incoai/tap/splash (unpinned). Verify against your IT/security policy.\n`,
      );
      if (!runCommand("brew", ["install", "incoai/tap/splash"])) {
        process.stderr.write(`${ansi.yellow("Splash install failed — falling back to oMLX in-process MTP config.")}\n`);
      }
    }

    const omlxDir = path.join(home, ".omlx");
    const modelDir = path.join(omlxDir, "models");
    const draftDir = path.join(omlxDir, "drafts");
    const kvCacheDir = path.join(omlxDir, "kv-cache");
    ensurePrivateDir(omlxDir);
    ensurePrivateDir(modelDir);
    ensurePrivateDir(kvCacheDir);

    let draftLocalPath: string | undefined;
    const downloader = pickHfDownloader();

    if (!opts.skipDownload) {
      const existingTarget = existingTargetForAudit;
      if (!existingTarget) {
        const repoArg = validateModelDownloadArg(plan.targetModel);
        const dest = path.join(modelDir, safeModelDirName(repoArg, "qwen4"));
        const revArgs = plan.targetRevision ? ["--revision", validateRevisionArg(plan.targetRevision)] : [];
        const res = spawnSync(
          downloader[0]!,
          [...downloader.slice(1), "download", repoArg, ...revArgs, "--local-dir", dest],
          { stdio: "inherit" },
        );
        if (res.status !== 0) {
          process.stderr.write(`${ansi.red(`Model download failed for ${plan.targetModel}.`)}\n`);
          return 1;
        }
      }

      if (plan.useSplash && plan.draftModel) {
        ensurePrivateDir(draftDir);
        const existingDraft = existingDraftForAudit;
        const draftArg = validateModelDownloadArg(plan.draftModel);
        const dest = existingDraft ?? path.join(draftDir, safeModelDirName(draftArg, "dflash2"));
        if (!existingDraft) {
          const draftRevArgs = plan.draftRevision ? ["--revision", validateRevisionArg(plan.draftRevision)] : [];
          const res = spawnSync(
            downloader[0]!,
            [...downloader.slice(1), "download", draftArg, ...draftRevArgs, "--local-dir", dest],
            { stdio: "inherit" },
          );
          if (res.status === 0) draftLocalPath = dest;
        } else {
          draftLocalPath = existingDraft;
        }
      }
    }

    const settingsPath = path.join(omlxDir, "settings.json");
    const mergedSettings = mergeOmlxSettings(readJsonFile(settingsPath), {
      host: "127.0.0.1",
      modelDir,
      port: 8000,
      pagedSsdCacheDir: kvCacheDir,
    });
    writeJsonWithBackup(settingsPath, mergedSettings);

    const modelSettingsPath = path.join(omlxDir, "model_settings.json");
    const modelKey = safeModelDirName(plan.targetModel, plan.targetModel);
    const mergedModels = mergeOmlxModelSettings(readJsonFile(modelSettingsPath), {
      modelKey,
      profile: plan.profile,
      useSplash: plan.useSplash && Boolean(draftLocalPath),
      draftModelPath: draftLocalPath,
      trustRemoteCode: Boolean(opts.trustRemoteCode),
    });
    writeJsonWithBackup(modelSettingsPath, mergedModels);
  } else if (opts.backend === "llama") {
    const llamaFound = findCommand("llama-server");
    if (!llamaFound) {
      if (!findCommand("brew")) {
        process.stderr.write(`${ansi.red("Homebrew not found and llama-server is missing.")}\n`);
        return 1;
      }
      if (!runCommand("brew", ["install", "llama.cpp"])) {
        process.stderr.write(`${ansi.red("Failed to install llama.cpp.")}\n`);
        return 1;
      }
    } else {
      const verCheck = checkLlamaVersionForModel(plan.targetModel, detectLlamaServerVersion(llamaFound));
      if (!verCheck.ok) {
        process.stdout.write(
          `${ansi.yellow("Warning:")} ${verCheck.reason ?? "Installed llama-server is too old."}\n`,
        );
        if (!findCommand("brew")) {
          process.stderr.write(
            `${ansi.red("Homebrew not found. Upgrade llama.cpp manually to build >= ")}${MIN_LLAMA_BUILD_QWEN4}.\n`,
          );
          return 1;
        }
        process.stdout.write(`${ansi.dim("Running: brew update && brew upgrade llama.cpp")}\n`);
        if (!runCommand("brew", ["update"]) || !runCommand("brew", ["upgrade", "llama.cpp"])) {
          process.stderr.write(
            `${ansi.red("Failed to upgrade llama.cpp. Run: brew update && brew upgrade llama.cpp")}\n`,
          );
          return 1;
        }
        const postVer = detectLlamaServerVersion();
        const postCheck = checkLlamaVersionForModel(plan.targetModel, postVer);
        if (!postCheck.ok) {
          process.stderr.write(
            `${ansi.red(postCheck.reason ?? "llama-server is still too old after upgrade.")} Try: ${ansi.cyan("brew update && brew upgrade llama.cpp")} (or ${ansi.cyan("brew reinstall --HEAD llama.cpp")}).\n`,
          );
          return 1;
        }
      }
    }
  }

  const paths = saveConfig(
    {
      backend: opts.backend,
      baseUrl: DEFAULT_BACKEND_URLS[opts.backend],
      model: plan.targetModel,
      profile: opts.profileOverride,
      contextWindow: plan.profile.contextWindow,
      maxOutputTokens: plan.profile.maxOutputTokens,
    },
    env,
  );

  process.stdout.write(`${ansi.green("Saved config:")} ${paths.configFile}\n`);
  process.stdout.write(`${ansi.bold("Next:")} run ${ansi.cyan("qcode serve")} in one terminal (or ${ansi.cyan("qcode serve --daemon")}), then ${ansi.cyan("qcode")} in any repo.\n`);
  return 0;
}
