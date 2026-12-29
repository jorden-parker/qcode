import { afterEach, describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadConfig, saveConfig } from "../src/config.ts";
import { computeSafeWiredLimitMb, HARDWARE_PROFILES, selectProfile } from "../src/hardware.ts";
import { buildClaudeBridgeEnv } from "../src/runtime/claude-bridge.ts";
import { runInstall, runUninstall } from "../src/runtime/install.ts";
import {
  buildLlamaServerArgs,
  buildOmlxServeCommand,
  checkLlamaVersionForModel,
  parseLlamaServerVersion,
  runServe,
  runStop,
} from "../src/runtime/server.ts";
import {
  mergeOmlxModelSettings,
  mergeOmlxSettings,
  planSetupActions,
  runSetup,
} from "../src/runtime/setup.ts";
import type { QCodeConfig } from "../src/types.ts";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  for (const dir of tempDirs.splice(0)) {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe("hardware profiles", () => {
  test("selects m4-48gb, m-16gb, and m-64gb accurately", () => {
    expect(selectProfile(48).id).toBe("m4-48gb");
    expect(selectProfile(48).pleSsdOffload).toBe(true);
    expect(selectProfile(48).contextWindow).toBe(131072);
    expect(selectProfile(16).id).toBe("m-16gb");
    expect(selectProfile(16).pleSsdOffload).toBe(false);
    expect(selectProfile(64).id).toBe("m-64gb");
    expect(selectProfile(16, "m4-48gb").id).toBe("m4-48gb");
  });

  test("computes safe wired limit leaving 8 GB on 48 GB Macs", () => {
    const calc48 = computeSafeWiredLimitMb(48);
    expect(calc48.recommendedMb).toBe(40960);
    expect(calc48.reserveGb).toBe(8);
    expect(computeSafeWiredLimitMb(16).recommendedMb).toBe(12288);
  });
});

describe("oMLX config merging", () => {
  test("preserves existing keys and configures Splash + DFlash2 + PLE SSD offload", () => {
    const settings = mergeOmlxSettings(
      { custom_flag: true, port: 9999 },
      { modelDir: "/tmp/models", port: 8000, pagedSsdCacheDir: "/tmp/kv" },
    );
    expect(settings.custom_flag).toBe(true);
    expect(settings.host).toBe("127.0.0.1");
    expect(settings.port).toBe(8000);
    expect(settings.model_dir).toBe("/tmp/models");
    expect(settings.paged_ssd_cache_dir).toBe("/tmp/kv");

    const modelSettings = mergeOmlxModelSettings(
      { models: { "other-model": { model_alias: "other" } } },
      {
        modelKey: "Qwen4-35B-A3B-4bit",
        profile: HARDWARE_PROFILES["m4-48gb"],
        useSplash: true,
        draftModelPath: "/tmp/drafts/Qwen4-35B-A3B-Dflash2",
      },
    );
    const models = modelSettings.models as Record<string, Record<string, unknown>>;
    expect(models["other-model"]?.model_alias).toBe("other");
    expect(models["Qwen4-35B-A3B-4bit"]?.trust_remote_code).toBe(false);
    expect(models["Qwen4-35B-A3B-4bit"]?.qwen4_ple_ssd_offload).toBe(true);
    expect(models["Qwen4-35B-A3B-4bit"]?.external_engine).toBe("splash");
    expect(models["Qwen4-35B-A3B-4bit"]?.dflash_enabled).toBe(true);
    expect(models["Qwen4-35B-A3B-4bit"]?.turboquant_kv_enabled).toBe(true);

    const trusted = mergeOmlxModelSettings({}, {
      modelKey: "Qwen4-35B-A3B-4bit",
      profile: HARDWARE_PROFILES["m4-48gb"],
      useSplash: false,
      trustRemoteCode: true,
    });
    const trustedModels = trusted.models as Record<string, Record<string, unknown>>;
    expect(trustedModels["Qwen4-35B-A3B-4bit"]?.trust_remote_code).toBe(true);
  });

  test("configures in-process MTP fallback when useSplash=false", () => {
    const modelSettings = mergeOmlxModelSettings(
      { models: { "Qwen4-35B-A3B-oQ4e-mtp": { external_engine: "splash" } } },
      {
        modelKey: "Qwen4-35B-A3B-oQ4e-mtp",
        profile: HARDWARE_PROFILES["m4-48gb"],
        useSplash: false,
      },
    );
    const entry = (modelSettings.models as Record<string, Record<string, unknown>>)[
      "Qwen4-35B-A3B-oQ4e-mtp"
    ]!;
    expect(entry.mtp_enabled).toBe(true);
    expect(entry.mtp_adaptive_max_depth).toBe(2);
    expect(entry.dflash_enabled).toBe(false);
    expect(entry.external_engine).toBeUndefined();
  });
});

describe("server command builders", () => {
  test("buildLlamaServerArgs emits verified Qwen4 Apple Silicon flags", () => {
    const args = buildLlamaServerArgs({
      model: "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
      port: 8080,
      contextWindow: 131072,
      pleSsdOffload: true,
      cacheRamMb: 16384,
      slotSavePath: "/tmp/llama-cache",
    });
    expect(args).toContain("-hf");
    expect(args).toContain("--lazy-mode");
    expect(args[args.indexOf("--lazy-mode") + 1]).toBe("on");
    expect(args).toContain("-ctk");
    expect(args[args.indexOf("-ctk") + 1]).toBe("q8_0");
    expect(args).toContain("--spec-type");
    expect(args[args.indexOf("--spec-type") + 1]).toBe("draft-mtp");
    expect(args).toContain("--cache-ram");
    expect(args).toContain("--jinja");
    expect(args).toContain("--reasoning-format");
  });

  test("buildOmlxServeCommand binds 127.0.0.1 and sets MLX_METAL_FAST_SYNCH=1", () => {
    const cmd = buildOmlxServeCommand({ modelDir: "/tmp/m", port: 8000, env: { HOME: "/tmp" } });
    expect(cmd.cmd).toBe("omlx");
    expect(cmd.args).toEqual(["serve", "--host", "127.0.0.1", "--model-dir", "/tmp/m", "--port", "8000"]);
    expect(cmd.env.MLX_METAL_FAST_SYNCH).toBe("1");
  });

  test("runStop refuses to kill an unrelated PID", () => {
    const dataDir = makeTempDir("qcode-stop-");
    const pidFile = path.join(dataDir, "server.pid");
    fs.writeFileSync(pidFile, `${process.pid}:omlx\n`, "utf8");
    expect(runStop({ ...process.env, QCODE_DATA_HOME: dataDir })).toBe(0);
    expect(fs.existsSync(pidFile)).toBe(false);
  });
});

describe("buildClaudeBridgeEnv", () => {
  test("strips /v1, deletes ANTHROPIC_API_KEY, isolates CLAUDE_CONFIG_DIR", () => {
    const cfg: QCodeConfig = {
      backend: "omlx",
      baseUrl: "http://127.0.0.1:8000/v1/",
      apiKey: "local-token",
      model: "mlx-community/Qwen4-35B-A3B-4bit",
      fastModel: "mlx-community/Qwen3.5-9B-MTP-4bit",
      profile: "m4-48gb",
      profileOverride: "m4-48gb",
      contextWindow: 131072,
      maxOutputTokens: 16384,
      effort: "auto",
      mode: "default",
      antiLoop: false,
      allowRemote: false,
      allowSecrets: false,
      keepEnv: false,
      trustRepo: false,
      persistSession: true,
      xmlToolCalls: false,
      maxTurnsPerPrompt: 30,
      showFullThinking: false,
    };

    const env = buildClaudeBridgeEnv(cfg, {
      HOME: "/tmp/test-home",
      ANTHROPIC_API_KEY: "sk-ant-should-be-removed",
      ANTHROPIC_OAUTH_TOKEN: "oauth-should-be-removed",
      CLAUDE_CODE_OAUTH_TOKEN: "cc-oauth-removed",
      AWS_SECRET_ACCESS_KEY: "aws-secret-removed",
      HTTP_PROXY: "http://proxy.corp.example:8080",
    });
    expect(env.ANTHROPIC_BASE_URL).toBe("http://127.0.0.1:8000");
    expect(env.ANTHROPIC_API_KEY).toBeUndefined();
    expect(env.ANTHROPIC_OAUTH_TOKEN).toBeUndefined();
    expect(env.CLAUDE_CODE_OAUTH_TOKEN).toBeUndefined();
    expect(env.AWS_SECRET_ACCESS_KEY).toBeUndefined();
    expect(env.HTTP_PROXY).toBeUndefined();
    expect(env.NO_PROXY).toContain("127.0.0.1");
    expect(env.CLAUDE_CONFIG_DIR).toContain("/tmp/test-home/.config/qcode/claude-profile");
    expect(env.ANTHROPIC_DEFAULT_OPUS_MODEL).toBe("mlx-community/Qwen4-35B-A3B-4bit");
    expect(env.ANTHROPIC_DEFAULT_HAIKU_MODEL).toBe("mlx-community/Qwen3.5-9B-MTP-4bit");
    expect(env.CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC).toBe("1");

    expect(() =>
      buildClaudeBridgeEnv({ ...cfg, baseUrl: "https://remote.example.com" }, { HOME: "/tmp/test-home" }),
    ).toThrow(/--allow-remote/);
  });
});

describe("planSetupActions and install/uninstall", () => {
  test("dry-run setup plans oMLX + Splash + DFlash2 with pre-download audit and pinned revisions", () => {
    const fakeHome = makeTempDir("qcode-home-");
    const plan = planSetupActions({
      backend: "omlx",
      profileOverride: "m4-48gb",
      dryRun: true,
      env: { HOME: fakeHome },
    });
    expect(plan.profile.id).toBe("m4-48gb");
    expect(plan.useSplash).toBe(true);
    expect(plan.targetRevision).toBe("8f55c0174eea7d6ee46ccaefdc1b59b219800209");
    expect(plan.draftRevision).toBe("162f0a55c9d0649a91eaf7d4514df15f6c5c95c8");
    expect(plan.steps.some((s) => s.label.includes("Splash"))).toBe(true);
    expect(plan.steps.some((s) => s.label.includes("Pre-download model security audit"))).toBe(true);
    expect(plan.steps.some((s) => (s.command ?? "").includes(`--revision ${plan.targetRevision}`))).toBe(true);
    expect(plan.steps.some((s) => (s.command ?? "").includes(`--revision ${plan.draftRevision}`))).toBe(true);
    expect(plan.steps.some((s) => (s.note ?? "").includes("qwen4_ple_ssd_offload=true"))).toBe(true);
  });

  test("runSetup aborts without saving config when a local model fails security audit", async () => {
    const fakeHome = makeTempDir("qcode-setup-home-");
    const cfgHome = makeTempDir("qcode-setup-cfg-");
    const badModelDir = makeTempDir("qcode-bad-model-");
    fs.writeFileSync(path.join(badModelDir, "evil.pkl"), "bad");

    const code = await runSetup({
      backend: "omlx",
      profileOverride: "m4-48gb",
      modelOverride: badModelDir,
      noSplash: true,
      skipDownload: true,
      env: { HOME: fakeHome, QCODE_HOME: cfgHome },
    });
    expect(code).toBe(1);
    expect(fs.existsSync(path.join(cfgHome, "config.json"))).toBe(false);
  });

  test("install and uninstall manage symlinks cleanly inside temp HOME", () => {
    const fakeHome = makeTempDir("qcode-inst-");
    const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
    const prefix = path.join(fakeHome, ".local");

    expect(runInstall({ repoRoot, prefix, env: { HOME: fakeHome, PATH: "/usr/bin" } })).toBe(0);
    const binLink = path.join(prefix, "bin", "qcode");
    const compLink = path.join(fakeHome, ".zfunc", "_qcode");
    expect(fs.lstatSync(binLink).isSymbolicLink()).toBe(true);
    expect(fs.lstatSync(compLink).isSymbolicLink()).toBe(true);

    expect(runUninstall({ repoRoot, prefix, env: { HOME: fakeHome } })).toBe(0);
    expect(fs.existsSync(binLink)).toBe(false);
    expect(fs.existsSync(compLink)).toBe(false);
  });
});

describe("sensible default wirings", () => {
  test("loadConfig resets model, contextWindow, and maxOutputTokens when switching profiles", () => {
    const cfgHome = makeTempDir("qcode-cfg-prof-");
    const env = { ...process.env, QCODE_HOME: cfgHome };
    saveConfig(
      {
        backend: "llama",
        profile: "m-16gb",
        model: "unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
        contextWindow: 32768,
        maxOutputTokens: 8192,
      },
      env,
    );

    const switched = loadConfig({ profile: "m4-48gb" }, env);
    expect(switched.profile).toBe("m4-48gb");
    expect(switched.model).toBe("ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M");
    expect(switched.contextWindow).toBe(131072);
    expect(switched.maxOutputTokens).toBe(16384);

    // Without switching profile, persisted values remain respected.
    const kept = loadConfig({}, env);
    expect(kept.model).toBe("unsloth/Qwen3.5-9B-GGUF:Q4_K_M");
    expect(kept.contextWindow).toBe(32768);
  });

  test("runServe aborts before launching llama-server when local model fails security audit", async () => {
    const dir = makeTempDir("qcode-serve-bad-");
    const badFile = path.join(dir, "evil.pkl");
    fs.writeFileSync(badFile, "pickle");

    const code = await runServe(
      {
        backend: "llama",
        baseUrl: "http://127.0.0.1:8080",
        apiKey: "llama",
        model: badFile,
        profile: "m4-48gb",
        profileOverride: "m4-48gb",
        contextWindow: 131072,
        maxOutputTokens: 16384,
        effort: "auto",
        mode: "default",
        antiLoop: false,
        allowRemote: false,
        allowSecrets: false,
        keepEnv: false,
        trustRepo: false,
        persistSession: true,
        xmlToolCalls: false,
        maxTurnsPerPrompt: 30,
        showFullThinking: false,
      },
      { env: { ...process.env, QCODE_DATA_HOME: dir } },
    );
    expect(code).toBe(1);
  });

  test("parseLlamaServerVersion and checkLlamaVersionForModel enforce Qwen4 minimum build", () => {
    const modern = parseLlamaServerVersion("version: 1.1.1 (build 12977, commit 1579b0254)\nbuilt with AppleClang");
    expect(modern.semver).toBe("1.1.1");
    expect(modern.build).toBe(12977);
    expect(checkLlamaVersionForModel("ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M", modern).ok).toBe(true);

    const legacy = parseLlamaServerVersion("version: 8512 (abcdef123)");
    expect(legacy.semver).toBeNull();
    expect(legacy.build).toBe(8512);
    const blocked = checkLlamaVersionForModel("ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M", legacy);
    expect(blocked.ok).toBe(false);
    expect(blocked.fixCommand).toBe("brew update && brew upgrade llama.cpp");

    expect(checkLlamaVersionForModel("ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M", { raw: "", semver: null, build: 12973 }).ok).toBe(false);
    expect(checkLlamaVersionForModel("ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M", { raw: "", semver: null, build: 12974 }).ok).toBe(true);
    expect(checkLlamaVersionForModel("unsloth/Qwen3.5-9B-GGUF:Q4_K_M", legacy).ok).toBe(true);
  });

  test("runServe refuses to launch outdated llama-server for Qwen4", async () => {
    const dir = makeTempDir("qcode-serve-old-");
    const code = await runServe(
      {
        backend: "llama",
        baseUrl: "http://127.0.0.1:8080",
        apiKey: "llama",
        model: "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
        profile: "m4-48gb",
        profileOverride: "m4-48gb",
        contextWindow: 131072,
        maxOutputTokens: 16384,
        effort: "auto",
        mode: "default",
        antiLoop: false,
        allowRemote: false,
        allowSecrets: false,
        keepEnv: false,
        trustRepo: false,
        persistSession: true,
        xmlToolCalls: false,
        maxTurnsPerPrompt: 30,
        showFullThinking: false,
      },
      {
        llamaVersion: { raw: "version: 8512 (abcdef123)", semver: null, build: 8512 },
        skipAudit: true,
        env: { ...process.env, QCODE_DATA_HOME: dir },
      },
    );
    expect(code).toBe(1);
  });
});
