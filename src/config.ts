import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { detectHardware, isValidProfileId, selectProfile } from "./hardware.ts";
import type { BackendKind, EffortMode, PermissionMode, ProfileId, QCodeConfig, QCodePaths } from "./types.ts";

export const DEFAULT_BACKEND_URLS: Record<BackendKind, string> = {
  omlx: "http://127.0.0.1:8000",
  llama: "http://127.0.0.1:8080",
  lmstudio: "http://127.0.0.1:1234",
  ollama: "http://127.0.0.1:11434",
};

export const VALID_BACKENDS: readonly BackendKind[] = ["omlx", "llama", "lmstudio", "ollama"];
export const VALID_MODES: readonly PermissionMode[] = ["default", "accept-edits", "plan", "yolo"];
export const VALID_EFFORTS: readonly EffortMode[] = ["auto", "off", "low", "medium", "high", "xhigh"];

export function isBackendKind(value: string): value is BackendKind {
  return (VALID_BACKENDS as readonly string[]).includes(value);
}

export function isPermissionMode(value: string): value is PermissionMode {
  return (VALID_MODES as readonly string[]).includes(value);
}

export function isEffortMode(value: string): value is EffortMode {
  return (VALID_EFFORTS as readonly string[]).includes(value);
}

export function getPaths(env: NodeJS.ProcessEnv = process.env): QCodePaths {
  const home = env.HOME || os.homedir();
  const configBase = env.QCODE_HOME || path.join(env.XDG_CONFIG_HOME || path.join(home, ".config"), "qcode");
  const dataBase = env.QCODE_DATA_HOME || path.join(env.XDG_DATA_HOME || path.join(home, ".local", "share"), "qcode");

  return {
    configDir: configBase,
    configFile: path.join(configBase, "config.json"),
    dataDir: dataBase,
    sessionsDir: path.join(dataBase, "sessions"),
    logsDir: path.join(dataBase, "logs"),
    pidFile: path.join(dataBase, "server.pid"),
    historyFile: path.join(dataBase, "history"),
    claudeProfileDir: path.join(configBase, "claude-profile"),
    llamaCacheDir: path.join(dataBase, "llama-cache"),
  };
}

export function assertLocalUrl(urlString: string, allowRemote: boolean): URL {
  let parsed: URL;
  try {
    parsed = new URL(urlString);
  } catch {
    throw new Error(`Invalid backend URL: "${urlString}"`);
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`Unsupported URL protocol "${parsed.protocol}" in "${urlString}". Expected http:// or https://.`);
  }

  const host = parsed.hostname.toLowerCase();
  const isLoopback = host === "localhost" || host === "127.0.0.1" || host === "::1" || host === "[::1]";
  if (!isLoopback && !allowRemote) {
    throw new Error(
      `Refusing to connect to non-local host "${parsed.hostname}" (${urlString}) to keep work code on this machine. Pass --allow-remote (or set QCODE_ALLOW_REMOTE=1) only if you trust that endpoint.`,
    );
  }

  return parsed;
}

export function ensurePrivateDir(dirPath: string): void {
  fs.mkdirSync(dirPath, { recursive: true, mode: 0o700 });
  try {
    fs.chmodSync(dirPath, 0o700);
  } catch {
    // Best-effort on filesystems without POSIX chmod semantics.
  }
}

export function writePrivateFile(filePath: string, content: string | Buffer): void {
  ensurePrivateDir(path.dirname(filePath));
  if (typeof content === "string") {
    fs.writeFileSync(filePath, content, { encoding: "utf8", mode: 0o600 });
  } else {
    fs.writeFileSync(filePath, content, { mode: 0o600 });
  }
  try {
    fs.chmodSync(filePath, 0o600);
  } catch {
    // Best-effort on filesystems without POSIX chmod semantics.
  }
}

export function appendPrivateFile(filePath: string, content: string): void {
  ensurePrivateDir(path.dirname(filePath));
  fs.appendFileSync(filePath, content, { encoding: "utf8", mode: 0o600 });
  try {
    fs.chmodSync(filePath, 0o600);
  } catch {
    // Best-effort on filesystems without POSIX chmod semantics.
  }
}

export function ensureLoopbackNoProxy(env: NodeJS.ProcessEnv): void {
  const hasProxy = Boolean(
    env.HTTP_PROXY ||
      env.HTTPS_PROXY ||
      env.ALL_PROXY ||
      env.http_proxy ||
      env.https_proxy ||
      env.all_proxy,
  );
  if (!hasProxy) return;

  const loopbackHosts = ["127.0.0.1", "localhost", "::1"];
  const merge = (existing: string | undefined): string => {
    const items = (existing ?? "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    for (const host of loopbackHosts) {
      if (!items.includes(host)) items.push(host);
    }
    return items.join(",");
  };

  env.NO_PROXY = merge(env.NO_PROXY ?? env.no_proxy);
  env.no_proxy = merge(env.no_proxy ?? env.NO_PROXY);
}

export function stripTrailingSlash(urlString: string): string {
  return urlString.replace(/\/+$/, "");
}

export function stripTrailingV1(urlString: string): string {
  return stripTrailingSlash(urlString).replace(/\/v1$/, "");
}

export function defaultModelForBackend(backend: BackendKind, profileId: ProfileId): string {
  const profile = selectProfile(0, profileId);
  switch (backend) {
    case "omlx":
      return profile.omlxModel;
    case "llama":
      return profile.llamaModel;
    case "lmstudio":
      return profile.lmstudioModel;
    case "ollama":
      return profile.ollamaModel;
  }
}

export interface PersistedConfig {
  backend?: BackendKind;
  baseUrl?: string;
  apiKey?: string;
  model?: string;
  fastModel?: string;
  profile?: ProfileId | "auto";
  contextWindow?: number;
  maxOutputTokens?: number;
  effort?: EffortMode;
  mode?: PermissionMode;
  antiLoop?: boolean;
  allowRemote?: boolean;
  allowSecrets?: boolean;
  keepEnv?: boolean;
  trustRepo?: boolean;
  persistSession?: boolean;
  xmlToolCalls?: boolean;
  maxTurnsPerPrompt?: number;
  showFullThinking?: boolean;
}

export function readPersistedConfig(env: NodeJS.ProcessEnv = process.env): PersistedConfig {
  const { configFile } = getPaths(env);
  if (!fs.existsSync(configFile)) return {};
  try {
    const raw = fs.readFileSync(configFile, "utf8");
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    return parsed as PersistedConfig;
  } catch {
    return {};
  }
}

export function saveConfig(partial: PersistedConfig, env: NodeJS.ProcessEnv = process.env): QCodePaths {
  const paths = getPaths(env);
  const existing = readPersistedConfig(env);
  const merged: PersistedConfig = { ...existing, ...partial };
  writePrivateFile(paths.configFile, `${JSON.stringify(merged, null, 2)}\n`);
  return paths;
}

export interface ConfigOverrides {
  backend?: BackendKind;
  baseUrl?: string;
  apiKey?: string;
  model?: string;
  fastModel?: string;
  profile?: ProfileId | "auto";
  contextWindow?: number;
  maxOutputTokens?: number;
  effort?: EffortMode;
  mode?: PermissionMode;
  antiLoop?: boolean;
  allowRemote?: boolean;
  allowSecrets?: boolean;
  keepEnv?: boolean;
  trustRepo?: boolean;
  persistSession?: boolean;
  xmlToolCalls?: boolean;
  maxTurnsPerPrompt?: number;
  showFullThinking?: boolean;
}

function parseBoolEnv(value: string | undefined): boolean | undefined {
  if (value === undefined) return undefined;
  const lower = value.trim().toLowerCase();
  if (lower === "1" || lower === "true" || lower === "yes") return true;
  if (lower === "0" || lower === "false" || lower === "no") return false;
  return undefined;
}

function parseIntEnv(value: string | undefined): number | undefined {
  if (value === undefined || value.trim() === "") return undefined;
  const num = Number.parseInt(value.trim(), 10);
  return Number.isFinite(num) && num > 0 ? num : undefined;
}

export function loadConfig(
  overrides: ConfigOverrides = {},
  env: NodeJS.ProcessEnv = process.env,
): QCodeConfig {
  const saved = readPersistedConfig(env);
  const hw = detectHardware();

  const envProfile = env.QCODE_PROFILE;
  const profileOverride: ProfileId | "auto" =
    overrides.profile ??
    (envProfile && (envProfile === "auto" || isValidProfileId(envProfile)) ? envProfile : undefined) ??
    saved.profile ??
    "auto";

  const profile = selectProfile(hw.totalMemGb, profileOverride);

  const envBackend = env.QCODE_BACKEND;
  const backend: BackendKind =
    overrides.backend ??
    (envBackend && isBackendKind(envBackend) ? envBackend : undefined) ??
    (saved.backend && isBackendKind(saved.backend) ? saved.backend : undefined) ??
    "omlx";

  const allowRemote =
    overrides.allowRemote ??
    parseBoolEnv(env.QCODE_ALLOW_REMOTE) ??
    saved.allowRemote ??
    false;

  const baseUrlRaw =
    overrides.baseUrl ??
    env.QCODE_BASE_URL ??
    (saved.backend === backend && saved.baseUrl ? saved.baseUrl : undefined) ??
    DEFAULT_BACKEND_URLS[backend];
  const baseUrl = stripTrailingSlash(baseUrlRaw);

  const savedProfileResolved = saved.profile && saved.profile !== "auto" ? saved.profile : undefined;
  const profileSwitched = Boolean(
    overrides.profile &&
      overrides.profile !== "auto" &&
      savedProfileResolved !== overrides.profile,
  );

  const model =
    overrides.model ??
    env.QCODE_MODEL ??
    (!profileSwitched && saved.backend === backend && saved.model ? saved.model : undefined) ??
    defaultModelForBackend(backend, profile.id);

  const fastModel = overrides.fastModel ?? env.QCODE_FAST_MODEL ?? saved.fastModel;

  const envEffort = env.QCODE_EFFORT;
  const effort: EffortMode =
    overrides.effort ??
    (envEffort && isEffortMode(envEffort) ? envEffort : undefined) ??
    (saved.effort && isEffortMode(saved.effort) ? saved.effort : undefined) ??
    "auto";

  const envMode = env.QCODE_MODE;
  const mode: PermissionMode =
    overrides.mode ??
    (envMode && isPermissionMode(envMode) ? envMode : undefined) ??
    (saved.mode && isPermissionMode(saved.mode) ? saved.mode : undefined) ??
    "default";

  const contextWindow =
    overrides.contextWindow ??
    parseIntEnv(env.QCODE_CONTEXT) ??
    (!profileSwitched ? saved.contextWindow : undefined) ??
    profile.contextWindow;

  const maxOutputTokens =
    overrides.maxOutputTokens ??
    (!profileSwitched ? saved.maxOutputTokens : undefined) ??
    profile.maxOutputTokens;

  const apiKey = overrides.apiKey ?? env.QCODE_API_KEY ?? saved.apiKey ?? backend;

  const noPersistEnv = parseBoolEnv(env.QCODE_NO_PERSIST);
  const persistSession =
    overrides.persistSession ??
    (noPersistEnv !== undefined ? !noPersistEnv : undefined) ??
    saved.persistSession ??
    true;

  return {
    backend,
    baseUrl,
    apiKey,
    model,
    fastModel,
    profile: profile.id,
    profileOverride,
    contextWindow,
    maxOutputTokens,
    effort,
    mode,
    antiLoop: overrides.antiLoop ?? parseBoolEnv(env.QCODE_ANTI_LOOP) ?? saved.antiLoop ?? false,
    allowRemote,
    allowSecrets: overrides.allowSecrets ?? parseBoolEnv(env.QCODE_ALLOW_SECRETS) ?? saved.allowSecrets ?? false,
    keepEnv: overrides.keepEnv ?? parseBoolEnv(env.QCODE_KEEP_ENV) ?? saved.keepEnv ?? false,
    trustRepo: overrides.trustRepo ?? parseBoolEnv(env.QCODE_TRUST_REPO) ?? saved.trustRepo ?? false,
    persistSession,
    xmlToolCalls:
      overrides.xmlToolCalls ?? parseBoolEnv(env.QCODE_XML_TOOL_CALLS) ?? saved.xmlToolCalls ?? false,
    maxTurnsPerPrompt: overrides.maxTurnsPerPrompt ?? saved.maxTurnsPerPrompt ?? 30,
    showFullThinking: overrides.showFullThinking ?? saved.showFullThinking ?? false,
  };
}
