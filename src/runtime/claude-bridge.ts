import { spawn } from "node:child_process";
import { assertLocalUrl, ensureLoopbackNoProxy, ensurePrivateDir, getPaths, stripTrailingV1 } from "../config.ts";
import type { QCodeConfig } from "../types.ts";
import { ansi } from "../ui/ansi.ts";

const EXTRA_STRIPPED_SECRET_VARS = [
  "OPENAI_API_KEY",
  "AWS_ACCESS_KEY_ID",
  "AWS_SECRET_ACCESS_KEY",
  "AWS_SESSION_TOKEN",
  "GITHUB_TOKEN",
  "GH_TOKEN",
  "GITLAB_TOKEN",
  "NPM_TOKEN",
] as const;

export function buildClaudeBridgeEnv(
  config: QCodeConfig,
  baseEnv: NodeJS.ProcessEnv = process.env,
): NodeJS.ProcessEnv {
  assertLocalUrl(config.baseUrl, config.allowRemote);

  const paths = getPaths(baseEnv);
  const env: NodeJS.ProcessEnv = { ...baseEnv };

  // Never send personal/cloud auth tokens to the local backend.
  delete env.ANTHROPIC_API_KEY;
  delete env.ANTHROPIC_OAUTH_TOKEN;
  delete env.CLAUDE_CODE_OAUTH_TOKEN;
  delete env.ANTHROPIC_CUSTOM_HEADERS;
  delete env.CLAUDE_CODE_USE_BEDROCK;
  delete env.CLAUDE_CODE_USE_VERTEX;
  delete env.CLAUDE_CODE_USE_FOUNDRY;
  delete env.AWS_BEARER_TOKEN_BEDROCK;

  if (!config.keepEnv) {
    for (const key of EXTRA_STRIPPED_SECRET_VARS) {
      delete env[key];
    }
  }

  if (!config.allowRemote) {
    delete env.HTTP_PROXY;
    delete env.HTTPS_PROXY;
    delete env.ALL_PROXY;
    delete env.http_proxy;
    delete env.https_proxy;
    delete env.all_proxy;
    const noProxy = ["127.0.0.1", "localhost", "::1"].join(",");
    env.NO_PROXY = noProxy;
    env.no_proxy = noProxy;
  } else {
    ensureLoopbackNoProxy(env);
  }

  const fastModel = config.fastModel || config.model;
  env.CLAUDE_CONFIG_DIR = paths.claudeProfileDir;
  env.ANTHROPIC_BASE_URL = stripTrailingV1(config.baseUrl);
  env.ANTHROPIC_AUTH_TOKEN = config.apiKey || config.backend;
  env.ANTHROPIC_MODEL = config.model;
  env.ANTHROPIC_DEFAULT_SONNET_MODEL = config.model;
  env.ANTHROPIC_DEFAULT_OPUS_MODEL = config.model;
  env.ANTHROPIC_DEFAULT_HAIKU_MODEL = fastModel;
  env.CLAUDE_CODE_SUBAGENT_MODEL = fastModel;
  env.CLAUDE_CODE_MAX_CONTEXT_TOKENS = String(config.contextWindow);
  env.CLAUDE_CODE_MAX_OUTPUT_TOKENS = String(config.maxOutputTokens);
  env.CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1";
  env.DISABLE_TELEMETRY = "1";
  env.DISABLE_ERROR_REPORTING = "1";
  env.API_TIMEOUT_MS = "1800000";

  return env;
}

export async function runClaudeBridge(
  config: QCodeConfig,
  passthroughArgs: string[],
  baseEnv: NodeJS.ProcessEnv = process.env,
): Promise<number> {
  const paths = getPaths(baseEnv);
  const env = buildClaudeBridgeEnv(config, baseEnv);
  ensurePrivateDir(paths.claudeProfileDir);
  const args = ["--exclude-dynamic-system-prompt-sections", ...passthroughArgs];

  process.stdout.write(
    `${ansi.dim(`Launching isolated Claude Code -> ${env.ANTHROPIC_BASE_URL} (${config.model}) [profile: ${paths.claudeProfileDir}]`)}\n`,
  );

  return await new Promise<number>((resolve) => {
    const child = spawn("claude", args, { env, stdio: "inherit" });
    child.on("close", (code) => resolve(code ?? 0));
    child.on("error", (err) => {
      process.stderr.write(`${ansi.red(`Failed to launch claude: ${err.message}`)}\n`);
      resolve(1);
    });
  });
}