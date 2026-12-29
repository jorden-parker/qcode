import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { getPaths } from "../config.ts";
import { computeSafeWiredLimitMb, detectHardware, selectProfile } from "../hardware.ts";
import { LocalLlmClient } from "../llm/client.ts";
import type { QCodeConfig } from "../types.ts";
import { ansi, renderTable } from "../ui/ansi.ts";
import { checkLlamaVersionForModel, detectLlamaServerVersion } from "./server.ts";
import { findCommand } from "./setup.ts";

interface CheckRow {
  area: string;
  status: "OK" | "WARN" | "FAIL";
  detail: string;
}

function statusBadge(s: CheckRow["status"]): string {
  if (s === "OK") return ansi.green("OK");
  if (s === "WARN") return ansi.yellow("WARN");
  return ansi.red("FAIL");
}

export async function runDoctor(
  config: QCodeConfig,
  env: NodeJS.ProcessEnv = process.env,
): Promise<number> {
  const home = env.HOME || os.homedir();
  const hw = detectHardware();
  const profile = selectProfile(hw.totalMemGb, config.profileOverride);
  const paths = getPaths(env);
  const rows: CheckRow[] = [];

  rows.push({
    area: "Hardware",
    status: "OK",
    detail: `${hw.cpu} · ${hw.totalMemGb} GB RAM -> profile ${profile.id} (${profile.label})`,
  });

  if (hw.platform === "darwin") {
    const limit = computeSafeWiredLimitMb(hw.totalMemGb);
    const current = hw.wiredLimitMb > 0 ? `${hw.wiredLimitMb} MB` : `macOS default (~${limit.macOsDefaultApproxMb} MB)`;
    const ok = hw.wiredLimitMb >= limit.recommendedMb || hw.totalMemGb >= 64;
    rows.push({
      area: "Metal Wired Cap",
      status: ok ? "OK" : "WARN",
      detail: `${current}; recommended on ${hw.totalMemGb} GB: ${limit.recommendedMb} MB (run: qcode tune)`,
    });
  }

  for (const tool of ["omlx", "splash", "llama-server", "lms", "ollama"]) {
    const found = findCommand(tool);
    if (tool === "llama-server" && found) {
      const llamaVer = detectLlamaServerVersion(found);
      const verLabel = llamaVer
        ? [llamaVer.semver ? `v${llamaVer.semver}` : null, llamaVer.build !== null ? `build ${llamaVer.build}` : null]
            .filter(Boolean)
            .join(", ")
        : "";
      const verCheck =
        config.backend === "llama" ? checkLlamaVersionForModel(config.model, llamaVer) : { ok: true };
      rows.push({
        area: `Engine: ${tool}`,
        status: verCheck.ok ? "OK" : "FAIL",
        detail: verCheck.ok
          ? `${found}${verLabel ? ` (${verLabel})` : ""}`
          : `${found}${verLabel ? ` (${verLabel})` : ""} — ${verCheck.reason ?? "outdated"} (run: ${verCheck.fixCommand ?? "brew update && brew upgrade llama.cpp"})`,
      });
      continue;
    }
    rows.push({
      area: `Engine: ${tool}`,
      status: found ? "OK" : tool === config.backend || (tool === "llama-server" && config.backend === "llama") ? "FAIL" : "WARN",
      detail: found ?? "not installed",
    });
  }

  for (const tool of ["git", "rg", "bun", "node", "claude"]) {
    const found = findCommand(tool);
    rows.push({
      area: `Tool: ${tool}`,
      status: found ? "OK" : "WARN",
      detail: found ?? "not found",
    });
  }

  const client = new LocalLlmClient(config);
  const health = await client.healthCheck(2500);
  rows.push({
    area: `Backend (${config.backend})`,
    status: health.ok ? "OK" : "WARN",
    detail: health.ok
      ? `${config.baseUrl} reachable (${health.latencyMs}ms) · models: ${health.models.join(", ") || "(none loaded)"}`
      : `${config.baseUrl} unreachable (${health.error ?? "offline"})`,
  });

  const omlxSettings = path.join(home, ".omlx", "settings.json");
  if (fs.existsSync(omlxSettings)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(omlxSettings, "utf8")) as { host?: unknown };
      const host = typeof parsed.host === "string" ? parsed.host.trim().toLowerCase() : "";
      const isLoopback = !host || host === "127.0.0.1" || host === "localhost" || host === "::1" || host === "[::1]";
      rows.push({
        area: "oMLX Host",
        status: isLoopback ? "OK" : "WARN",
        detail: isLoopback
          ? `${host || "127.0.0.1"} (loopback)`
          : `Non-loopback host "${host}" configured in ${omlxSettings}`,
      });
    } catch {
      rows.push({ area: "oMLX Host", status: "WARN", detail: `Could not parse ${omlxSettings}` });
    }
  }

  const omlxModelSettings = path.join(home, ".omlx", "model_settings.json");
  if (fs.existsSync(omlxModelSettings)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(omlxModelSettings, "utf8")) as {
        models?: Record<string, Record<string, unknown>>;
      };
      const entries = Object.entries(parsed.models ?? {});
      if (entries.length > 0) {
        const [key, cfg] = entries[0]!;
        const trustRemote = Boolean(cfg.trust_remote_code);
        const flags = [
          `trust_remote_code=${String(trustRemote)}`,
          `ple_ssd_offload=${String(Boolean(cfg.qwen4_ple_ssd_offload))}`,
          `turboquant_kv=${String(Boolean(cfg.turboquant_kv_enabled))}`,
          cfg.external_engine ? `engine=${String(cfg.external_engine)}` : "engine=in-process",
          cfg.dflash_enabled ? "dflash=on" : cfg.mtp_enabled ? "mtp=on" : "spec=off",
        ].join(", ");
        rows.push({
          area: "oMLX Config",
          status: trustRemote ? "WARN" : "OK",
          detail: `${key}: ${flags}`,
        });
      }
    } catch {
      rows.push({ area: "oMLX Config", status: "WARN", detail: `Could not parse ${omlxModelSettings}` });
    }
  } else if (config.backend === "omlx") {
    rows.push({
      area: "oMLX Config",
      status: "WARN",
      detail: `Missing ${omlxModelSettings} (run: qcode setup)`,
    });
  }

  rows.push({
    area: "qcode Paths",
    status: "OK",
    detail: `config=${paths.configFile} | sessions=${paths.sessionsDir}`,
  });

  process.stdout.write(`${ansi.bold("qcode doctor")}\n\n`);
  process.stdout.write(
    `${renderTable(
      ["Check", "Status", "Detail"],
      rows.map((r) => [r.area, statusBadge(r.status), r.detail]),
    )}\n`,
  );

  const hasFail = rows.some((r) => r.status === "FAIL");
  return hasFail ? 1 : 0;
}
