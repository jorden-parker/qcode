import { execFileSync } from "node:child_process";
import os from "node:os";
import type { HardwareInfo, HardwareProfile, ProfileId } from "./types.ts";

export const HARDWARE_PROFILES: Record<ProfileId, HardwareProfile> = {
  "m-64gb": {
    id: "m-64gb",
    label: "Apple Silicon 64 GB+",
    minMemGb: 64,
    omlxModel: "mlx-community/Qwen4-35B-A3B-6bit",
    omlxMtpModel: "mlx-community/Qwen4-35B-A3B-oQ6e-mtp",
    omlxDraftModel: "RadixArk/Qwen4-35B-A3B-Dflash2",
    llamaModel: "ggml-org/Qwen4-35B-A3B-GGUF:Q8_0",
    llamaAltModel: "unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K",
    lmstudioModel: "qwen/qwen4-35b-a3b",
    ollamaModel: "qwen4:35b-a3b",
    contextWindow: 131072,
    maxOutputTokens: 16384,
    kvCacheType: "q8_0",
    kvCacheScheme: "affine8",
    pleSsdOffload: false,
    cacheRamMb: 24576,
    notes: "Full 6-bit Qwen4-35B-A3B with generous KV cache headroom (up to 256K context).",
  },
  "m4-48gb": {
    id: "m4-48gb",
    label: "MacBook Pro M4 Pro 48 GB",
    minMemGb: 36,
    omlxModel: "mlx-community/Qwen4-35B-A3B-4bit",
    omlxMtpModel: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
    omlxDraftModel: "RadixArk/Qwen4-35B-A3B-Dflash2",
    llamaModel: "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
    llamaAltModel: "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
    lmstudioModel: "qwen/qwen4-35b-a3b",
    ollamaModel: "qwen4:35b-a3b",
    contextWindow: 131072,
    maxOutputTokens: 16384,
    kvCacheType: "q8_0",
    kvCacheScheme: "affine8",
    pleSsdOffload: true,
    cacheRamMb: 16384,
    notes: "Streams Qwen4's ~20B PLE/N-gram table from NVMe (frees ~11–18 GB) so 128K context fits cleanly beside macOS.",
  },
  "m-16gb": {
    id: "m-16gb",
    label: "Apple Silicon 16–32 GB",
    minMemGb: 8,
    omlxModel: "mlx-community/Qwen3.5-9B-MTP-4bit",
    omlxMtpModel: "mlx-community/Qwen3.5-9B-MTP-4bit",
    omlxDraftModel: "",
    llamaModel: "unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
    llamaAltModel: "lmstudio-community/Qwen3.5-9B-GGUF:Q4_K_M",
    lmstudioModel: "qwen/qwen3.5-9b",
    ollamaModel: "qwen3.5:9b",
    contextWindow: 32768,
    maxOutputTokens: 8192,
    kvCacheType: "q8_0",
    kvCacheScheme: "affine8",
    pleSsdOffload: false,
    cacheRamMb: 4096,
    notes: "Compact 4-bit Qwen3.5-9B model sized for 16–32 GB unified memory.",
  },
};

function readSysctl(key: string): string | null {
  if (process.platform !== "darwin") return null;
  try {
    return execFileSync("sysctl", ["-n", key], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    }).trim();
  } catch {
    return null;
  }
}

export function detectHardware(override?: {
  cpu?: string;
  totalMemBytes?: number;
  wiredLimitMb?: number;
}): HardwareInfo {
  const cpu =
    override?.cpu ??
    readSysctl("machdep.cpu.brand_string") ??
    os.cpus()[0]?.model ??
    `${process.platform}-${process.arch}`;

  const sysctlMem = override?.totalMemBytes === undefined ? readSysctl("hw.memsize") : null;
  const parsedMem = sysctlMem ? Number.parseInt(sysctlMem, 10) : NaN;
  const totalMemBytes =
    override?.totalMemBytes ?? (Number.isFinite(parsedMem) && parsedMem > 0 ? parsedMem : os.totalmem());

  const totalMemGb = Math.round(totalMemBytes / (1024 * 1024 * 1024));

  const rawWired = override?.wiredLimitMb === undefined ? readSysctl("iogpu.wired_limit_mb") : null;
  const parsedWired = rawWired ? Number.parseInt(rawWired, 10) : NaN;
  const wiredLimitMb =
    override?.wiredLimitMb ?? (Number.isFinite(parsedWired) && parsedWired >= 0 ? parsedWired : 0);

  return {
    cpu,
    totalMemBytes,
    totalMemGb,
    wiredLimitMb,
    platform: process.platform,
    arch: process.arch,
  };
}

export function selectProfile(memGb: number, override?: ProfileId | "auto"): HardwareProfile {
  if (override && override !== "auto") {
    return HARDWARE_PROFILES[override];
  }
  if (memGb >= 64) return HARDWARE_PROFILES["m-64gb"];
  if (memGb >= 36) return HARDWARE_PROFILES["m4-48gb"];
  return HARDWARE_PROFILES["m-16gb"];
}

export function isValidProfileId(value: string): value is ProfileId {
  return value === "m4-48gb" || value === "m-16gb" || value === "m-64gb";
}

export function computeSafeWiredLimitMb(totalMemGb: number): {
  recommendedMb: number;
  reserveGb: number;
  macOsDefaultApproxMb: number;
} {
  const safeMemGb = Math.max(8, Math.round(totalMemGb));
  const reserveGb = safeMemGb < 32 ? Math.max(4, Math.ceil(safeMemGb * 0.25)) : 8;
  const recommendedGb = Math.max(4, safeMemGb - reserveGb);
  const macOsDefaultApproxMb = Math.round(safeMemGb * 1024 * (safeMemGb >= 36 ? 0.75 : 0.67));
  return {
    recommendedMb: recommendedGb * 1024,
    reserveGb,
    macOsDefaultApproxMb,
  };
}
