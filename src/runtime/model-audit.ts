import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { defaultModelForBackend } from "../config.ts";
import type { BackendKind, HardwareProfile } from "../types.ts";
import { ansi, renderTable, sanitizeTerminalText } from "../ui/ansi.ts";

export interface PinnedHfModel {
  revision: string;
  auditedAt: string;
  allowedPyFileSha256: Record<string, string>;
  ignoreUnloadedHelperPy?: readonly string[];
  notes?: string;
}

export interface PinnedOllamaModel {
  configDigest: string;
  modelDigest: string;
  auditedAt: string;
}

export const OFFICIAL_QWEN4_PY_SHA256: Record<string, string> = {
  "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
  "processing_qwen4.py": "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8",
  "qwen4_detector.py": "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05",
  "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
};

export const PINNED_HF_MODELS: Record<string, PinnedHfModel> = {
  "mlx-community/Qwen4-35B-A3B-6bit": {
    revision: "019909c5435af1b764de1d342cfd710d1e90fbcb",
    auditedAt: "2026-12-29",
    allowedPyFileSha256: {},
  },
  "mlx-community/Qwen4-35B-A3B-oQ6e-mtp": {
    revision: "02b161778cddb03fa5e4374f23862949d2397bc5",
    auditedAt: "2026-12-29",
    allowedPyFileSha256: OFFICIAL_QWEN4_PY_SHA256,
    notes: "oMLX 0.8.6+ loads repo tokenizer Python code even when trust_remote_code=false.",
  },
  "mlx-community/Qwen4-35B-A3B-4bit": {
    revision: "8f55c0174eea7d6ee46ccaefdc1b59b219800209",
    auditedAt: "2026-12-29",
    allowedPyFileSha256: {},
  },
  "mlx-community/Qwen4-35B-A3B-oQ4e-mtp": {
    revision: "d1223e32c3fcd2bcd984824c7ec2f5d7bd55921e",
    auditedAt: "2026-12-29",
    allowedPyFileSha256: OFFICIAL_QWEN4_PY_SHA256,
    notes: "oMLX 0.8.6+ loads repo tokenizer Python code even when trust_remote_code=false.",
  },
  "mlx-community/Qwen3.5-9B-MTP-4bit": {
    revision: "222dfd2c23fc9518d7b817e4f8e0cb0571787489",
    auditedAt: "2026-12-29",
    allowedPyFileSha256: {},
  },
  "RadixArk/Qwen4-35B-A3B-Dflash2": {
    revision: "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
    auditedAt: "2026-12-29",
    allowedPyFileSha256: {},
  },
  "ggml-org/Qwen4-35B-A3B-GGUF": {
    revision: "3491e7cd686ae33d406931faf76db98fc6cb9c06",
    auditedAt: "2026-12-29",
    allowedPyFileSha256: {},
  },
  "unsloth/Qwen4-35B-A3B-GGUF": {
    revision: "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda",
    auditedAt: "2026-12-29",
    allowedPyFileSha256: {},
    ignoreUnloadedHelperPy: ["MTP/graft_mtp.py", "engram/set_split.py"],
  },
  "unsloth/Qwen3.5-9B-GGUF": {
    revision: "3885219b6810b007914f3a7950a8d1b469d598a5",
    auditedAt: "2026-12-29",
    allowedPyFileSha256: {},
  },
  "lmstudio-community/Qwen3.5-9B-GGUF": {
    revision: "1379f25c6b505a3fc737bd7818cb09389cf807c1",
    auditedAt: "2026-12-29",
    allowedPyFileSha256: {},
  },
  "lmstudio-community/Qwen4-35B-A3B-GGUF": {
    revision: "bfb8d610311d828f233e15a756c7e99210ec1bf2",
    auditedAt: "2026-12-29",
    allowedPyFileSha256: {},
  },
};

export const PINNED_OLLAMA_MODELS: Record<string, PinnedOllamaModel> = {
  "qwen4:35b-a3b": {
    configDigest: "sha256:8115ca07fd44ac710963c7365d61228472817ef81fc0676258218c05ec44eab3",
    modelDigest: "sha256:daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5",
    auditedAt: "2026-12-29",
  },
  "qwen3.5:9b": {
    configDigest: "sha256:08f9698c1116d2ba3d2c1751f6e98919823e13bb28ff5eb7451c7bc9b40907c5",
    modelDigest: "sha256:02d45dc1cf451ba2475ac33b301c2dd8f985abe4c182ce04a1f2f5bf0260278d",
    auditedAt: "2026-12-29",
  },
};

const LMSTUDIO_HF_MAP: Record<string, string> = {
  "qwen/qwen4-35b-a3b": "lmstudio-community/Qwen4-35B-A3B-GGUF",
  "qwen/qwen3.5-9b": "lmstudio-community/Qwen3.5-9B-GGUF",
};

const DANGEROUS_EXTENSIONS = [
  ".pkl",
  ".pickle",
  ".pt",
  ".pth",
  ".bin",
  ".ckpt",
  ".exe",
  ".dll",
  ".so",
  ".dylib",
  ".sh",
  ".bat",
  ".ps1",
  ".command",
];

const ALLOWED_OLLAMA_MEDIA_TYPES = new Set([
  "application/vnd.ollama.image.model",
  "application/vnd.ollama.image.projector",
  "application/vnd.ollama.image.template",
  "application/vnd.ollama.image.license",
  "application/vnd.ollama.image.params",
  "application/vnd.ollama.image.system",
  "application/vnd.ollama.image.adapter",
  "application/vnd.ollama.image.messages",
]);

const MAX_AUDIT_TEXT_BYTES = 256 * 1024;
const DEFAULT_FETCH_TIMEOUT_MS = 10_000;

export interface AuditFinding {
  severity: "OK" | "WARN" | "FAIL";
  check: string;
  detail: string;
}

export interface ModelAuditReport {
  ok: boolean;
  target: string;
  backend: BackendKind;
  source: "huggingface" | "ollama" | "lmstudio" | "local";
  revision?: string;
  pinnedRevision?: string;
  fileCount: number;
  findings: AuditFinding[];
}

export interface ParsedHfModelRef {
  repo: string;
  quant?: string;
  revision?: string;
}

export interface AuditOptions {
  revision?: string;
  allowModelCode?: boolean;
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
}

export interface HfSiblingInfo {
  rfilename: string;
  securityStatus?: string;
}

export interface HfManifestAuditInput {
  modelRef: string;
  repo: string;
  quant?: string;
  backend: BackendKind;
  sha?: string;
  expectedRevision?: string;
  files: HfSiblingInfo[];
  configAutoMap?: Record<string, unknown>;
  tokenizerAutoMap?: Record<string, unknown>;
  chatTemplate?: string;
  pyFileContents?: Record<string, string>;
  allowModelCode?: boolean;
}

export interface OllamaManifestLayer {
  mediaType?: string;
  digest?: string;
  size?: number;
}

export interface OllamaManifestAuditInput {
  modelTag: string;
  backend: BackendKind;
  schemaVersion?: number;
  configDigest?: string;
  layers: OllamaManifestLayer[];
  communityNamespace?: boolean;
}

export function sha256Hex(content: string | Buffer): string {
  return crypto.createHash("sha256").update(content).digest("hex");
}

export function validateRevisionArg(revision: string): string {
  const trimmed = revision.trim();
  if (!trimmed || trimmed.startsWith("-") || !/^[a-zA-Z0-9._/-]+$/.test(trimmed) || trimmed.includes("..")) {
    throw new Error(`Invalid revision "${revision}".`);
  }
  return trimmed;
}

export function parseHfModelRef(ref: string): ParsedHfModelRef {
  let body = ref.trim();
  let revision: string | undefined;
  const atIdx = body.lastIndexOf("@");
  if (atIdx !== -1) {
    revision = body.slice(atIdx + 1).trim() || undefined;
    body = body.slice(0, atIdx).trim();
  }
  const colonIdx = body.indexOf(":");
  if (colonIdx !== -1) {
    const repo = body.slice(0, colonIdx).trim();
    const quant = body.slice(colonIdx + 1).trim() || undefined;
    return { repo, quant, revision };
  }
  return { repo: body, revision };
}

export function getPinnedHfModel(modelRef: string): PinnedHfModel | undefined {
  const { repo } = parseHfModelRef(modelRef);
  return PINNED_HF_MODELS[repo];
}

export function getPinnedHfRevision(modelRef: string): string | undefined {
  return getPinnedHfModel(modelRef)?.revision;
}

function validateHfRepoName(repo: string): string {
  const trimmed = repo.trim();
  if (
    !trimmed ||
    trimmed.startsWith("-") ||
    trimmed.includes("..") ||
    !/^[a-zA-Z0-9_.-]+\/[a-zA-Z0-9_.-]+$/.test(trimmed)
  ) {
    throw new Error(`Invalid Hugging Face repository identifier "${repo}".`);
  }
  return trimmed;
}

export function scanPythonSource(filePath: string, content: string): string[] {
  const patterns: Array<[RegExp, string]> = [
    [/\bsubprocess\b/, "subprocess"],
    [/\bos\.system\b/, "os.system"],
    [/\bos\.popen\b/, "os.popen"],
    [/\beval\s*\(/, "eval()"],
    [/\bexec\s*\(/, "exec()"],
    [/\b__import__\b/, "__import__"],
    [/\bimportlib\b/, "importlib"],
    [/\bsocket\b/, "socket"],
    [/\burllib\b/, "urllib"],
    [/\brequests\b/, "requests"],
    [/\bhttpx\b/, "httpx"],
    [/\bhttp\.client\b/, "http.client"],
    [/\bctypes\b/, "ctypes"],
    [/\bpickle\b/, "pickle"],
    [/\bmarshal\b/, "marshal"],
    [/\bos\.environ\b/, "os.environ"],
    [/\bgetenv\b/, "getenv"],
    [/\bPopen\b/, "Popen"],
    [/\bwebbrowser\b/, "webbrowser"],
  ];

  const hits: string[] = [];
  const lines = content.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i] ?? "";
    for (const [re, label] of patterns) {
      if (re.test(line)) {
        hits.push(`${filePath}:${i + 1} (${label})`);
      }
    }
  }
  return hits;
}

export function scanJinjaTemplate(content: string): string[] {
  const patterns: Array<[RegExp, string]> = [
    [/__class__/i, "__class__"],
    [/__mro__/i, "__mro__"],
    [/__subclasses__/i, "__subclasses__"],
    [/__globals__/i, "__globals__"],
    [/__builtins__/i, "__builtins__"],
    [/\bcycler\b/i, "cycler"],
    [/\blipsum\b/i, "lipsum"],
    [/\bpopen\b/i, "popen"],
  ];

  const found: string[] = [];
  for (const [re, label] of patterns) {
    if (re.test(content)) found.push(label);
  }
  return found;
}

function isDangerousExtension(fileName: string): boolean {
  const lower = fileName.toLowerCase();
  return DANGEROUS_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

function isAuxiliaryGguf(fileName: string): boolean {
  const lower = fileName.toLowerCase();
  const base = path.posix.basename(lower);
  if (lower.startsWith("engram/")) return true;
  if (base.startsWith("mmproj-")) return true;
  if (base.startsWith("mtp-") || base.startsWith("dflash-")) return true;
  return false;
}

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function matchesGgufQuant(files: string[], quant: string): boolean {
  const qLower = quant.toLowerCase();
  const rootRe = new RegExp(
    `(?:^|[-_])(?<!ud-)${escapeRegex(qLower)}(?:-\\d+-of-\\d+)?\\.gguf$`,
    "i",
  );
  return files.some((file) => {
    const lower = file.toLowerCase();
    if (!lower.endsWith(".gguf")) return false;
    if (isAuxiliaryGguf(file)) return false;
    if (file.includes("/")) {
      return file.split("/")[0]?.toLowerCase() === qLower;
    }
    return rootRe.test(lower);
  });
}

function hasAutoMap(obj: Record<string, unknown> | undefined): boolean {
  return Boolean(obj && typeof obj === "object" && Object.keys(obj).length > 0);
}

function checkAutoMapEntries(
  autoMap: Record<string, unknown> | undefined,
  verifiedPyFiles: Set<string>,
): { allCovered: boolean; entries: string[] } {
  if (!autoMap) return { allCovered: true, entries: [] };
  const entries: string[] = [];
  let allCovered = true;
  for (const [key, value] of Object.entries(autoMap)) {
    const values = Array.isArray(value) ? value : [value];
    for (const item of values) {
      if (typeof item !== "string" || !item.trim()) continue;
      entries.push(`${key}=${item}`);
      const modulePart = item.split(".")[0]?.trim() ?? "";
      const expectedPy = modulePart ? `${modulePart}.py` : "";
      if (!expectedPy || !verifiedPyFiles.has(expectedPy)) {
        allCovered = false;
      }
    }
  }
  return { allCovered, entries };
}

export function auditHfManifest(input: HfManifestAuditInput): ModelAuditReport {
  const findings: AuditFinding[] = [];
  const pinned = PINNED_HF_MODELS[input.repo];
  const fileNames = input.files.map((f) => f.rfilename);

  // 1. Revision check
  if (input.expectedRevision) {
    if (!input.sha || !input.sha.toLowerCase().startsWith(input.expectedRevision.toLowerCase())) {
      findings.push({
        severity: "FAIL",
        check: "Revision",
        detail: `Expected revision ${input.expectedRevision}, got ${input.sha ?? "(missing)"}`,
      });
    } else {
      findings.push({
        severity: "OK",
        check: "Revision",
        detail: `Pinned to ${input.sha.slice(0, 12)}${pinned ? ` (audited ${pinned.auditedAt})` : ""}`,
      });
    }
  } else if (input.sha) {
    findings.push({
      severity: "WARN",
      check: "Revision",
      detail: `Unpinned repo revision ${input.sha.slice(0, 12)}`,
    });
  }

  // 2. Dangerous binary/pickle/script extensions
  const dangerousFiles = fileNames.filter(isDangerousExtension);
  if (dangerousFiles.length > 0) {
    findings.push({
      severity: "FAIL",
      check: "File types",
      detail: `Blocked risky file(s): ${dangerousFiles.slice(0, 10).join(", ")}`,
    });
  } else {
    findings.push({
      severity: "OK",
      check: "File types",
      detail: `No pickle/PyTorch/native/script files among ${fileNames.length} file(s)`,
    });
  }

  // 3. Hugging Face server-side security scans
  const nonSafeScans = input.files.filter(
    (f) => f.securityStatus && f.securityStatus.toLowerCase() !== "safe",
  );
  if (nonSafeScans.length > 0) {
    findings.push({
      severity: "FAIL",
      check: "HF scan",
      detail: nonSafeScans
        .slice(0, 10)
        .map((f) => `${f.rfilename} (${f.securityStatus})`)
        .join(", "),
    });
  } else {
    findings.push({
      severity: "OK",
      check: "HF scan",
      detail: "No Hugging Face security flags",
    });
  }

  // 4. Quant check for llama backend
  if (input.backend === "llama" && input.quant) {
    if (matchesGgufQuant(fileNames, input.quant)) {
      findings.push({
        severity: "OK",
        check: "GGUF quant",
        detail: `Matched primary GGUF quant "${input.quant}"`,
      });
    } else {
      findings.push({
        severity: "FAIL",
        check: "GGUF quant",
        detail: `No primary .gguf file matches quant "${input.quant}" in ${input.repo}`,
      });
    }
  }

  // 5. Python files check
  const pyFiles = fileNames.filter((f) => f.toLowerCase().endsWith(".py"));
  const verifiedPyFiles = new Set<string>();

  if (pyFiles.length === 0) {
    findings.push({
      severity: "OK",
      check: "Python code",
      detail: "No .py files in repository",
    });
  } else if (input.backend === "llama") {
    const ignoredSet = new Set(pinned?.ignoreUnloadedHelperPy ?? []);
    const unknownPy = pyFiles.filter((f) => !ignoredSet.has(f));
    if (unknownPy.length === 0) {
      findings.push({
        severity: "OK",
        check: "Python code",
        detail: `Audited helper script(s) ignored by llama-server -hf: ${pyFiles.join(", ")}`,
      });
    } else {
      findings.push({
        severity: "WARN",
        check: "Python code",
        detail: `Repo contains .py file(s) not downloaded by llama-server -hf: ${unknownPy.join(", ")}`,
      });
    }
  } else {
    const allowedHashes = pinned?.allowedPyFileSha256 ?? {};
    const pyContents = input.pyFileContents ?? {};
    const unverified: string[] = [];
    const scanHits: string[] = [];

    for (const pyFile of pyFiles) {
      const content = pyContents[pyFile];
      const expectedHash = allowedHashes[pyFile];
      if (content !== undefined && expectedHash) {
        const actualHash = sha256Hex(content);
        if (actualHash === expectedHash) {
          verifiedPyFiles.add(pyFile);
          continue;
        }
        unverified.push(`${pyFile} (sha256 mismatch: ${actualHash.slice(0, 12)})`);
      } else {
        unverified.push(pyFile);
      }
      if (content !== undefined) {
        scanHits.push(...scanPythonSource(pyFile, content));
      }
    }

    if (verifiedPyFiles.size > 0 && unverified.length === 0) {
      findings.push({
        severity: "OK",
        check: "Python code",
        detail: `Verified SHA-256 of ${verifiedPyFiles.size} official .py file(s): ${[...verifiedPyFiles].join(", ")}`,
      });
      findings.push({
        severity: "WARN",
        check: "Model runtime",
        detail:
          pinned?.notes ??
          "Repository ships tokenizer Python code that oMLX 0.8.6+ loads even with trust_remote_code=false.",
      });
    } else if (unverified.length > 0) {
      findings.push({
        severity: input.allowModelCode ? "WARN" : "FAIL",
        check: "Python code",
        detail: `Unverified .py file(s): ${unverified.join(", ")}${input.allowModelCode ? " (allowed via --allow-model-code)" : " (pass --allow-model-code only after auditing)"}`,
      });
      if (scanHits.length > 0) {
        findings.push({
          severity: input.allowModelCode ? "WARN" : "FAIL",
          check: "Python scan",
          detail: `Sensitive patterns: ${scanHits.slice(0, 8).join("; ")}`,
        });
      }
    }
  }

  // 6. auto_map check
  const cfgHasAutoMap = hasAutoMap(input.configAutoMap);
  const tokHasAutoMap = hasAutoMap(input.tokenizerAutoMap);
  if (cfgHasAutoMap || tokHasAutoMap) {
    const cfgCheck = checkAutoMapEntries(input.configAutoMap, verifiedPyFiles);
    const tokCheck = checkAutoMapEntries(input.tokenizerAutoMap, verifiedPyFiles);
    const allEntries = [...cfgCheck.entries, ...tokCheck.entries];
    if (input.backend === "llama") {
      findings.push({
        severity: "OK",
        check: "auto_map",
        detail: `Not executed by llama.cpp (${allEntries.join(", ")})`,
      });
    } else if (cfgCheck.allCovered && tokCheck.allCovered) {
      findings.push({
        severity: "WARN",
        check: "auto_map",
        detail: `References verified repo Python code: ${allEntries.join(", ")}`,
      });
    } else {
      findings.push({
        severity: input.allowModelCode ? "WARN" : "FAIL",
        check: "auto_map",
        detail: `Dynamic auto_map entry not covered by verified hashes: ${allEntries.join(", ")}`,
      });
    }
  } else {
    findings.push({
      severity: "OK",
      check: "auto_map",
      detail: "No dynamic auto_map hooks",
    });
  }

  // 7. Jinja chat_template check
  if (input.chatTemplate !== undefined) {
    const sstiHits = scanJinjaTemplate(input.chatTemplate);
    if (sstiHits.length > 0) {
      findings.push({
        severity: "FAIL",
        check: "Chat template",
        detail: `Suspicious Jinja token(s): ${sstiHits.join(", ")}`,
      });
    } else {
      findings.push({
        severity: "OK",
        check: "Chat template",
        detail: "Clean (no SSTI constructs found)",
      });
    }
  }

  const ok = !findings.some((f) => f.severity === "FAIL");
  return {
    ok,
    target: input.modelRef,
    backend: input.backend,
    source: "huggingface",
    revision: input.sha,
    pinnedRevision: pinned?.revision,
    fileCount: fileNames.length,
    findings,
  };
}

export function auditOllamaManifest(input: OllamaManifestAuditInput): ModelAuditReport {
  const findings: AuditFinding[] = [];
  const pinned = PINNED_OLLAMA_MODELS[input.modelTag];

  if (input.communityNamespace) {
    findings.push({
      severity: "WARN",
      check: "Namespace",
      detail: `Community Ollama namespace "${input.modelTag}" (not an official library/ model)`,
    });
  }

  if (input.schemaVersion !== 2) {
    findings.push({
      severity: "FAIL",
      check: "Manifest",
      detail: `Expected Docker manifest schemaVersion 2, got ${String(input.schemaVersion)}`,
    });
  }

  if (!Array.isArray(input.layers) || input.layers.length === 0) {
    findings.push({
      severity: "FAIL",
      check: "Layers",
      detail: "Manifest contains no layers",
    });
  } else {
    const unknownTypes = input.layers
      .map((l) => l.mediaType ?? "(missing)")
      .filter((t) => !ALLOWED_OLLAMA_MEDIA_TYPES.has(t));
    if (unknownTypes.length > 0) {
      findings.push({
        severity: "FAIL",
        check: "Layer types",
        detail: `Unexpected Ollama media type(s): ${unknownTypes.join(", ")}`,
      });
    } else {
      findings.push({
        severity: "OK",
        check: "Layer types",
        detail: `All ${input.layers.length} layer(s) use standard Ollama image media types`,
      });
    }
  }

  const modelLayer = input.layers.find((l) => l.mediaType === "application/vnd.ollama.image.model");
  const modelDigest = modelLayer?.digest;

  if (pinned) {
    const cfgOk = input.configDigest === pinned.configDigest;
    const modOk = modelDigest === pinned.modelDigest;
    if (cfgOk && modOk) {
      findings.push({
        severity: "OK",
        check: "Digest pin",
        detail: `Matches audited digests (${pinned.auditedAt}): model=${modelDigest?.slice(0, 19)}`,
      });
    } else {
      findings.push({
        severity: "WARN",
        check: "Digest pin",
        detail: `Mutable tag drifted since ${pinned.auditedAt}: expected cfg=${pinned.configDigest.slice(0, 19)}/model=${pinned.modelDigest.slice(0, 19)}, got cfg=${input.configDigest?.slice(0, 19) ?? "none"}/model=${modelDigest?.slice(0, 19) ?? "none"}`,
      });
    }
  } else {
    findings.push({
      severity: "WARN",
      check: "Digest pin",
      detail: `Unpinned Ollama model "${input.modelTag}" (model digest: ${modelDigest?.slice(0, 19) ?? "none"})`,
    });
  }

  const ok = !findings.some((f) => f.severity === "FAIL");
  return {
    ok,
    target: input.modelTag,
    backend: input.backend,
    source: "ollama",
    revision: modelDigest,
    pinnedRevision: pinned?.modelDigest,
    fileCount: input.layers.length,
    findings,
  };
}

function walkLocalModelFiles(root: string, dir: string, out: string[], depth: number): void {
  if (depth > 2) return;
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return;
  }
  entries.sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    if (entry.name.startsWith(".")) continue;
    const abs = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walkLocalModelFiles(root, abs, out, depth + 1);
    } else if (entry.isFile()) {
      out.push(path.relative(root, abs).replace(/\\/g, "/"));
    }
  }
}

export function auditLocalModelDir(
  localPath: string,
  opts: { backend?: BackendKind; allowModelCode?: boolean } = {},
): ModelAuditReport {
  const backend = opts.backend ?? "omlx";
  const allowModelCode = Boolean(opts.allowModelCode);
  const findings: AuditFinding[] = [];
  const stat = fs.statSync(localPath);

  if (stat.isFile()) {
    const ext = path.extname(localPath).toLowerCase();
    if (ext === ".gguf" || ext === ".safetensors") {
      findings.push({
        severity: "OK",
        check: "File type",
        detail: `Safe weight format (${ext})`,
      });
    } else if (isDangerousExtension(localPath)) {
      findings.push({
        severity: "FAIL",
        check: "File type",
        detail: `Blocked risky local model file extension (${ext || "unknown"})`,
      });
    } else {
      findings.push({
        severity: "WARN",
        check: "File type",
        detail: `Unexpected local model file extension (${ext || "none"})`,
      });
    }
    return {
      ok: !findings.some((f) => f.severity === "FAIL"),
      target: localPath,
      backend,
      source: "local",
      fileCount: 1,
      findings,
    };
  }

  const relFiles: string[] = [];
  walkLocalModelFiles(localPath, localPath, relFiles, 0);

  const dangerous = relFiles.filter(isDangerousExtension);
  if (dangerous.length > 0) {
    findings.push({
      severity: "FAIL",
      check: "File types",
      detail: `Blocked risky file(s): ${dangerous.slice(0, 10).join(", ")}`,
    });
  } else {
    findings.push({
      severity: "OK",
      check: "File types",
      detail: `No pickle/PyTorch/native/script files among ${relFiles.length} local file(s)`,
    });
  }

  const pyFiles = relFiles.filter((f) => f.toLowerCase().endsWith(".py"));
  const verifiedPyFiles = new Set<string>();
  const unverifiedPy: string[] = [];
  const scanHits: string[] = [];

  for (const pyRel of pyFiles) {
    const abs = path.join(localPath, pyRel);
    try {
      const fStat = fs.statSync(abs);
      if (!fStat.isFile() || fStat.size > MAX_AUDIT_TEXT_BYTES) {
        unverifiedPy.push(`${pyRel} (oversized/unreadable)`);
        continue;
      }
      const content = fs.readFileSync(abs, "utf8");
      const hash = sha256Hex(content);
      const expected = OFFICIAL_QWEN4_PY_SHA256[path.posix.basename(pyRel)];
      if (expected && hash === expected) {
        verifiedPyFiles.add(path.posix.basename(pyRel));
      } else {
        unverifiedPy.push(`${pyRel} (sha256=${hash.slice(0, 12)})`);
        scanHits.push(...scanPythonSource(pyRel, content));
      }
    } catch {
      unverifiedPy.push(`${pyRel} (read error)`);
    }
  }

  if (pyFiles.length === 0) {
    findings.push({
      severity: "OK",
      check: "Python code",
      detail: "No .py files in local model directory",
    });
  } else if (unverifiedPy.length === 0) {
    findings.push({
      severity: "OK",
      check: "Python code",
      detail: `Verified SHA-256 of ${verifiedPyFiles.size} official .py file(s): ${[...verifiedPyFiles].join(", ")}`,
    });
  } else {
    findings.push({
      severity: allowModelCode ? "WARN" : "FAIL",
      check: "Python code",
      detail: `Unverified local .py file(s): ${unverifiedPy.join(", ")}`,
    });
    if (scanHits.length > 0) {
      findings.push({
        severity: allowModelCode ? "WARN" : "FAIL",
        check: "Python scan",
        detail: `Sensitive patterns: ${scanHits.slice(0, 8).join("; ")}`,
      });
    }
  }

  const readLocalJson = (rel: string): Record<string, unknown> | undefined => {
    const abs = path.join(localPath, rel);
    if (!fs.existsSync(abs)) return undefined;
    try {
      const fStat = fs.statSync(abs);
      if (!fStat.isFile() || fStat.size > MAX_AUDIT_TEXT_BYTES) return undefined;
      const parsed = JSON.parse(fs.readFileSync(abs, "utf8")) as unknown;
      return parsed && typeof parsed === "object" && !Array.isArray(parsed)
        ? (parsed as Record<string, unknown>)
        : undefined;
    } catch {
      return undefined;
    }
  };

  const cfg = readLocalJson("config.json");
  const tok = readLocalJson("tokenizer_config.json");
  const cfgAuto =
    cfg?.auto_map && typeof cfg.auto_map === "object" && !Array.isArray(cfg.auto_map)
      ? (cfg.auto_map as Record<string, unknown>)
      : undefined;
  const tokAuto =
    tok?.auto_map && typeof tok.auto_map === "object" && !Array.isArray(tok.auto_map)
      ? (tok.auto_map as Record<string, unknown>)
      : undefined;

  if (hasAutoMap(cfgAuto) || hasAutoMap(tokAuto)) {
    const cfgCheck = checkAutoMapEntries(cfgAuto, verifiedPyFiles);
    const tokCheck = checkAutoMapEntries(tokAuto, verifiedPyFiles);
    const allEntries = [...cfgCheck.entries, ...tokCheck.entries];
    if (cfgCheck.allCovered && tokCheck.allCovered) {
      findings.push({
        severity: "WARN",
        check: "auto_map",
        detail: `References verified local Python code: ${allEntries.join(", ")}`,
      });
    } else {
      findings.push({
        severity: allowModelCode ? "WARN" : "FAIL",
        check: "auto_map",
        detail: `Unverified auto_map entry: ${allEntries.join(", ")}`,
      });
    }
  }

  for (const tplRel of ["chat_template.jinja", "tokenizer-compat/chat_template.jinja"]) {
    const abs = path.join(localPath, tplRel);
    if (!fs.existsSync(abs)) continue;
    try {
      const fStat = fs.statSync(abs);
      if (!fStat.isFile() || fStat.size > MAX_AUDIT_TEXT_BYTES) continue;
      const ssti = scanJinjaTemplate(fs.readFileSync(abs, "utf8"));
      if (ssti.length > 0) {
        findings.push({
          severity: "FAIL",
          check: "Chat template",
          detail: `${tplRel} contains suspicious Jinja token(s): ${ssti.join(", ")}`,
        });
      } else {
        findings.push({
          severity: "OK",
          check: "Chat template",
          detail: `${tplRel} clean`,
        });
      }
      break;
    } catch {
      continue;
    }
  }

  return {
    ok: !findings.some((f) => f.severity === "FAIL"),
    target: localPath,
    backend,
    source: "local",
    fileCount: relFiles.length,
    findings,
  };
}

async function fetchWithTimeout(
  url: string,
  fetchImpl: typeof fetch,
  init: RequestInit = {},
  timeoutMs = DEFAULT_FETCH_TIMEOUT_MS,
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetchImpl(url, { ...init, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function fetchTextIfOk(
  url: string,
  fetchImpl: typeof fetch,
  timeoutMs: number,
): Promise<string | undefined> {
  try {
    const res = await fetchWithTimeout(url, fetchImpl, {}, timeoutMs);
    if (!res.ok) return undefined;
    const text = await res.text();
    return text.length <= MAX_AUDIT_TEXT_BYTES ? text : undefined;
  } catch {
    return undefined;
  }
}

export async function auditHuggingFaceModel(
  modelRef: string,
  opts: AuditOptions & { backend?: BackendKind } = {},
): Promise<ModelAuditReport> {
  const backend = opts.backend ?? "omlx";
  const fetchImpl = opts.fetchImpl ?? fetch;
  const timeoutMs = opts.timeoutMs ?? DEFAULT_FETCH_TIMEOUT_MS;
  const parsed = parseHfModelRef(modelRef);
  const repo = validateHfRepoName(parsed.repo);
  const pinnedRev = getPinnedHfRevision(repo);
  const rawRev = opts.revision ?? parsed.revision ?? pinnedRev;
  const expectedRevision = rawRev ? validateRevisionArg(rawRev) : undefined;

  const metaUrl = expectedRevision
    ? `https://huggingface.co/api/models/${repo}/revision/${encodeURIComponent(expectedRevision)}?blobs=true`
    : `https://huggingface.co/api/models/${repo}?blobs=true`;

  const metaRes = await fetchWithTimeout(metaUrl, fetchImpl, {}, timeoutMs);
  if (!metaRes.ok) {
    return {
      ok: false,
      target: modelRef,
      backend,
      source: "huggingface",
      pinnedRevision: pinnedRev,
      fileCount: 0,
      findings: [
        {
          severity: "FAIL",
          check: "HF manifest",
          detail: `Failed to fetch ${repo} metadata (HTTP ${metaRes.status})`,
        },
      ],
    };
  }

  const data = (await metaRes.json()) as {
    sha?: string;
    siblings?: Array<{ rfilename?: string; securityFileStatus?: { status?: string } }>;
  };
  const files: HfSiblingInfo[] = (data.siblings ?? [])
    .filter((s): s is { rfilename: string; securityFileStatus?: { status?: string } } => typeof s.rfilename === "string")
    .map((s) => ({
      rfilename: s.rfilename,
      securityStatus: s.securityFileStatus?.status,
    }));
  const fileSet = new Set(files.map((f) => f.rfilename));
  const rawBaseRev = expectedRevision ?? data.sha ?? "main";
  const rawPrefix = `https://huggingface.co/${repo}/raw/${encodeURIComponent(rawBaseRev)}`;

  let configAutoMap: Record<string, unknown> | undefined;
  let tokenizerAutoMap: Record<string, unknown> | undefined;
  let chatTemplate: string | undefined;

  if (fileSet.has("config.json")) {
    const raw = await fetchTextIfOk(`${rawPrefix}/config.json`, fetchImpl, timeoutMs);
    if (raw) {
      try {
        const parsedCfg = JSON.parse(raw) as { auto_map?: Record<string, unknown> };
        if (parsedCfg.auto_map && typeof parsedCfg.auto_map === "object") {
          configAutoMap = parsedCfg.auto_map;
        }
      } catch {
        // Ignore malformed config.json here.
      }
    }
  }

  if (fileSet.has("tokenizer_config.json")) {
    const raw = await fetchTextIfOk(`${rawPrefix}/tokenizer_config.json`, fetchImpl, timeoutMs);
    if (raw) {
      try {
        const parsedTok = JSON.parse(raw) as { auto_map?: Record<string, unknown> };
        if (parsedTok.auto_map && typeof parsedTok.auto_map === "object") {
          tokenizerAutoMap = parsedTok.auto_map;
        }
      } catch {
        // Ignore malformed tokenizer_config.json here.
      }
    }
  }

  for (const tplPath of ["chat_template.jinja", "tokenizer-compat/chat_template.jinja"]) {
    if (fileSet.has(tplPath)) {
      chatTemplate = await fetchTextIfOk(`${rawPrefix}/${tplPath}`, fetchImpl, timeoutMs);
      if (chatTemplate !== undefined) break;
    }
  }

  const pyFileContents: Record<string, string> = {};
  if (backend !== "llama") {
    for (const f of files) {
      if (!f.rfilename.toLowerCase().endsWith(".py")) continue;
      const encodedPath = f.rfilename.split("/").map(encodeURIComponent).join("/");
      const content = await fetchTextIfOk(`${rawPrefix}/${encodedPath}`, fetchImpl, timeoutMs);
      if (content !== undefined) {
        pyFileContents[f.rfilename] = content;
      }
    }
  }

  return auditHfManifest({
    modelRef,
    repo,
    quant: parsed.quant,
    backend,
    sha: data.sha,
    expectedRevision,
    files,
    configAutoMap,
    tokenizerAutoMap,
    chatTemplate,
    pyFileContents,
    allowModelCode: opts.allowModelCode,
  });
}

export async function auditOllamaModel(
  modelTag: string,
  opts: AuditOptions = {},
): Promise<ModelAuditReport> {
  const fetchImpl = opts.fetchImpl ?? fetch;
  const timeoutMs = opts.timeoutMs ?? DEFAULT_FETCH_TIMEOUT_MS;
  const trimmed = modelTag.trim();
  const [rawName = "", rawTag] = trimmed.split(":");
  const tag = rawTag?.trim() || "latest";
  const hasNamespace = rawName.includes("/");
  const manifestPath = hasNamespace
    ? `${rawName.split("/").map(encodeURIComponent).join("/")}/manifests/${encodeURIComponent(tag)}`
    : `library/${encodeURIComponent(rawName)}/manifests/${encodeURIComponent(tag)}`;

  const res = await fetchWithTimeout(
    `https://registry.ollama.ai/v2/${manifestPath}`,
    fetchImpl,
    { headers: { Accept: "application/vnd.docker.distribution.manifest.v2+json" } },
    timeoutMs,
  );
  if (!res.ok) {
    return {
      ok: false,
      target: modelTag,
      backend: "ollama",
      source: "ollama",
      fileCount: 0,
      findings: [
        {
          severity: "FAIL",
          check: "Ollama manifest",
          detail: `Failed to fetch Ollama manifest for "${modelTag}" (HTTP ${res.status})`,
        },
      ],
    };
  }

  const data = (await res.json()) as {
    schemaVersion?: number;
    config?: { digest?: string };
    layers?: OllamaManifestLayer[];
  };

  return auditOllamaManifest({
    modelTag: `${rawName}:${tag}`,
    backend: "ollama",
    schemaVersion: data.schemaVersion,
    configDigest: data.config?.digest,
    layers: data.layers ?? [],
    communityNamespace: hasNamespace,
  });
}

export async function auditLmStudioModel(
  modelId: string,
  opts: AuditOptions = {},
): Promise<ModelAuditReport> {
  const mappedRepo = LMSTUDIO_HF_MAP[modelId.trim().toLowerCase()];
  if (mappedRepo) {
    const hfReport = await auditHuggingFaceModel(mappedRepo, {
      ...opts,
      backend: "lmstudio",
    });
    return {
      ...hfReport,
      target: modelId,
      source: "lmstudio",
      findings: [
        ...hfReport.findings,
        {
          severity: "WARN",
          check: "Runtime",
          detail: "LM Studio (lms) is a closed-source runtime; verify catalog source matches upstream repo.",
        },
      ],
    };
  }

  if (modelId.includes("/")) {
    try {
      const hfReport = await auditHuggingFaceModel(modelId, {
        ...opts,
        backend: "lmstudio",
      });
      if (hfReport.fileCount > 0) {
        return {
          ...hfReport,
          source: "lmstudio",
          findings: [
            ...hfReport.findings,
            {
              severity: "WARN",
              check: "Runtime",
              detail: "LM Studio (lms) is a closed-source runtime.",
            },
          ],
        };
      }
    } catch {
      // Fall through to catalog warning.
    }
  }

  return {
    ok: true,
    target: modelId,
    backend: "lmstudio",
    source: "lmstudio",
    fileCount: 0,
    findings: [
      {
        severity: "WARN",
        check: "Catalog",
        detail: `LM Studio catalog ID "${modelId}" could not be mapped to a Hugging Face repo for automated auditing.`,
      },
    ],
  };
}

export async function auditModelForBackend(
  backend: BackendKind,
  modelRef: string,
  opts: AuditOptions = {},
): Promise<ModelAuditReport> {
  if (fs.existsSync(modelRef)) {
    return auditLocalModelDir(modelRef, {
      backend,
      allowModelCode: opts.allowModelCode,
    });
  }

  switch (backend) {
    case "omlx":
    case "llama":
      return await auditHuggingFaceModel(modelRef, { ...opts, backend });
    case "ollama":
      return await auditOllamaModel(modelRef, opts);
    case "lmstudio":
      return await auditLmStudioModel(modelRef, opts);
  }
}

function severityBadge(severity: AuditFinding["severity"]): string {
  if (severity === "OK") return ansi.green("OK");
  if (severity === "WARN") return ansi.yellow("WARN");
  return ansi.red("FAIL");
}

export interface ResolveAuditTargetsOptions {
  backend: BackendKind;
  profile: HardwareProfile;
  configuredModel: string;
  explicitModel?: string;
  backendOverridden?: boolean;
  profileOverridden?: boolean;
  noSplash?: boolean;
  noDraft?: boolean;
}

export function resolveAuditTargets(opts: ResolveAuditTargetsOptions): string[] {
  if (opts.explicitModel) {
    return [opts.explicitModel];
  }

  if (opts.backend === "omlx") {
    const useSplash = !opts.noSplash && !opts.noDraft && Boolean(opts.profile.omlxDraftModel);
    if (opts.noSplash || opts.noDraft) {
      return [opts.profile.omlxMtpModel];
    }
    if (opts.backendOverridden || opts.profileOverridden) {
      return useSplash
        ? [opts.profile.omlxModel, opts.profile.omlxDraftModel]
        : [opts.profile.omlxMtpModel];
    }
    return useSplash && opts.configuredModel === opts.profile.omlxModel
      ? [opts.configuredModel, opts.profile.omlxDraftModel]
      : [opts.configuredModel];
  }

  if (opts.backendOverridden || opts.profileOverridden) {
    return [defaultModelForBackend(opts.backend, opts.profile.id)];
  }
  return [opts.configuredModel];
}

export function formatModelAuditReport(report: ModelAuditReport): string {
  const verdict = report.ok ? ansi.green("PASS") : ansi.red("FAIL");
  const header = `${ansi.bold("Model audit:")} ${verdict}  ${ansi.cyan(sanitizeTerminalText(report.target))} (${report.source}, ${report.fileCount} file(s)${report.revision ? `, rev ${sanitizeTerminalText(report.revision.slice(0, 12))}` : ""})`;
  const table = renderTable(
    ["Check", "Status", "Detail"],
    report.findings.map((f) => [
      sanitizeTerminalText(f.check),
      severityBadge(f.severity),
      sanitizeTerminalText(f.detail),
    ]),
  );
  return `${header}\n${table}\n`;
}
