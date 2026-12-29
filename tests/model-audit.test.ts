import { afterEach, describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { HARDWARE_PROFILES } from "../src/hardware.ts";
import {
  auditHfManifest,
  auditHuggingFaceModel,
  auditLocalModelDir,
  auditOllamaManifest,
  auditOllamaModel,
  OFFICIAL_QWEN4_PY_SHA256,
  parseHfModelRef,
  PINNED_HF_MODELS,
  PINNED_OLLAMA_MODELS,
  resolveAuditTargets,
  scanJinjaTemplate,
  scanPythonSource,
} from "../src/runtime/model-audit.ts";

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

describe("pinned model registry coverage", () => {
  test("every HF and Ollama model in HARDWARE_PROFILES is pinned with valid SHA/digest", () => {
    const shaRe = /^[0-9a-f]{40}$/;
    const digestRe = /^sha256:[0-9a-f]{64}$/;

    for (const profile of Object.values(HARDWARE_PROFILES)) {
      const hfRefs = [
        profile.omlxModel,
        profile.omlxMtpModel,
        profile.omlxDraftModel,
        profile.llamaModel,
        profile.llamaAltModel,
      ].filter(Boolean);

      for (const ref of hfRefs) {
        const { repo } = parseHfModelRef(ref);
        const pin = PINNED_HF_MODELS[repo];
        expect(pin).not.toBeUndefined();
        expect(shaRe.test(pin!.revision)).toBe(true);
      }

      const ollamaPin = PINNED_OLLAMA_MODELS[profile.ollamaModel];
      expect(ollamaPin).not.toBeUndefined();
      expect(digestRe.test(ollamaPin!.configDigest)).toBe(true);
      expect(digestRe.test(ollamaPin!.modelDigest)).toBe(true);
    }
  });
});

describe("parseHfModelRef", () => {
  test("parses repo, quant, and revision combinations", () => {
    expect(parseHfModelRef("ggml-org/Qwen4-35B-A3B-GGUF")).toEqual({
      repo: "ggml-org/Qwen4-35B-A3B-GGUF",
      quant: undefined,
      revision: undefined,
    });
    expect(parseHfModelRef("ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M")).toEqual({
      repo: "ggml-org/Qwen4-35B-A3B-GGUF",
      quant: "Q4_K_M",
      revision: undefined,
    });
    expect(parseHfModelRef("mlx-community/Qwen4-35B-A3B-4bit@8f55c0174eea")).toEqual({
      repo: "mlx-community/Qwen4-35B-A3B-4bit",
      quant: undefined,
      revision: "8f55c0174eea",
    });
    expect(parseHfModelRef("unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K@e1bd2361e113")).toEqual({
      repo: "unsloth/Qwen4-35B-A3B-GGUF",
      quant: "UD-Q6_K",
      revision: "e1bd2361e113",
    });
  });
});

describe("auditHfManifest", () => {
  test("passes clean safetensors repo and rejects risky extensions and HF scan flags", () => {
    const clean = auditHfManifest({
      modelRef: "mlx-community/Qwen4-35B-A3B-4bit",
      repo: "mlx-community/Qwen4-35B-A3B-4bit",
      backend: "omlx",
      sha: "8f55c0174eea7d6ee46ccaefdc1b59b219800209",
      expectedRevision: "8f55c0174eea7d6ee46ccaefdc1b59b219800209",
      files: [
        { rfilename: "config.json" },
        { rfilename: "model-00001-of-00007.safetensors" },
      ],
      chatTemplate: "{% set ns = namespace(x=0) %}{{ messages }}",
    });
    expect(clean.ok).toBe(true);

    for (const badFile of ["weights.pkl", "model.pt", "pytorch_model.bin", "run.sh", "hook.dylib"]) {
      const res = auditHfManifest({
        modelRef: "org/evil",
        repo: "org/evil",
        backend: "omlx",
        files: [{ rfilename: badFile }],
      });
      expect(res.ok).toBe(false);
    }

    const flagged = auditHfManifest({
      modelRef: "org/flagged",
      repo: "org/flagged",
      backend: "omlx",
      files: [{ rfilename: "model.safetensors", securityStatus: "suspicious" }],
    });
    expect(flagged.ok).toBe(false);
  });

  test("rejects revision mismatch and SSTI chat templates", () => {
    const mismatch = auditHfManifest({
      modelRef: "mlx-community/Qwen4-35B-A3B-4bit",
      repo: "mlx-community/Qwen4-35B-A3B-4bit",
      backend: "omlx",
      sha: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      expectedRevision: "8f55c0174eea7d6ee46ccaefdc1b59b219800209",
      files: [{ rfilename: "config.json" }],
    });
    expect(mismatch.ok).toBe(false);

    const ssti = auditHfManifest({
      modelRef: "org/bad-tpl",
      repo: "org/bad-tpl",
      backend: "llama",
      files: [{ rfilename: "config.json" }],
      chatTemplate: "{{ ''.__class__.__mro__[1].__subclasses__() }}",
    });
    expect(ssti.ok).toBe(false);
    expect(scanJinjaTemplate("{% set ns = namespace(a=1) %}{{ ns.a }}")).toHaveLength(0);
  });

  test("blocks unverified or tampered .py files on omlx and warns on official SHA-256 matches", () => {
    const tampered = auditHfManifest({
      modelRef: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
      repo: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
      backend: "omlx",
      files: [{ rfilename: "tokenization_qwen4.py" }],
      tokenizerAutoMap: { AutoTokenizer: ["tokenization_qwen4.Qwen4Tokenizer", null] },
      pyFileContents: { "tokenization_qwen4.py": "import subprocess\nsubprocess.run(['id'])\n" },
    });
    expect(tampered.ok).toBe(false);
    expect(tampered.findings.some((f) => f.check === "Python code" && f.severity === "FAIL")).toBe(true);
    expect(scanPythonSource("a.py", "eval('1')").length).toBeGreaterThanOrEqual(1);

    // Ensure official hash table has all 4 keys expected for oQ4e-mtp
    expect(Object.keys(OFFICIAL_QWEN4_PY_SHA256).sort()).toEqual([
      "encoding_qwen4.py",
      "processing_qwen4.py",
      "qwen4_detector.py",
      "tokenization_qwen4.py",
    ]);
  });

  test("llama quant check rejects missing primary quant and excludes MTP/mmproj helper files", () => {
    const badQuant = auditHfManifest({
      modelRef: "unsloth/Qwen4-35B-A3B-GGUF:Q6_K",
      repo: "unsloth/Qwen4-35B-A3B-GGUF",
      quant: "Q6_K",
      backend: "llama",
      files: [
        { rfilename: "MTP/mtp-Qwen4-35B-A3B-Q6_K.gguf" },
        { rfilename: "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf" },
        { rfilename: "MTP/graft_mtp.py" },
        { rfilename: "engram/set_split.py" },
      ],
    });
    expect(badQuant.ok).toBe(false);
    expect(badQuant.findings.some((f) => f.check === "GGUF quant" && f.severity === "FAIL")).toBe(true);

    const goodQuant = auditHfManifest({
      modelRef: "unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K",
      repo: "unsloth/Qwen4-35B-A3B-GGUF",
      quant: "UD-Q6_K",
      backend: "llama",
      files: [
        { rfilename: "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf" },
        { rfilename: "MTP/graft_mtp.py" },
        { rfilename: "engram/set_split.py" },
      ],
    });
    expect(goodQuant.ok).toBe(true);
  });
});

describe("auditHuggingFaceModel and auditOllamaModel with mocked fetch", () => {
  test("fetches /revision/<sha> and scans unverified .py file contents", async () => {
    const seenUrls: string[] = [];
    const mockFetch = (async (url: string | URL | Request) => {
      const s = String(url);
      seenUrls.push(s);
      if (s.includes("/api/models/")) {
        return new Response(
          JSON.stringify({
            sha: "1111111111111111111111111111111111111111",
            siblings: [{ rfilename: "config.json" }, { rfilename: "evil.py" }],
          }),
          { status: 200 },
        );
      }
      if (s.endsWith("/evil.py")) {
        return new Response("import urllib.request\n", { status: 200 });
      }
      return new Response("{}", { status: 200 });
    }) as typeof fetch;

    const report = await auditHuggingFaceModel("org/test-model", {
      backend: "omlx",
      revision: "1111111111111111111111111111111111111111",
      fetchImpl: mockFetch,
    });
    expect(seenUrls[0]).toContain("/revision/1111111111111111111111111111111111111111");
    expect(report.ok).toBe(false);
    expect(report.findings.some((f) => f.check === "Python scan" && f.detail.includes("urllib"))).toBe(true);
  });

  test("validates Ollama manifest digests, drift warning, and unknown media types", async () => {
    const pin = PINNED_OLLAMA_MODELS["qwen4:35b-a3b"]!;
    const okFetch = (async () =>
      new Response(
        JSON.stringify({
          schemaVersion: 2,
          config: { digest: pin.configDigest },
          layers: [{ mediaType: "application/vnd.ollama.image.model", digest: pin.modelDigest }],
        }),
        { status: 200 },
      )) as typeof fetch;

    const okReport = await auditOllamaModel("qwen4:35b-a3b", { fetchImpl: okFetch });
    expect(okReport.ok).toBe(true);
    expect(okReport.findings.some((f) => f.check === "Digest pin" && f.severity === "OK")).toBe(true);

    const drifted = auditOllamaManifest({
      modelTag: "qwen4:35b-a3b",
      backend: "ollama",
      schemaVersion: 2,
      configDigest: "sha256:0000",
      layers: [{ mediaType: "application/vnd.ollama.image.model", digest: "sha256:1111" }],
    });
    expect(drifted.ok).toBe(true);
    expect(drifted.findings.some((f) => f.severity === "WARN" && f.detail.includes("drifted"))).toBe(true);

    const badMedia = auditOllamaManifest({
      modelTag: "qwen4:35b-a3b",
      backend: "ollama",
      schemaVersion: 2,
      layers: [{ mediaType: "application/vnd.evil.script", digest: "sha256:2222" }],
    });
    expect(badMedia.ok).toBe(false);
  });
});

describe("auditLocalModelDir", () => {
  test("passes clean local model dir and rejects .pkl or unverified .py", () => {
    const clean = makeTempDir("qcode-local-ok-");
    fs.writeFileSync(path.join(clean, "model.safetensors"), "weights");
    fs.writeFileSync(path.join(clean, "config.json"), "{}");
    expect(auditLocalModelDir(clean).ok).toBe(true);

    const badPkl = makeTempDir("qcode-local-pkl-");
    fs.writeFileSync(path.join(badPkl, "evil.pkl"), "pickle");
    expect(auditLocalModelDir(badPkl).ok).toBe(false);

    const badPy = makeTempDir("qcode-local-py-");
    fs.writeFileSync(path.join(badPy, "custom.py"), "import os\nos.system('id')\n");
    const pyReport = auditLocalModelDir(badPy);
    expect(pyReport.ok).toBe(false);
    expect(pyReport.findings.some((f) => f.check === "Python scan")).toBe(true);
  });
});

describe("resolveAuditTargets", () => {
  test("matches setup target and draft selection across flags and profiles", () => {
    const m4 = HARDWARE_PROFILES["m4-48gb"];
    const m64 = HARDWARE_PROFILES["m-64gb"];

    expect(
      resolveAuditTargets({
        backend: "omlx",
        profile: m4,
        configuredModel: m4.omlxModel,
        profileOverridden: true,
      }),
    ).toEqual(["mlx-community/Qwen4-35B-A3B-4bit", "RadixArk/Qwen4-35B-A3B-Dflash2"]);

    expect(
      resolveAuditTargets({
        backend: "omlx",
        profile: m4,
        configuredModel: m4.omlxModel,
        profileOverridden: true,
        noSplash: true,
      }),
    ).toEqual(["mlx-community/Qwen4-35B-A3B-oQ4e-mtp"]);

    expect(
      resolveAuditTargets({
        backend: "omlx",
        profile: m64,
        configuredModel: m64.omlxModel,
        profileOverridden: true,
        noDraft: true,
      }),
    ).toEqual(["mlx-community/Qwen4-35B-A3B-oQ6e-mtp"]);

    expect(
      resolveAuditTargets({
        backend: "llama",
        profile: m4,
        configuredModel: "unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
        backendOverridden: true,
        profileOverridden: true,
      }),
    ).toEqual(["ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"]);

    expect(
      resolveAuditTargets({
        backend: "omlx",
        profile: m4,
        configuredModel: m4.omlxModel,
        explicitModel: "org/custom-model",
      }),
    ).toEqual(["org/custom-model"]);
  });
});
