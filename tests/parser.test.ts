import { describe, expect, test } from "bun:test";
import {
  extractUsageMetrics,
  extractXmlToolCalls,
  parseSseStream,
  repairJsonArgs,
  StreamingThinkSplitter,
  ToolCallAccumulator,
} from "../src/llm/parser.ts";

describe("StreamingThinkSplitter", () => {
  test("splits inline <think> tags even across chunk boundaries", () => {
    const splitter = new StreamingThinkSplitter();
    const out = [
      ...splitter.pushContent("Hello <thi"),
      ...splitter.pushContent("nk>step 1\nstep 2</th"),
      ...splitter.pushContent("ink> Done!"),
      ...splitter.flush(),
    ];

    const thinking = out.filter((c) => c.kind === "thinking").map((c) => c.text).join("");
    const content = out.filter((c) => c.kind === "content").map((c) => c.text).join("");
    expect(thinking).toBe("step 1\nstep 2");
    expect(content).toBe("Hello  Done!");
  });

  test("passes explicit reasoning channel separately", () => {
    const splitter = new StreamingThinkSplitter();
    const out = [
      ...splitter.pushReasoning("plan carefully"),
      ...splitter.pushContent("Result"),
      ...splitter.flush(),
    ];
    expect(out).toEqual([
      { kind: "thinking", text: "plan carefully" },
      { kind: "content", text: "Result" },
    ]);
  });

  test("preserves partial '<' that is not a tag", () => {
    const splitter = new StreamingThinkSplitter();
    const out = [
      ...splitter.pushContent("if (a < b && c <t"),
      ...splitter.pushContent("rue) return;"),
      ...splitter.flush(),
    ];
    expect(out.map((c) => c.text).join("")).toBe("if (a < b && c <true) return;");
    expect(out.every((c) => c.kind === "content")).toBe(true);
  });
});

describe("ToolCallAccumulator", () => {
  test("accumulates streamed tool call deltas across indices", () => {
    const acc = new ToolCallAccumulator();
    acc.push([{ index: 0, id: "call_a", function: { name: "read_", arguments: '{"pa' } }]);
    acc.push([{ index: 1, id: "call_b", function: { name: "glob", arguments: '{"pattern":"*.ts"}' } }]);
    acc.push([{ index: 0, function: { name: "file", arguments: 'th":"a.ts"}' } }]);

    expect(acc.build()).toEqual([
      { id: "call_a", type: "function", function: { name: "read_file", arguments: '{"path":"a.ts"}' } },
      { id: "call_b", type: "function", function: { name: "glob", arguments: '{"pattern":"*.ts"}' } },
    ]);
  });
});

describe("extractXmlToolCalls", () => {
  test("parses Qwen XML <tool_call> blocks cleanly", () => {
    const text = 'Let me check.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "src/app.ts"}}\n</tool_call>';
    const res = extractXmlToolCalls(text);
    expect(res.calls).toHaveLength(1);
    expect(res.calls[0]?.function.name).toBe("read_file");
    expect(JSON.parse(res.calls[0]?.function.arguments ?? "{}")).toEqual({ path: "src/app.ts" });
    expect(res.cleanedText).toBe("Let me check.");
  });
});

describe("repairJsonArgs", () => {
  test("repairs fenced JSON, trailing commas, and unescaped newlines", () => {
    const raw = '```json\n{"path": "a.ts", "content": "line1\nline2",}\n```';
    expect(repairJsonArgs(raw)).toEqual({ path: "a.ts", content: "line1\nline2" });
  });

  test("returns diagnostic object on unrecoverable JSON", () => {
    const res = repairJsonArgs("{not valid");
    expect(typeof res.__parseError).toBe("string");
    expect(res.__raw).toBe("{not valid");
  });
});

describe("extractUsageMetrics", () => {
  test("reads OpenAI usage.prompt_tokens_details.cached_tokens", () => {
    const m = extractUsageMetrics({
      usage: {
        prompt_tokens: 1000,
        completion_tokens: 120,
        prompt_tokens_details: { cached_tokens: 850 },
      },
    });
    expect(m).toEqual({ promptTokens: 1000, completionTokens: 120, cachedTokens: 850 });
  });

  test("reads llama-server timings fields", () => {
    const m = extractUsageMetrics({
      timings: { cache_n: 900, prompt_n: 100, predicted_n: 64, predicted_per_second: 78.4 },
    });
    expect(m).toEqual({
      promptTokens: 1000,
      cachedTokens: 900,
      completionTokens: 64,
      tokensPerSec: 78.4,
    });
  });
});

describe("parseSseStream", () => {
  test("handles arbitrary chunk splits and multi-byte UTF-8", async () => {
    const payload = 'data: {"text":"café"}\n\ndata:{"text":"🚀"}\ndata: [DONE]\n';
    const bytes = new TextEncoder().encode(payload);
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        // Split right inside multi-byte characters and delimiters.
        for (let i = 0; i < bytes.length; i += 3) {
          controller.enqueue(bytes.slice(i, i + 3));
        }
        controller.close();
      },
    });

    const events: string[] = [];
    await parseSseStream(stream, (data) => events.push(data));
    expect(events).toEqual(['{"text":"café"}', '{"text":"🚀"}', "[DONE]"]);
  });
});
