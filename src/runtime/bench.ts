import { LocalLlmClient } from "../llm/client.ts";
import { TOOL_SCHEMAS } from "../tools/registry.ts";
import type { QCodeConfig } from "../types.ts";
import { ansi, formatDuration, renderTable } from "../ui/ansi.ts";

const BENCH_SYSTEM_PREFIX = (() => {
  const base = `You are a senior systems engineer reviewing a TypeScript repository.
Always cite exact function names and line numbers. Be concise and direct.
Here is a reference module for cache-warming benchmarks:\n\n`;
  const block = Array.from({ length: 48 }, (_, i) =>
    `export function handler_${i}(input: { id: string; count: number; flag: boolean }): string {
  if (!input.id) throw new Error("missing id in handler_${i}");
  const scaled = input.flag ? input.count * 2 : input.count + ${i};
  return \`h${i}:\${input.id}=\${scaled}\`;
}\n`,
  ).join("\n");
  return base + block;
})();

export async function runBench(config: QCodeConfig): Promise<number> {
  const client = new LocalLlmClient(config);
  const health = await client.healthCheck(3000);
  if (!health.ok) {
    process.stderr.write(
      `${ansi.red(`Backend unreachable at ${config.baseUrl}: ${health.error ?? "offline"}`)}\n`,
    );
    return 1;
  }

  process.stdout.write(
    `${ansi.bold("qcode bench")}  ${config.backend} · ${ansi.cyan(config.model)}\n\n`,
  );

  // 1. Cold prefill + decode (low effort)
  process.stdout.write(`${ansi.dim("[1/4] Cold prefill...")}\n`);
  const cold = await client.streamChat({
    messages: [
      { role: "system", content: BENCH_SYSTEM_PREFIX },
      { role: "user", content: "In two bullet points, summarize what handler_0 and handler_47 return." },
    ],
    effort: "low",
    effortReason: "bench cold prefill",
    maxTokens: 1024,
  });

  // 2. Warm prefix cache (identical system prefix)
  process.stdout.write(`${ansi.dim("[2/4] Warm prefix cache...")}\n`);
  const warm = await client.streamChat({
    messages: [
      { role: "system", content: BENCH_SYSTEM_PREFIX },
      { role: "user", content: "In two bullet points, summarize what handler_10 and handler_11 return." },
    ],
    effort: "low",
    effortReason: "bench warm cache",
    maxTokens: 1024,
  });

  // 3. Deep reasoning (high effort)
  process.stdout.write(`${ansi.dim("[3/4] Deep reasoning...")}\n`);
  const deep = await client.streamChat({
    messages: [
      {
        role: "system",
        content: "You are a concise debugging expert. Find the root cause and fix.",
      },
      {
        role: "user",
        content:
          "Two async workers share `let cache = null; async function get(k) { if (!cache) cache = await load(k); return cache; }`. Explain the race condition and give the minimal fix in TypeScript.",
      },
    ],
    effort: "high",
    effortReason: "bench deep reasoning",
    maxTokens: 1536,
  });

  // 4. Structured tool-calling check
  process.stdout.write(`${ansi.dim("[4/4] Structured tool calling...")}\n`);
  const toolCheckTools = TOOL_SCHEMAS.filter(
    (t) => t.function.name === "read_file" || t.function.name === "edit_file",
  );
  const toolRes = await client.streamChat({
    messages: [
      { role: "system", content: "Use the provided tools directly without guessing file contents." },
      { role: "user", content: "Read lines 10 to 40 of src/config.ts using read_file." },
    ],
    tools: toolCheckTools,
    effort: "low",
    effortReason: "bench tool call",
    maxTokens: 1024,
  });

  const firstCall = toolRes.toolCalls[0];
  let toolPass = false;
  let toolNote = "no tool call returned";
  if (firstCall) {
    try {
      const parsed = JSON.parse(firstCall.function.arguments) as Record<string, unknown>;
      toolPass =
        firstCall.function.name === "read_file" &&
        typeof parsed.path === "string" &&
        parsed.path.includes("config.ts");
      toolNote = `${firstCall.function.name}(${firstCall.function.arguments.slice(0, 60)})`;
    } catch {
      toolNote = `invalid JSON: ${firstCall.function.arguments.slice(0, 60)}`;
    }
  }

  const speedup = warm.metrics.ttftMs > 0 ? (cold.metrics.ttftMs / warm.metrics.ttftMs).toFixed(1) : "n/a";
  const warmCachePct = `${Math.round(warm.metrics.cacheHitRate * 100)}%`;

  process.stdout.write(
    `${renderTable(
      ["Benchmark", "TTFT", "Total", "Decode", "Cache / Result"],
      [
        [
          "1. Cold prefill (low)",
          formatDuration(cold.metrics.ttftMs),
          formatDuration(cold.metrics.totalMs),
          `${cold.metrics.tokensPerSec} tok/s`,
          `${Math.round(cold.metrics.cacheHitRate * 100)}% cached`,
        ],
        [
          "2. Warm prefix (low)",
          formatDuration(warm.metrics.ttftMs),
          formatDuration(warm.metrics.totalMs),
          `${warm.metrics.tokensPerSec} tok/s`,
          `${warmCachePct} cached (${speedup}x TTFT)`,
        ],
        [
          "3. Deep reasoning (high)",
          formatDuration(deep.metrics.ttftMs),
          formatDuration(deep.metrics.totalMs),
          `${deep.metrics.tokensPerSec} tok/s`,
          `~${Math.round(deep.thinking.length / 3.8)} think tok`,
        ],
        [
          "4. Tool call (read_file)",
          formatDuration(toolRes.metrics.ttftMs),
          formatDuration(toolRes.metrics.totalMs),
          `${toolRes.metrics.tokensPerSec} tok/s`,
          toolPass ? ansi.green(`PASS ${toolNote}`) : ansi.red(`FAIL ${toolNote}`),
        ],
      ],
    )}\n`,
  );

  if (warm.metrics.cacheHitRate < 0.25 && warm.metrics.promptTokens > 200) {
    process.stdout.write(
      `\n${ansi.yellow("Tip:")} Warm prefix cache hit rate was low (${warmCachePct}). Verify prompt caching is enabled (--cache-ram 16384 --cache-reuse 256 on llama-server, or paged SSD cache on oMLX).\n`,
    );
  }

  return toolPass ? 0 : 1;
}
