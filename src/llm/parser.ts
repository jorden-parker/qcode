import type { ToolCall } from "../types.ts";

export interface SplitChunk {
  kind: "thinking" | "content";
  text: string;
}

const OPEN_TAG = "<think>";
const CLOSE_TAG = "</think>";

function longestTagPrefixSuffix(text: string, tag: string): number {
  const maxLen = Math.min(text.length, tag.length - 1);
  for (let len = maxLen; len >= 1; len--) {
    if (text.endsWith(tag.slice(0, len))) {
      return len;
    }
  }
  return 0;
}

export class StreamingThinkSplitter {
  private inThink = false;
  private buffer = "";

  pushContent(chunk: string): SplitChunk[] {
    if (!chunk) return [];
    this.buffer += chunk;
    const out: SplitChunk[] = [];

    while (this.buffer.length > 0) {
      const targetTag = this.inThink ? CLOSE_TAG : OPEN_TAG;
      const idx = this.buffer.indexOf(targetTag);
      if (idx !== -1) {
        if (idx > 0) {
          out.push({
            kind: this.inThink ? "thinking" : "content",
            text: this.buffer.slice(0, idx),
          });
        }
        this.buffer = this.buffer.slice(idx + targetTag.length);
        this.inThink = !this.inThink;
        continue;
      }

      const partialLen = longestTagPrefixSuffix(this.buffer, targetTag);
      const emitEnd = this.buffer.length - partialLen;
      if (emitEnd > 0) {
        out.push({
          kind: this.inThink ? "thinking" : "content",
          text: this.buffer.slice(0, emitEnd),
        });
        this.buffer = this.buffer.slice(emitEnd);
      }
      break;
    }

    return out;
  }

  pushReasoning(chunk: string): SplitChunk[] {
    if (!chunk) return [];
    return [{ kind: "thinking", text: chunk }];
  }

  flush(): SplitChunk[] {
    if (!this.buffer) return [];
    const out: SplitChunk[] = [
      { kind: this.inThink ? "thinking" : "content", text: this.buffer },
    ];
    this.buffer = "";
    return out;
  }
}

interface RawToolCallDelta {
  index?: number;
  id?: string;
  type?: string;
  function?: {
    name?: string;
    arguments?: string;
  };
}

export class ToolCallAccumulator {
  private readonly calls = new Map<number, { id: string; name: string; arguments: string }>();

  push(deltas: RawToolCallDelta[]): void {
    for (const delta of deltas) {
      const index = typeof delta.index === "number" ? delta.index : 0;
      let existing = this.calls.get(index);
      if (!existing) {
        existing = {
          id: delta.id || `call_${index + 1}`,
          name: "",
          arguments: "",
        };
        this.calls.set(index, existing);
      }
      if (delta.id) existing.id = delta.id;
      if (delta.function?.name) existing.name += delta.function.name;
      if (delta.function?.arguments) existing.arguments += delta.function.arguments;
    }
  }

  build(): ToolCall[] {
    const entries = [...this.calls.entries()].sort((a, b) => a[0] - b[0]);
    return entries.map(([idx, entry]) => ({
      id: entry.id || `call_${idx + 1}`,
      type: "function" as const,
      function: {
        name: entry.name.trim(),
        arguments: entry.arguments || "{}",
      },
    }));
  }
}

function escapeControlCharsInStrings(jsonText: string): string {
  let out = "";
  let inString = false;
  let escaped = false;
  for (let i = 0; i < jsonText.length; i++) {
    const ch = jsonText[i]!;
    if (!inString) {
      out += ch;
      if (ch === '"') inString = true;
      continue;
    }
    if (escaped) {
      out += ch;
      escaped = false;
      continue;
    }
    if (ch === "\\") {
      out += ch;
      escaped = true;
      continue;
    }
    if (ch === '"') {
      out += ch;
      inString = false;
      continue;
    }
    if (ch === "\n") out += "\\n";
    else if (ch === "\r") out += "\\r";
    else if (ch === "\t") out += "\\t";
    else out += ch;
  }
  return out;
}

export function repairJsonArgs(raw: string): Record<string, unknown> {
  const trimmed = raw.trim();
  if (trimmed === "") return {};

  const tryParse = (candidate: string): Record<string, unknown> | null => {
    const parsed: unknown = JSON.parse(candidate);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
    return null;
  };

  try {
    const ok = tryParse(trimmed);
    if (ok) return ok;
  } catch {
    // Fall through to forgiving repairs.
  }

  let candidate = trimmed;
  // Strip wrapping markdown code fence if emitted.
  const fenceMatch = candidate.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i);
  if (fenceMatch?.[1]) {
    candidate = fenceMatch[1].trim();
  }

  // Escape literal newlines/tabs inside JSON strings.
  candidate = escapeControlCharsInStrings(candidate);
  // Remove trailing commas before closing brace/bracket.
  candidate = candidate.replace(/,\s*([}\]])/g, "$1");

  try {
    const ok = tryParse(candidate);
    if (ok) return ok;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return { __raw: raw, __parseError: msg };
  }

  return { __raw: raw, __parseError: "Expected a JSON object for tool arguments." };
}

export function extractXmlToolCalls(text: string): { calls: ToolCall[]; cleanedText: string } {
  const regex = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/gi;
  const calls: ToolCall[] = [];
  let idx = 0;

  const cleanedText = text.replace(regex, (fullMatch, body: string) => {
    const parsed = repairJsonArgs(body);
    if (typeof parsed.__parseError === "string") {
      return fullMatch;
    }
    const name = typeof parsed.name === "string" ? parsed.name.trim() : "";
    if (!name) return fullMatch;
    const argsVal = parsed.arguments ?? parsed.parameters ?? {};
    const serialized = typeof argsVal === "string" ? argsVal : JSON.stringify(argsVal);
    idx++;
    calls.push({
      id: `xml_call_${idx}`,
      type: "function",
      function: {
        name,
        arguments: serialized,
      },
    });
    return "";
  });

  return {
    calls,
    cleanedText: calls.length > 0 ? cleanedText.trim() : text,
  };
}

export interface SseUsageMetrics {
  promptTokens?: number;
  completionTokens?: number;
  cachedTokens?: number;
  tokensPerSec?: number;
}

export function extractUsageMetrics(payload: Record<string, unknown>): SseUsageMetrics {
  const out: SseUsageMetrics = {};
  const usage = payload.usage as Record<string, unknown> | undefined;
  const timings = payload.timings as Record<string, unknown> | undefined;

  if (usage && typeof usage === "object") {
    if (typeof usage.prompt_tokens === "number") out.promptTokens = usage.prompt_tokens;
    if (typeof usage.completion_tokens === "number") out.completionTokens = usage.completion_tokens;
    const details = usage.prompt_tokens_details as Record<string, unknown> | undefined;
    if (details && typeof details.cached_tokens === "number") {
      out.cachedTokens = details.cached_tokens;
    }
  }

  if (timings && typeof timings === "object") {
    const cacheN = typeof timings.cache_n === "number" ? timings.cache_n : undefined;
    const promptN = typeof timings.prompt_n === "number" ? timings.prompt_n : undefined;
    if (cacheN !== undefined && out.cachedTokens === undefined) {
      out.cachedTokens = cacheN;
    }
    if (cacheN !== undefined && promptN !== undefined && out.promptTokens === undefined) {
      out.promptTokens = cacheN + promptN;
    }
    if (typeof timings.predicted_n === "number" && out.completionTokens === undefined) {
      out.completionTokens = timings.predicted_n;
    }
    if (typeof timings.predicted_per_second === "number" && timings.predicted_per_second > 0) {
      out.tokensPerSec = timings.predicted_per_second;
    }
  }

  return out;
}

export async function parseSseStream(
  stream: ReadableStream<Uint8Array>,
  onData: (data: string) => void,
): Promise<void> {
  const reader = stream.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let newlineIdx = buffer.indexOf("\n");
      while (newlineIdx !== -1) {
        const line = buffer.slice(0, newlineIdx).replace(/\r$/, "");
        buffer = buffer.slice(newlineIdx + 1);
        if (line.startsWith("data:")) {
          const data = line.slice(5).trimStart();
          if (data) onData(data);
        }
        newlineIdx = buffer.indexOf("\n");
      }
    }

    buffer += decoder.decode();
    if (buffer.trim()) {
      for (const rawLine of buffer.split(/\r?\n/)) {
        if (rawLine.startsWith("data:")) {
          const data = rawLine.slice(5).trimStart();
          if (data) onData(data);
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}
