import { assertLocalUrl, ensureLoopbackNoProxy, stripTrailingSlash } from "../config.ts";
import type {
  BackendKind,
  ChatMessage,
  QCodeConfig,
  ResolvedEffort,
  SamplingParams,
  ToolCall,
  ToolSchema,
  TurnMetrics,
} from "../types.ts";
import { getSamplingParams } from "./effort.ts";
import {
  extractUsageMetrics,
  extractXmlToolCalls,
  parseSseStream,
  StreamingThinkSplitter,
  ToolCallAccumulator,
} from "./parser.ts";

export interface StreamCallbacks {
  onThinking?: (text: string) => void;
  onContent?: (text: string) => void;
}

export interface ChatRequest {
  model?: string;
  messages: ChatMessage[];
  tools?: ToolSchema[];
  effort: ResolvedEffort;
  effortReason: string;
  maxTokens?: number;
  antiLoop?: boolean;
  samplingOverride?: Partial<SamplingParams>;
}

export interface ChatResponse {
  message: ChatMessage;
  toolCalls: ToolCall[];
  thinking: string;
  content: string;
  finishReason: string;
  metrics: TurnMetrics;
}

const OPTIONAL_FIELDS = [
  "stream_options",
  "top_k",
  "min_p",
  "presence_penalty",
  "chat_template_kwargs",
  "reasoning_effort",
] as const;

type OptionalField = (typeof OPTIONAL_FIELDS)[number];

export class LocalLlmClient {
  private readonly backend: BackendKind;
  private readonly baseUrl: string;
  private readonly apiKey: string;
  private readonly defaultModel: string;
  private readonly defaultMaxTokens: number;
  private readonly allowRemote: boolean;
  private readonly defaultAntiLoop: boolean;
  private readonly xmlToolCalls: boolean;
  private readonly unsupportedFields = new Set<OptionalField>();

  constructor(config: QCodeConfig) {
    this.backend = config.backend;
    this.baseUrl = stripTrailingSlash(config.baseUrl);
    this.apiKey = config.apiKey;
    this.defaultModel = config.model;
    this.defaultMaxTokens = config.maxOutputTokens;
    this.allowRemote = config.allowRemote;
    this.defaultAntiLoop = config.antiLoop;
    this.xmlToolCalls = config.xmlToolCalls;
    assertLocalUrl(this.baseUrl, this.allowRemote);
    if (!this.allowRemote) {
      ensureLoopbackNoProxy(process.env);
    }
  }

  private headers(): Record<string, string> {
    const h: Record<string, string> = { "Content-Type": "application/json" };
    if (this.apiKey) h.Authorization = `Bearer ${this.apiKey}`;
    return h;
  }

  private endpoint(pathname: string): string {
    const url = `${this.baseUrl}${pathname}`;
    assertLocalUrl(url, this.allowRemote);
    return url;
  }

  async listModels(timeoutMs = 4000): Promise<string[]> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const redirectMode: RequestRedirect = this.allowRemote ? "follow" : "error";
      const res = await fetch(this.endpoint("/v1/models"), {
        headers: this.headers(),
        redirect: redirectMode,
        signal: controller.signal,
      });
      if (res.ok) {
        const data = (await res.json()) as { data?: Array<{ id?: string }> };
        const ids = (data.data ?? [])
          .map((m) => m.id)
          .filter((id): id is string => typeof id === "string" && id.length > 0);
        if (ids.length > 0 || this.backend !== "ollama") return ids;
      }
      if (this.backend === "ollama") {
        const tagsRes = await fetch(this.endpoint("/api/tags"), {
          redirect: redirectMode,
          signal: controller.signal,
        });
        if (tagsRes.ok) {
          const data = (await tagsRes.json()) as { models?: Array<{ name?: string }> };
          return (data.models ?? [])
            .map((m) => m.name)
            .filter((n): n is string => typeof n === "string" && n.length > 0);
        }
      }
      return [];
    } finally {
      clearTimeout(timer);
    }
  }

  async healthCheck(timeoutMs = 3000): Promise<{
    ok: boolean;
    latencyMs: number;
    models: string[];
    error?: string;
  }> {
    const start = performance.now();
    try {
      const models = await this.listModels(timeoutMs);
      return {
        ok: true,
        latencyMs: Math.round(performance.now() - start),
        models,
      };
    } catch (err) {
      return {
        ok: false,
        latencyMs: Math.round(performance.now() - start),
        models: [],
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }

  private buildPayload(req: ChatRequest): Record<string, unknown> {
    const sampling: SamplingParams = {
      ...getSamplingParams(req.effort, { antiLoop: req.antiLoop ?? this.defaultAntiLoop }),
      ...req.samplingOverride,
    };

    const body: Record<string, unknown> = {
      model: req.model ?? this.defaultModel,
      messages: req.messages,
      stream: true,
      max_tokens: req.maxTokens ?? this.defaultMaxTokens,
      temperature: sampling.temperature,
      top_p: sampling.top_p,
    };

    if (req.tools && req.tools.length > 0) {
      body.tools = req.tools;
      body.tool_choice = "auto";
    }

    if (!this.unsupportedFields.has("stream_options")) {
      body.stream_options = { include_usage: true };
    }
    if (!this.unsupportedFields.has("top_k")) {
      body.top_k = sampling.top_k;
    }
    if (!this.unsupportedFields.has("min_p")) {
      body.min_p = sampling.min_p;
    }
    if (!this.unsupportedFields.has("presence_penalty")) {
      body.presence_penalty = sampling.presence_penalty;
    }

    if (req.effort === "off") {
      if (!this.unsupportedFields.has("reasoning_effort")) {
        body.reasoning_effort = "none";
      }
      if (
        (this.backend === "llama" || this.backend === "omlx") &&
        !this.unsupportedFields.has("chat_template_kwargs")
      ) {
        body.chat_template_kwargs = { enable_thinking: false };
      }
    } else {
      if (!this.unsupportedFields.has("reasoning_effort")) {
        body.reasoning_effort = req.effort;
      }
      if (this.backend === "llama" && !this.unsupportedFields.has("chat_template_kwargs")) {
        body.chat_template_kwargs = {
          reasoning_effort: req.effort,
          enable_thinking: true,
        };
      }
    }

    return body;
  }

  private detectRejectedFields(errorText: string): OptionalField[] {
    const lower = errorText.toLowerCase();
    const matched: OptionalField[] = [];
    for (const field of OPTIONAL_FIELDS) {
      if (lower.includes(field) || lower.includes(field.replace(/_/g, " "))) {
        matched.push(field);
      }
    }
    return matched;
  }

  async streamChat(
    req: ChatRequest,
    callbacks: StreamCallbacks = {},
    signal?: AbortSignal,
  ): Promise<ChatResponse> {
    const startedAt = performance.now();
    const url = this.endpoint("/v1/chat/completions");

    const redirectMode: RequestRedirect = this.allowRemote ? "follow" : "error";
    let payload = this.buildPayload(req);
    let res = await fetch(url, {
      method: "POST",
      headers: this.headers(),
      body: JSON.stringify(payload),
      redirect: redirectMode,
      signal,
    });

    if (res.status === 400) {
      const errText = await res.text();
      const rejected = this.detectRejectedFields(errText);
      const presentOptional = OPTIONAL_FIELDS.filter((f) => f in payload);

      if (rejected.length > 0) {
        for (const f of rejected) this.unsupportedFields.add(f);
        payload = this.buildPayload(req);
        res = await fetch(url, {
          method: "POST",
          headers: this.headers(),
          body: JSON.stringify(payload),
          redirect: redirectMode,
          signal,
        });
      } else if (presentOptional.length > 0) {
        const strippedPayload: Record<string, unknown> = { ...payload };
        for (const f of presentOptional) delete strippedPayload[f];
        const retryRes = await fetch(url, {
          method: "POST",
          headers: this.headers(),
          body: JSON.stringify(strippedPayload),
          redirect: redirectMode,
          signal,
        });
        if (retryRes.ok) {
          for (const f of presentOptional) this.unsupportedFields.add(f);
          res = retryRes;
        } else {
          const retryErr = await retryRes.text().catch(() => "");
          throw new Error(`Backend returned HTTP 400: ${errText || retryErr}`);
        }
      } else {
        throw new Error(`Backend returned HTTP 400: ${errText}`);
      }
    }

    if (!res.ok) {
      const errText = await res.text().catch(() => "");
      throw new Error(`Backend returned HTTP ${res.status}: ${errText || res.statusText}`);
    }

    if (!res.body) {
      throw new Error("Backend returned an empty response body.");
    }

    const splitter = new StreamingThinkSplitter();
    const toolAcc = new ToolCallAccumulator();
    let thinking = "";
    let content = "";
    let finishReason = "stop";
    let ttftMs: number | null = null;
    let promptTokens = 0;
    let cachedTokens = 0;
    let completionTokens = 0;
    let reportedTokPerSec = 0;

    const emitChunks = (chunks: ReturnType<StreamingThinkSplitter["pushContent"]>) => {
      for (const ch of chunks) {
        if (ttftMs === null) ttftMs = performance.now() - startedAt;
        if (ch.kind === "thinking") {
          thinking += ch.text;
          callbacks.onThinking?.(ch.text);
        } else {
          content += ch.text;
          callbacks.onContent?.(ch.text);
        }
      }
    };

    await parseSseStream(res.body, (data) => {
      if (data === "[DONE]") return;
      let parsed: Record<string, unknown>;
      try {
        parsed = JSON.parse(data) as Record<string, unknown>;
      } catch {
        return;
      }

      const metrics = extractUsageMetrics(parsed);
      if (metrics.promptTokens !== undefined) promptTokens = metrics.promptTokens;
      if (metrics.cachedTokens !== undefined) cachedTokens = metrics.cachedTokens;
      if (metrics.completionTokens !== undefined) completionTokens = metrics.completionTokens;
      if (metrics.tokensPerSec !== undefined) reportedTokPerSec = metrics.tokensPerSec;

      const choices = parsed.choices as Array<Record<string, unknown>> | undefined;
      const choice = choices?.[0];
      if (!choice) return;
      if (typeof choice.finish_reason === "string" && choice.finish_reason) {
        finishReason = choice.finish_reason;
      }

      const delta = choice.delta as Record<string, unknown> | undefined;
      if (!delta) return;

      const reasoningDelta =
        typeof delta.reasoning_content === "string"
          ? delta.reasoning_content
          : typeof delta.reasoning === "string"
            ? delta.reasoning
            : "";
      if (reasoningDelta) {
        emitChunks(splitter.pushReasoning(reasoningDelta));
      }

      if (typeof delta.content === "string" && delta.content) {
        emitChunks(splitter.pushContent(delta.content));
      }

      if (Array.isArray(delta.tool_calls)) {
        if (ttftMs === null) ttftMs = performance.now() - startedAt;
        toolAcc.push(delta.tool_calls as Array<Record<string, unknown>>);
      }
    });

    emitChunks(splitter.flush());

    let toolCalls = toolAcc.build();
    let finalContent = content;
    if (this.xmlToolCalls && toolCalls.length === 0 && finalContent.includes("<tool_call>")) {
      const xml = extractXmlToolCalls(finalContent);
      if (xml.calls.length > 0) {
        toolCalls = xml.calls;
        finalContent = xml.cleanedText;
      }
    }

    const totalMs = Math.max(1, performance.now() - startedAt);
    const resolvedTtft = ttftMs ?? totalMs;
    const decodeMs = Math.max(1, totalMs - resolvedTtft);
    const approxCompletion =
      completionTokens > 0
        ? completionTokens
        : Math.round((thinking.length + content.length + JSON.stringify(toolCalls).length) / 3.8);
    const tokensPerSec =
      reportedTokPerSec > 0
        ? reportedTokPerSec
        : approxCompletion > 0
          ? (approxCompletion / decodeMs) * 1000
          : 0;
    const cacheHitRate =
      promptTokens > 0 ? Math.min(1, Math.max(0, cachedTokens / promptTokens)) : 0;

    const message: ChatMessage = {
      role: "assistant",
      content: finalContent || (toolCalls.length > 0 ? null : ""),
      ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
      ...(thinking ? { reasoning_content: thinking } : {}),
    };

    return {
      message,
      toolCalls,
      thinking,
      content: finalContent,
      finishReason,
      metrics: {
        effort: req.effort,
        effortReason: req.effortReason,
        ttftMs: Math.round(resolvedTtft),
        totalMs: Math.round(totalMs),
        promptTokens,
        cachedTokens,
        completionTokens: approxCompletion,
        tokensPerSec: Math.round(tokensPerSec * 10) / 10,
        cacheHitRate,
      },
    };
  }
}
