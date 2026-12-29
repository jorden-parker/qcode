import type { LocalLlmClient } from "../llm/client.ts";
import type { ChatMessage, ToolSchema } from "../types.ts";

export function estimateMessagesTokens(
  messages: ChatMessage[],
  tools?: ToolSchema[],
): number {
  let chars = 0;
  for (const msg of messages) {
    chars += 16; // role / framing overhead
    if (typeof msg.content === "string") chars += msg.content.length;
    if (typeof msg.reasoning_content === "string") chars += Math.min(msg.reasoning_content.length, 400);
    if (msg.tool_calls) {
      chars += JSON.stringify(msg.tool_calls).length;
    }
  }
  if (tools && tools.length > 0) {
    chars += JSON.stringify(tools).length;
  }
  return Math.ceil(chars / 3.8);
}

export function shouldAutoCompact(promptTokens: number, contextWindow: number): boolean {
  if (contextWindow <= 0) return false;
  return promptTokens >= Math.floor(contextWindow * 0.75);
}

export interface CompactResult {
  messages: ChatMessage[];
  compacted: boolean;
  beforeTokens: number;
  afterTokens: number;
  summary: string;
}

function serializeHistoryForSummary(messages: ChatMessage[]): string {
  const parts: string[] = [];
  for (const msg of messages) {
    if (msg.role === "system") continue;
    if (msg.role === "tool") {
      const content = (msg.content ?? "").slice(0, 600);
      parts.push(`[tool:${msg.name ?? "tool"}] ${content}`);
      continue;
    }
    if (msg.role === "assistant" && msg.tool_calls && msg.tool_calls.length > 0) {
      const calls = msg.tool_calls.map((c) => `${c.function.name}(${c.function.arguments.slice(0, 180)})`).join(", ");
      const txt = msg.content ? `${msg.content.slice(0, 300)} | ` : "";
      parts.push(`[assistant] ${txt}called: ${calls}`);
      continue;
    }
    parts.push(`[${msg.role}] ${(msg.content ?? "").slice(0, 900)}`);
  }
  return parts.join("\n").slice(0, 24_000);
}

function findSafeTailStart(messages: ChatMessage[], targetKeep: number): number {
  const minStart = 1; // Preserve messages[0] (STATIC_SYSTEM_PROMPT)
  if (messages.length <= minStart + targetKeep) return messages.length;
  let start = messages.length - targetKeep;
  // Walk backward if start lands inside a tool result sequence so tool_call_id stays paired.
  while (start > minStart && messages[start]?.role === "tool") {
    start--;
  }
  if (start > minStart && messages[start]?.role === "assistant" && messages[start]?.tool_calls) {
    // Include the assistant tool_calls message safely (fine if preceded by summary user msg).
  }
  return start;
}

export async function compactConversation(
  client: LocalLlmClient,
  messages: ChatMessage[],
  opts: { keepRecent?: number; signal?: AbortSignal } = {},
): Promise<CompactResult> {
  const keepRecent = opts.keepRecent ?? 6;
  const beforeTokens = estimateMessagesTokens(messages);

  const systemMsg = messages[0];
  if (!systemMsg || messages.length <= keepRecent + 2) {
    return {
      messages,
      compacted: false,
      beforeTokens,
      afterTokens: beforeTokens,
      summary: "",
    };
  }

  const tailStart = findSafeTailStart(messages, keepRecent);
  if (tailStart <= 1) {
    return {
      messages,
      compacted: false,
      beforeTokens,
      afterTokens: beforeTokens,
      summary: "",
    };
  }

  const older = messages.slice(1, tailStart);
  const recent = messages.slice(tailStart);

  const transcript = serializeHistoryForSummary(older);
  const summaryPrompt: ChatMessage[] = [
    {
      role: "system",
      content:
        "Summarize the coding session so work can continue seamlessly. Use exactly these headings:\n## Goal\n## Files Modified\n## Key Findings\n## Checks/Tests\n## Next Steps\nBe terse and factual. Include exact file paths and line numbers when present.",
    },
    {
      role: "user",
      content: transcript,
    },
  ];

  const response = await client.streamChat(
    {
      messages: summaryPrompt,
      effort: "low",
      effortReason: "context compaction",
      maxTokens: 1024,
    },
    {},
    opts.signal,
  );

  const summaryText = response.content.trim() || "(earlier conversation compacted)";
  const compactedMessages: ChatMessage[] = [
    systemMsg,
    {
      role: "user",
      content: `<compacted_history>\n${summaryText}\n</compacted_history>`,
    },
    ...recent,
  ];

  const afterTokens = estimateMessagesTokens(compactedMessages);
  return {
    messages: compactedMessages,
    compacted: true,
    beforeTokens,
    afterTokens,
    summary: summaryText,
  };
}
