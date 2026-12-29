export type BackendKind = "omlx" | "llama" | "lmstudio" | "ollama";

export type ProfileId = "m4-48gb" | "m-16gb" | "m-64gb";

export type PermissionMode = "default" | "accept-edits" | "plan" | "yolo";

export type EffortMode = "auto" | "off" | "low" | "medium" | "high" | "xhigh";

export type ResolvedEffort = "off" | "low" | "medium" | "high" | "xhigh";

export interface HardwareInfo {
  cpu: string;
  totalMemBytes: number;
  totalMemGb: number;
  wiredLimitMb: number;
  platform: NodeJS.Platform;
  arch: string;
}

export interface HardwareProfile {
  id: ProfileId;
  label: string;
  minMemGb: number;
  omlxModel: string;
  omlxMtpModel: string;
  omlxDraftModel: string;
  llamaModel: string;
  llamaAltModel: string;
  lmstudioModel: string;
  ollamaModel: string;
  contextWindow: number;
  maxOutputTokens: number;
  kvCacheType: string;
  kvCacheScheme: string;
  pleSsdOffload: boolean;
  cacheRamMb: number;
  notes: string;
}

export interface QCodeConfig {
  backend: BackendKind;
  baseUrl: string;
  apiKey: string;
  model: string;
  fastModel?: string;
  profile: ProfileId;
  profileOverride: ProfileId | "auto";
  contextWindow: number;
  maxOutputTokens: number;
  effort: EffortMode;
  mode: PermissionMode;
  antiLoop: boolean;
  allowRemote: boolean;
  allowSecrets: boolean;
  keepEnv: boolean;
  trustRepo: boolean;
  persistSession: boolean;
  xmlToolCalls: boolean;
  maxTurnsPerPrompt: number;
  showFullThinking: boolean;
}

export interface QCodePaths {
  configDir: string;
  configFile: string;
  dataDir: string;
  sessionsDir: string;
  logsDir: string;
  pidFile: string;
  historyFile: string;
  claudeProfileDir: string;
  llamaCacheDir: string;
}

export interface ToolCallFunction {
  name: string;
  arguments: string;
}

export interface ToolCall {
  id: string;
  type: "function";
  function: ToolCallFunction;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string | null;
  name?: string;
  tool_call_id?: string;
  tool_calls?: ToolCall[];
  reasoning_content?: string;
}

export interface ToolSchema {
  type: "function";
  function: {
    name: string;
    description: string;
    parameters: {
      type: "object";
      properties: Record<string, unknown>;
      required?: string[];
      additionalProperties?: boolean;
    };
  };
}

export interface ToolResult {
  ok: boolean;
  output: string;
  summary: string;
  diff?: string;
  mutated?: boolean;
}

export interface TodoItem {
  id: string;
  content: string;
  status: "pending" | "in_progress" | "completed";
}

export interface SamplingParams {
  temperature: number;
  top_p: number;
  top_k: number;
  min_p: number;
  presence_penalty: number;
}

export interface EffortContext {
  permissionMode: PermissionMode;
  turnIndexInTask: number;
  userPrompt: string;
  consecutiveErrors: number;
  lastToolFailed: boolean;
  loopDetected: boolean;
  readsSinceLastEdit: number;
  editsMade: number;
}

export interface TurnMetrics {
  effort: ResolvedEffort;
  effortReason: string;
  ttftMs: number;
  totalMs: number;
  promptTokens: number;
  cachedTokens: number;
  completionTokens: number;
  tokensPerSec: number;
  cacheHitRate: number;
}

export interface SessionStats {
  turns: number;
  promptTokens: number;
  cachedTokens: number;
  completionTokens: number;
  totalDurationMs: number;
  lastPromptTokens: number;
  decodeSamples: number[];
}

export interface SessionHeader {
  type: "header";
  id: string;
  workspace: string;
  model: string;
  backend: BackendKind;
  createdAt: string;
  updatedAt: string;
  title: string;
}

export interface SessionMessageEvent {
  type: "message";
  timestamp: string;
  message: ChatMessage;
}

export interface SessionMetricsEvent {
  type: "metrics";
  timestamp: string;
  metrics: TurnMetrics;
}

export interface SessionSummaryEvent {
  type: "summary";
  timestamp: string;
  title: string;
  compacted?: boolean;
}

export type SessionEvent =
  | SessionHeader
  | SessionMessageEvent
  | SessionMetricsEvent
  | SessionSummaryEvent;
