import type { EffortContext, EffortMode, ResolvedEffort, SamplingParams } from "../types.ts";

const ACTION_VERBS_RE =
  /\b(edit|fix|bug|implement|add|create|write|refactor|debug|update|change|remove|delete|rename|migrate|build|test|optimize|rewrite|convert|patch)\b/i;

const QUICK_LOOKUP_RE =
  /^\s*(what|where|which|who|when|how\s+does|show|list|find|read|open|explain\s+briefly|check|status|diff|is\s+there|does\s+)/i;

export function chooseEffort(
  mode: EffortMode,
  state: EffortContext,
): { effort: ResolvedEffort; reason: string } {
  if (mode !== "auto") {
    return { effort: mode, reason: `pinned (${mode})` };
  }

  if (state.permissionMode === "plan") {
    return { effort: "high", reason: "plan mode" };
  }

  if (state.loopDetected) {
    return { effort: "high", reason: "loop recovery" };
  }

  if (state.consecutiveErrors >= 1 || state.lastToolFailed) {
    return { effort: "high", reason: "error recovery" };
  }

  if (state.turnIndexInTask === 0) {
    const trimmed = state.userPrompt.trim();
    const isShort = trimmed.length < 90;
    const isAction = ACTION_VERBS_RE.test(trimmed);
    const isLookup = QUICK_LOOKUP_RE.test(trimmed) || trimmed.endsWith("?");
    if (isShort && isLookup && !isAction) {
      return { effort: "low", reason: "quick lookup" };
    }
    return { effort: "high", reason: "task planning" };
  }

  if (state.readsSinceLastEdit >= 4 && state.editsMade === 0) {
    return { effort: "medium", reason: "synthesizing findings" };
  }

  return { effort: "low", reason: "routine tool step" };
}

export function getSamplingParams(
  effort: ResolvedEffort,
  opts: { antiLoop?: boolean } = {},
): SamplingParams {
  if (effort === "off") {
    return {
      temperature: 0.7,
      top_p: 0.8,
      top_k: 20,
      min_p: 0.0,
      presence_penalty: 1.5,
    };
  }

  return {
    temperature: 1.0,
    top_p: 0.95,
    top_k: 20,
    min_p: opts.antiLoop ? 0.01 : 0.0,
    presence_penalty: opts.antiLoop ? 1.5 : 0.0,
  };
}
