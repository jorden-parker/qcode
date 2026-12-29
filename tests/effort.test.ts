import { describe, expect, test } from "bun:test";
import { chooseEffort, getSamplingParams } from "../src/llm/effort.ts";
import type { EffortContext } from "../src/types.ts";

const baseCtx: EffortContext = {
  permissionMode: "default",
  turnIndexInTask: 0,
  userPrompt: "Fix the race condition in auth middleware and add tests",
  consecutiveErrors: 0,
  lastToolFailed: false,
  loopDetected: false,
  readsSinceLastEdit: 0,
  editsMade: 0,
};

describe("chooseEffort", () => {
  test("respects explicit pinned effort modes", () => {
    expect(chooseEffort("off", baseCtx).effort).toBe("off");
    expect(chooseEffort("low", baseCtx).effort).toBe("low");
    expect(chooseEffort("medium", baseCtx).effort).toBe("medium");
    expect(chooseEffort("xhigh", baseCtx).effort).toBe("xhigh");
  });

  test("auto uses high in plan mode", () => {
    const res = chooseEffort("auto", { ...baseCtx, permissionMode: "plan", userPrompt: "where is main?" });
    expect(res.effort).toBe("high");
    expect(res.reason).toBe("plan mode");
  });

  test("auto uses high on error or loop recovery", () => {
    expect(chooseEffort("auto", { ...baseCtx, turnIndexInTask: 2, lastToolFailed: true }).effort).toBe("high");
    expect(chooseEffort("auto", { ...baseCtx, turnIndexInTask: 2, consecutiveErrors: 1 }).effort).toBe("high");
    expect(chooseEffort("auto", { ...baseCtx, turnIndexInTask: 2, loopDetected: true }).effort).toBe("high");
  });

  test("auto uses low for short quick lookup questions", () => {
    const res = chooseEffort("auto", { ...baseCtx, userPrompt: "Where is loadConfig defined?" });
    expect(res.effort).toBe("low");
    expect(res.reason).toBe("quick lookup");
  });

  test("auto uses high for complex initial tasks", () => {
    const res = chooseEffort("auto", baseCtx);
    expect(res.effort).toBe("high");
    expect(res.reason).toBe("task planning");
  });

  test("auto uses low for routine follow-up tool steps", () => {
    const res = chooseEffort("auto", { ...baseCtx, turnIndexInTask: 2, readsSinceLastEdit: 2 });
    expect(res.effort).toBe("low");
  });

  test("auto escalates to medium when synthesizing after 4+ reads with no edits", () => {
    const res = chooseEffort("auto", { ...baseCtx, turnIndexInTask: 5, readsSinceLastEdit: 4, editsMade: 0 });
    expect(res.effort).toBe("medium");
    expect(res.reason).toBe("synthesizing findings");
  });
});

describe("getSamplingParams", () => {
  test("matches Qwen4 official thinking defaults", () => {
    expect(getSamplingParams("high")).toEqual({
      temperature: 1.0,
      top_p: 0.95,
      top_k: 20,
      min_p: 0.0,
      presence_penalty: 0.0,
    });
  });

  test("enables anti-loop sampling for lower-bit quants", () => {
    expect(getSamplingParams("high", { antiLoop: true })).toEqual({
      temperature: 1.0,
      top_p: 0.95,
      top_k: 20,
      min_p: 0.01,
      presence_penalty: 1.5,
    });
  });

  test("matches Qwen4 official non-thinking defaults", () => {
    expect(getSamplingParams("off")).toEqual({
      temperature: 0.7,
      top_p: 0.8,
      top_k: 20,
      min_p: 0.0,
      presence_penalty: 1.5,
    });
  });
});
