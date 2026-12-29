import { afterEach, describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  compactConversation,
  estimateMessagesTokens,
  shouldAutoCompact,
} from "../src/agent/compact.ts";
import { UndoManager } from "../src/agent/undo.ts";
import type { LocalLlmClient } from "../src/llm/client.ts";
import type { ChatMessage } from "../src/types.ts";

const tempDirs: string[] = [];

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "qcode-undo-"));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  for (const dir of tempDirs.splice(0)) {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe("UndoManager", () => {
  test("restores modified files and deletes newly created files per turn", () => {
    const dir = makeTempDir();
    const existing = path.join(dir, "a.ts");
    const created = path.join(dir, "b.ts");
    fs.writeFileSync(existing, "v1\n");

    const undo = new UndoManager();

    // Turn 1: modify a.ts twice (should restore v1, not intermediate v2)
    undo.beginTurn("turn 1");
    undo.recordBeforeWrite(existing);
    fs.writeFileSync(existing, "v2\n");
    undo.recordBeforeWrite(existing);
    fs.writeFileSync(existing, "v3\n");
    undo.commitTurn();

    // Turn 2: create b.ts and edit a.ts
    undo.beginTurn("turn 2");
    undo.recordBeforeWrite(created);
    fs.writeFileSync(created, "new\n");
    undo.recordBeforeWrite(existing);
    fs.writeFileSync(existing, "v4\n");
    undo.commitTurn();

    expect(undo.depth()).toBe(2);

    const r2 = undo.undoLast(dir);
    expect(r2.undone).toBe(true);
    expect(r2.deleted).toContain("b.ts");
    expect(r2.restored).toContain("a.ts");
    expect(fs.existsSync(created)).toBe(false);
    expect(fs.readFileSync(existing, "utf8")).toBe("v3\n");

    const r1 = undo.undoLast(dir);
    expect(r1.undone).toBe(true);
    expect(fs.readFileSync(existing, "utf8")).toBe("v1\n");

    expect(undo.undoLast(dir).undone).toBe(false);
  });

  test("refuses to restore or unlink when target was replaced by an escaping symlink", () => {
    const dir = makeTempDir();
    const outside = makeTempDir();
    const victim = path.join(outside, "victim.txt");
    const target = path.join(dir, "file.ts");
    fs.writeFileSync(victim, "KEEP-ME");
    fs.writeFileSync(target, "original");

    const undo = new UndoManager();
    undo.beginTurn("symlink attack");
    undo.recordBeforeWrite(target);
    fs.unlinkSync(target);
    fs.symlinkSync(victim, target);
    undo.commitTurn();

    const res = undo.undoLast(dir);
    expect(res.undone).toBe(true);
    expect(res.restored).toHaveLength(0);
    expect(fs.readFileSync(victim, "utf8")).toBe("KEEP-ME");
  });
});

describe("compactConversation", () => {
  test("estimates tokens and triggers auto-compact at 75%", () => {
    const msgs: ChatMessage[] = [{ role: "system", content: "x".repeat(380) }];
    expect(estimateMessagesTokens(msgs)).toBeGreaterThanOrEqual(100);
    expect(shouldAutoCompact(74_999, 100_000)).toBe(false);
    expect(shouldAutoCompact(75_000, 100_000)).toBe(true);
  });

  test("preserves static system prompt and recent tail", async () => {
    const messages: ChatMessage[] = [
      { role: "system", content: "STATIC_SYSTEM_PROMPT" },
      ...Array.from({ length: 12 }, (_, i) => ({
        role: (i % 2 === 0 ? "user" : "assistant") as "user" | "assistant",
        content: `message ${i}: ${"detail ".repeat(40)}`,
      })),
    ];

    const fakeClient = {
      async streamChat() {
        return {
          message: { role: "assistant" as const, content: "## Goal\nFix bug\n## Next Steps\nRun tests" },
          toolCalls: [],
          thinking: "",
          content: "## Goal\nFix bug\n## Next Steps\nRun tests",
          finishReason: "stop",
          metrics: {
            effort: "low" as const,
            effortReason: "compact",
            ttftMs: 10,
            totalMs: 20,
            promptTokens: 100,
            cachedTokens: 0,
            completionTokens: 20,
            tokensPerSec: 100,
            cacheHitRate: 0,
          },
        };
      },
    } as unknown as LocalLlmClient;

    const res = await compactConversation(fakeClient, messages, { keepRecent: 4 });
    expect(res.compacted).toBe(true);
    expect(res.messages[0]).toEqual({ role: "system", content: "STATIC_SYSTEM_PROMPT" });
    expect(res.messages[1]?.content).toContain("<compacted_history>");
    expect(res.messages[1]?.content).toContain("## Goal");
    expect(res.messages).toHaveLength(6); // system + summary + 4 recent
    expect(res.afterTokens).toBeLessThan(res.beforeTokens);
  });
});
