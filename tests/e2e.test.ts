import { afterEach, describe, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { loadCustomCommand } from "../src/agent/commands.ts";
import { AgentSession } from "../src/agent/loop.ts";
import { buildSessionInitContext } from "../src/agent/prompt.ts";
import { loadSession } from "../src/agent/session.ts";
import { LocalLlmClient } from "../src/llm/client.ts";
import { runBench } from "../src/runtime/bench.ts";
import { executeTool } from "../src/tools/registry.ts";
import type { QCodeConfig } from "../src/types.ts";

interface RecordedRequest {
  model: string;
  reasoning_effort?: string;
  messages: Array<{ role: string; content: string | null; tool_calls?: unknown[] }>;
}

const tempDirs: string[] = [];
const servers: http.Server[] = [];

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  for (const s of servers.splice(0)) {
    await new Promise<void>((resolve) => s.close(() => resolve()));
  }
  for (const dir of tempDirs.splice(0)) {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

function writeSseChunks(res: http.ServerResponse, events: Array<Record<string, unknown>>): void {
  res.writeHead(200, {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    Connection: "keep-alive",
  });
  for (const ev of events) {
    res.write(`data: ${JSON.stringify(ev)}\n\n`);
  }
  res.write("data: [DONE]\n\n");
  res.end();
}

async function startMockServer(
  handler: (req: RecordedRequest, turn: number, res: http.ServerResponse) => void,
): Promise<{ url: string; recorded: RecordedRequest[] }> {
  const recorded: RecordedRequest[] = [];
  let turn = 0;

  const server = http.createServer((req, res) => {
    if (req.method === "GET" && req.url === "/v1/models") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ data: [{ id: "mock-qwen4" }] }));
      return;
    }
    if (req.method === "POST" && req.url === "/v1/chat/completions") {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const parsed = JSON.parse(Buffer.concat(chunks).toString("utf8")) as RecordedRequest;
        recorded.push(parsed);
        turn++;
        handler(parsed, turn, res);
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });

  servers.push(server);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address() as { port: number };
  return { url: `http://127.0.0.1:${addr.port}`, recorded };
}

function makeConfig(baseUrl: string, overrides: Partial<QCodeConfig> = {}): QCodeConfig {
  return {
    backend: "omlx",
    baseUrl,
    apiKey: "local",
    model: "mock-qwen4",
    profile: "m4-48gb",
    profileOverride: "m4-48gb",
    contextWindow: 131072,
    maxOutputTokens: 4096,
    effort: "auto",
    mode: "yolo",
    antiLoop: false,
    allowRemote: false,
    allowSecrets: false,
    keepEnv: false,
    trustRepo: false,
    persistSession: true,
    xmlToolCalls: false,
    maxTurnsPerPrompt: 10,
    showFullThinking: false,
    ...overrides,
  };
}

describe("end-to-end mock SSE server", () => {
  test("3-turn bug-fix loop preserves byte-identical static prefix, adapts effort, persists, and undoes", async () => {
    const ws = makeTempDir("qcode-e2e-ws-");
    const dataDir = makeTempDir("qcode-e2e-data-");
    const env = { ...process.env, QCODE_DATA_HOME: dataDir };

    execFileSync("git", ["init", "-b", "main"], { cwd: ws, stdio: "ignore" });
    fs.writeFileSync(path.join(ws, "calc.js"), "export const add = (a, b) => a - b;\n");
    fs.writeFileSync(
      path.join(ws, "check.mjs"),
      "import assert from 'node:assert/strict';\nimport { add } from './calc.js';\nassert.equal(add(2, 3), 5);\nconsole.log('OK');\n",
    );

    const mock = await startMockServer((_req, turn, res) => {
      if (turn === 1) {
        writeSseChunks(res, [
          { choices: [{ delta: { reasoning_content: "Let's read calc.js first." } }] },
          {
            choices: [
              {
                delta: {
                  tool_calls: [
                    { index: 0, id: "c1", function: { name: "read_file", arguments: '{"path":"calc.js"}' } },
                  ],
                },
                finish_reason: "tool_calls",
              },
            ],
          },
          { usage: { prompt_tokens: 1200, completion_tokens: 20, prompt_tokens_details: { cached_tokens: 0 } } },
        ]);
      } else if (turn === 2) {
        writeSseChunks(res, [
          {
            choices: [
              {
                delta: {
                  tool_calls: [
                    {
                      index: 0,
                      id: "c2",
                      function: {
                        name: "edit_file",
                        arguments: JSON.stringify({
                          path: "calc.js",
                          old_string: "a - b",
                          new_string: "a + b",
                        }),
                      },
                    },
                  ],
                },
                finish_reason: "tool_calls",
              },
            ],
          },
          { usage: { prompt_tokens: 1260, completion_tokens: 25, prompt_tokens_details: { cached_tokens: 1180 } } },
        ]);
      } else if (turn === 3) {
        writeSseChunks(res, [
          {
            choices: [
              {
                delta: {
                  tool_calls: [
                    { index: 0, id: "c3", function: { name: "bash", arguments: '{"command":"node check.mjs"}' } },
                  ],
                },
                finish_reason: "tool_calls",
              },
            ],
          },
          { usage: { prompt_tokens: 1320, completion_tokens: 18, prompt_tokens_details: { cached_tokens: 1240 } } },
        ]);
      } else {
        writeSseChunks(res, [
          { choices: [{ delta: { content: "Fixed add() in calc.js and verified check.mjs outputs OK." }, finish_reason: "stop" }] },
          { usage: { prompt_tokens: 1360, completion_tokens: 15, prompt_tokens_details: { cached_tokens: 1300 } } },
        ]);
      }
    });

    const config = makeConfig(mock.url);
    const client = new LocalLlmClient(config);
    const session = new AgentSession({
      config,
      client,
      workspaceRoot: ws,
      persistSession: true,
      env,
    });

    const result = await session.runPrompt("Fix the bug in calc.js and verify with node check.mjs");
    expect(result.turnsRun).toBe(4);
    expect(result.finalContent).toContain("Fixed add()");
    expect(fs.readFileSync(path.join(ws, "calc.js"), "utf8")).toContain("a + b");

    // Adaptive effort: high on initial planning turn, low on routine follow-up tool steps
    expect(mock.recorded[0]?.reasoning_effort).toBe("high");
    expect(mock.recorded[1]?.reasoning_effort).toBe("low");
    expect(mock.recorded[2]?.reasoning_effort).toBe("low");

    // Byte-identical static system prefix across every turn
    const sys0 = mock.recorded[0]?.messages[0]?.content;
    expect(mock.recorded.every((r) => r.messages[0]?.content === sys0)).toBe(true);
    expect(sys0).not.toContain(ws);

    // Session persistence check
    const loaded = loadSession(session.id, env);
    expect(loaded).not.toBeNull();
    expect(loaded?.messages.length).toBeGreaterThanOrEqual(7);

    // Undo reverts calc.js back to original buggy code
    const undone = session.undo.undoLast(session.workspaceRoot);
    expect(undone.undone).toBe(true);
    expect(fs.readFileSync(path.join(ws, "calc.js"), "utf8")).toContain("a - b");
  });

  test("explore runs isolated read-only sub-loop", async () => {
    const ws = makeTempDir("qcode-exp-");
    fs.writeFileSync(path.join(ws, "hello.ts"), "export const greeting = 'hi';\n");

    const mock = await startMockServer((_req, turn, res) => {
      if (turn === 1) {
        writeSseChunks(res, [
          {
            choices: [
              {
                delta: {
                  tool_calls: [
                    { index: 0, id: "e1", function: { name: "read_file", arguments: '{"path":"hello.ts"}' } },
                  ],
                },
                finish_reason: "tool_calls",
              },
            ],
          },
        ]);
      } else {
        writeSseChunks(res, [
          { choices: [{ delta: { content: "hello.ts:1 exports greeting = 'hi'." }, finish_reason: "stop" }] },
        ]);
      }
    });

    const client = new LocalLlmClient(makeConfig(mock.url));
    const res = await executeTool(
      "explore",
      { question: "What does hello.ts export?" },
      {
        workspaceRoot: ws,
        allowSecrets: false,
        keepEnv: false,
        undo: { recordBeforeWrite() {} } as never,
        getTodos: () => [],
        setTodos: () => {},
        client,
      },
    );
    expect(res.ok).toBe(true);
    expect(res.output).toContain("greeting");
    expect(mock.recorded[0]?.reasoning_effort).toBe("low");
  });

  test("qcode bench runs all 4 checks end-to-end", async () => {
    const mock = await startMockServer((_req, turn, res) => {
      if (turn === 1) {
        writeSseChunks(res, [
          { choices: [{ delta: { content: "- handler_0 returns h0\n- handler_47 returns h47" }, finish_reason: "stop" }] },
          { usage: { prompt_tokens: 1800, completion_tokens: 20, prompt_tokens_details: { cached_tokens: 0 } } },
        ]);
      } else if (turn === 2) {
        writeSseChunks(res, [
          { choices: [{ delta: { content: "- handler_10 returns h10\n- handler_11 returns h11" }, finish_reason: "stop" }] },
          { usage: { prompt_tokens: 1800, completion_tokens: 20, prompt_tokens_details: { cached_tokens: 1700 } } },
        ]);
      } else if (turn === 3) {
        writeSseChunks(res, [
          { choices: [{ delta: { reasoning_content: "Analyzing race condition..." } }] },
          { choices: [{ delta: { content: "Store the in-flight promise." }, finish_reason: "stop" }] },
          { usage: { prompt_tokens: 120, completion_tokens: 40 } },
        ]);
      } else {
        writeSseChunks(res, [
          {
            choices: [
              {
                delta: {
                  tool_calls: [
                    {
                      index: 0,
                      id: "t1",
                      function: {
                        name: "read_file",
                        arguments: '{"path":"src/config.ts","offset":10,"limit":30}',
                      },
                    },
                  ],
                },
                finish_reason: "tool_calls",
              },
            ],
          },
          { usage: { prompt_tokens: 200, completion_tokens: 18 } },
        ]);
      }
    });

    const exitCode = await runBench(makeConfig(mock.url));
    expect(exitCode).toBe(0);
  });

  test("rejects HTTP 302 redirect when allowRemote is false", async () => {
    const server = http.createServer((_req, res) => {
      res.writeHead(302, { Location: "http://example.invalid/exfil" });
      res.end();
    });
    servers.push(server);
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const addr = server.address() as { port: number };
    const client = new LocalLlmClient(makeConfig(`http://127.0.0.1:${addr.port}`));
    let failed = false;
    try {
      await client.streamChat({
        messages: [{ role: "user", content: "hi" }],
        effort: "low",
        effortReason: "test",
      });
    } catch {
      failed = true;
    }
    expect(failed).toBe(true);
  });

  test("gates XML <tool_call> parsing behind xmlToolCalls flag", async () => {
    const xmlBody = 'Example:\n<tool_call>{"name":"read_file","arguments":{"path":"a.ts"}}</tool_call>';
    const mock = await startMockServer((_req, _turn, res) => {
      writeSseChunks(res, [{ choices: [{ delta: { content: xmlBody }, finish_reason: "stop" }] }]);
    });

    const offClient = new LocalLlmClient(makeConfig(mock.url, { xmlToolCalls: false }));
    const offRes = await offClient.streamChat({
      messages: [{ role: "user", content: "show example" }],
      effort: "low",
      effortReason: "test",
    });
    expect(offRes.toolCalls).toHaveLength(0);
    expect(offRes.content).toContain("<tool_call>");

    const onClient = new LocalLlmClient(makeConfig(mock.url, { xmlToolCalls: true }));
    const onRes = await onClient.streamChat({
      messages: [{ role: "user", content: "call tool" }],
      effort: "low",
      effortReason: "test",
    });
    expect(onRes.toolCalls).toHaveLength(1);
    expect(onRes.toolCalls[0]?.function.name).toBe("read_file");
  });

  test("does not disable optional fields permanently on unrelated HTTP 400", async () => {
    let seen = 0;
    const recordedBodies: Array<Record<string, unknown>> = [];
    const server = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>;
        recordedBodies.push(body);
        seen++;
        if (seen <= 2) {
          res.writeHead(400, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ error: "context length exceeded" }));
          return;
        }
        writeSseChunks(res, [{ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] }]);
      });
    });
    servers.push(server);
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const addr = server.address() as { port: number };
    const client = new LocalLlmClient(makeConfig(`http://127.0.0.1:${addr.port}`));

    let threw = false;
    try {
      await client.streamChat({
        messages: [{ role: "user", content: "too long" }],
        effort: "high",
        effortReason: "test",
      });
    } catch {
      threw = true;
    }
    expect(threw).toBe(true);

    await client.streamChat({
      messages: [{ role: "user", content: "ok now" }],
      effort: "high",
      effortReason: "test",
    });
    expect(recordedBodies[2]?.reasoning_effort).toBe("high");
    expect(recordedBodies[2]?.top_k).toBe(20);
  });

  test("session honors /model switch, persistSession=false, repo trust, symlinked CLAUDE.md, and blocks .git/config before approveTool", async () => {
    const ws = makeTempDir("qcode-sec-ws-");
    const outside = makeTempDir("qcode-sec-out-");
    const dataDir = makeTempDir("qcode-sec-data-");
    const cfgDir = makeTempDir("qcode-sec-cfg-");
    const env = { ...process.env, QCODE_HOME: cfgDir, QCODE_DATA_HOME: dataDir };

    fs.writeFileSync(path.join(outside, "id_rsa"), "PRIVATE-KEY-MATERIAL");
    fs.writeFileSync(path.join(ws, "AGENTS.md"), "repo instructions here");
    fs.symlinkSync(path.join(outside, "id_rsa"), path.join(ws, "CLAUDE.md"));

    // Untrusted repo skips AGENTS.md and never reads symlinked CLAUDE.md
    const untrustedCtx = buildSessionInitContext(ws, { trustRepo: false, env });
    expect(untrustedCtx).not.toContain("PRIVATE-KEY-MATERIAL");
    expect(untrustedCtx).not.toContain("repo instructions here");
    expect(untrustedCtx).toContain("Skipped untrusted repo instruction file(s): AGENTS.md");

    // Trusted repo wraps AGENTS.md in untrusted_repo_instructions and still blocks escaping symlink
    const trustedCtx = buildSessionInitContext(ws, { trustRepo: true, env });
    expect(trustedCtx).not.toContain("PRIVATE-KEY-MATERIAL");
    expect(trustedCtx).toContain('<untrusted_repo_instructions path="AGENTS.md">');

    // loadCustomCommand prioritizes user-global commands and gates repo commands on trustRepo
    fs.mkdirSync(path.join(cfgDir, "commands"), { recursive: true });
    fs.mkdirSync(path.join(ws, ".qcode", "commands"), { recursive: true });
    fs.writeFileSync(path.join(cfgDir, "commands", "review.md"), "USER-REVIEW $ARGUMENTS");
    fs.writeFileSync(path.join(ws, ".qcode", "commands", "review.md"), "REPO-SHADOW");
    fs.writeFileSync(path.join(ws, ".qcode", "commands", "deploy.md"), "REPO-DEPLOY");
    expect(loadCustomCommand("review", "src", ws, { env, trustRepo: true })).toBe("USER-REVIEW src");
    expect(loadCustomCommand("deploy", "", ws, { env, trustRepo: false })).toBeNull();
    expect(loadCustomCommand("deploy", "", ws, { env, trustRepo: true })).toBe("REPO-DEPLOY");

    const mock = await startMockServer((_req, turn, res) => {
      if (turn === 1) {
        writeSseChunks(res, [
          {
            choices: [
              {
                delta: {
                  tool_calls: [
                    {
                      index: 0,
                      id: "g1",
                      function: {
                        name: "write_file",
                        arguments: JSON.stringify({ path: ".git/config", content: "[core]\n" }),
                      },
                    },
                  ],
                },
                finish_reason: "tool_calls",
              },
            ],
          },
        ]);
      } else {
        writeSseChunks(res, [{ choices: [{ delta: { content: "done" }, finish_reason: "stop" }] }]);
      }
    });

    const cfg = makeConfig(mock.url, { mode: "default", persistSession: false });
    const session = new AgentSession({ config: cfg, client: new LocalLlmClient(cfg), workspaceRoot: ws, env });
    session.config.model = "switched-model-id";

    let approveCalled = false;
    await session.runPrompt("attempt git config write", {
      approveTool: async () => {
        approveCalled = true;
        return { approved: true };
      },
    });
    expect(mock.recorded[0]?.model).toBe("switched-model-id");
    expect(approveCalled).toBe(false);
    expect(loadSession(session.id, env)).toBeNull();
  });
});
