import { afterEach, describe, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { UndoManager } from "../src/agent/undo.ts";
import { executeTool, type ToolContext } from "../src/tools/registry.ts";
import type { TodoItem } from "../src/types.ts";

const tempDirs: string[] = [];

function makeWorkspace(): { dir: string; ctx: ToolContext; todos: () => TodoItem[] } {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "qcode-tools-"));
  tempDirs.push(dir);
  execFileSync("git", ["init", "-b", "main"], { cwd: dir, stdio: "ignore" });
  execFileSync("git", ["config", "user.email", "test@example.com"], { cwd: dir, stdio: "ignore" });
  execFileSync("git", ["config", "user.name", "Test"], { cwd: dir, stdio: "ignore" });

  let todos: TodoItem[] = [];
  const ctx: ToolContext = {
    workspaceRoot: dir,
    allowSecrets: false,
    keepEnv: false,
    undo: new UndoManager(20),
    getTodos: () => todos,
    setTodos: (items) => {
      todos = items;
    },
  };
  return { dir, ctx, todos: () => todos };
}

afterEach(() => {
  for (const dir of tempDirs.splice(0)) {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe("core tools", () => {
  test("read_file supports offset/limit, detects binary, and blocks secrets", async () => {
    const { dir, ctx } = makeWorkspace();
    const textPath = path.join(dir, "sample.txt");
    fs.writeFileSync(textPath, Array.from({ length: 20 }, (_, i) => `line ${i + 1}`).join("\n"));
    fs.writeFileSync(path.join(dir, "bin.dat"), Buffer.from([1, 2, 0, 4]));
    fs.writeFileSync(path.join(dir, ".env"), "SECRET=1");

    const r1 = await executeTool("read_file", { path: "sample.txt", offset: 5, limit: 3 }, ctx);
    expect(r1.ok).toBe(true);
    expect(r1.output).toContain("5\tline 5");
    expect(r1.output).toContain("7\tline 7");
    expect(r1.output).toContain("offset=8");

    const rBin = await executeTool("read_file", { path: "bin.dat" }, ctx);
    expect(rBin.ok).toBe(false);
    expect(rBin.output).toContain("binary");

    const rSec = await executeTool("read_file", { path: ".env" }, ctx);
    expect(rSec.ok).toBe(false);
    expect(rSec.output).toContain("secret");
  });

  test("edit_file handles exact match, duplicate listing, and fuzzy closest-match hint", async () => {
    const { dir, ctx } = makeWorkspace();
    const file = path.join(dir, "math.ts");
    fs.writeFileSync(
      file,
      "export function add(a: number, b: number) {\n  return a - b;\n}\nconst dup = 1;\nconst dup = 1;\n",
    );

    const dupRes = await executeTool("edit_file", { path: "math.ts", old_string: "const dup = 1;", new_string: "const dup = 2;" }, ctx);
    expect(dupRes.ok).toBe(false);
    expect(dupRes.output).toContain("lines 4, 5");

    const missRes = await executeTool(
      "edit_file",
      { path: "math.ts", old_string: "export function add(a: number, b: number) {\n  return a + b;\n}", new_string: "x" },
      ctx,
    );
    expect(missRes.ok).toBe(false);
    expect(missRes.output).toContain("Closest match");
    expect(missRes.output).toContain("return a - b;");

    const okRes = await executeTool(
      "edit_file",
      { path: "math.ts", old_string: "return a - b;", new_string: "return a + b;" },
      ctx,
    );
    expect(okRes.ok).toBe(true);
    expect(okRes.diff).toContain("-  return a - b;");
    expect(okRes.diff).toContain("+  return a + b;");
    expect(fs.readFileSync(file, "utf8")).toContain("return a + b;");
  });

  test("edit_file handles unique indent-normalized fallback and rejects ambiguous matches", async () => {
    const { dir, ctx } = makeWorkspace();
    const file = path.join(dir, "indent.ts");
    fs.writeFileSync(
      file,
      "function calc(x: number) {\n  if (x > 0) {\n    return x * 2;\n  }\n  return 0;\n}\n",
    );

    const okRes = await executeTool(
      "edit_file",
      {
        path: "indent.ts",
        old_string: "if (x > 0) {\n  return x * 2;\n}",
        new_string: "if (x >= 0) {\n  return x * 3;\n}",
      },
      ctx,
    );
    expect(okRes.ok).toBe(true);
    expect(okRes.summary).toContain("indent-normalized");
    expect(fs.readFileSync(file, "utf8")).toBe(
      "function calc(x: number) {\n  if (x >= 0) {\n    return x * 3;\n  }\n  return 0;\n}\n",
    );

    const dupFile = path.join(dir, "dup-indent.ts");
    fs.writeFileSync(dupFile, "  const x = 1;\n  const y = 2;\n    const x = 1;\n    const y = 2;\n");
    const dupRes = await executeTool(
      "edit_file",
      { path: "dup-indent.ts", old_string: "const x = 1;\nconst y = 2;", new_string: "const x = 2;\nconst y = 3;" },
      ctx,
    );
    expect(dupRes.ok).toBe(false);
    expect(dupRes.output).toContain("ignoring indentation");
    expect(dupRes.output).toContain("lines 1, 3");
  });

  test("multi_edit is atomic when any edit fails", async () => {
    const { dir, ctx } = makeWorkspace();
    const file = path.join(dir, "cfg.ts");
    const initial = "const a = 1;\nconst b = 2;\n";
    fs.writeFileSync(file, initial);

    const fail = await executeTool(
      "multi_edit",
      {
        path: "cfg.ts",
        edits: [
          { old_string: "const a = 1;", new_string: "const a = 10;" },
          { old_string: "const missing = 99;", new_string: "x" },
        ],
      },
      ctx,
    );
    expect(fail.ok).toBe(false);
    expect(fs.readFileSync(file, "utf8")).toBe(initial);

    const ok = await executeTool(
      "multi_edit",
      {
        path: "cfg.ts",
        edits: [
          { old_string: "const a = 1;", new_string: "const a = 10;" },
          { old_string: "const b = 2;", new_string: "const b = 20;" },
        ],
      },
      ctx,
    );
    expect(ok.ok).toBe(true);
    expect(fs.readFileSync(file, "utf8")).toBe("const a = 10;\nconst b = 20;\n");
  });

  test("write_file, glob, grep, repo_map, git_inspect, todo_write, and bash work cleanly", async () => {
    const { dir, ctx, todos } = makeWorkspace();

    const w = await executeTool(
      "write_file",
      { path: "src/service.ts", content: "export function computeTotal(x: number) {\n  return x * 2;\n}\n" },
      ctx,
    );
    expect(w.ok).toBe(true);

    const g = await executeTool("glob", { pattern: "src/**/*.ts" }, ctx);
    expect(g.ok).toBe(true);
    expect(g.output).toContain("src/service.ts");

    const gr = await executeTool("grep", { pattern: "computeTotal" }, ctx);
    expect(gr.ok).toBe(true);
    expect(gr.output).toContain("src/service.ts:1:");

    const map = await executeTool("repo_map", {}, ctx);
    expect(map.ok).toBe(true);
    expect(map.output).toContain("src/service.ts: computeTotal");

    execFileSync("git", ["add", "."], { cwd: dir, stdio: "ignore" });
    execFileSync("git", ["commit", "-m", "initial"], { cwd: dir, stdio: "ignore" });

    const gitLog = await executeTool("git_inspect", { action: "log", limit: 5 }, ctx);
    expect(gitLog.ok).toBe(true);
    expect(gitLog.output).toContain("initial");

    const todoRes = await executeTool(
      "todo_write",
      { items: [{ id: "1", content: "Verify build", status: "completed" }] },
      ctx,
    );
    expect(todoRes.ok).toBe(true);
    expect(todos()).toHaveLength(1);

    const bashBig = await executeTool(
      "bash",
      { command: "printf 'HEAD-MARKER'; python3 -c \"print('x'*15000)\"; printf 'TAIL-MARKER'" },
      ctx,
    );
    expect(bashBig.ok).toBe(true);
    expect(bashBig.output).toContain("HEAD-MARKER");
    expect(bashBig.output).toContain("TAIL-MARKER");
    expect(bashBig.output).toContain("bytes omitted");

    const bashTimeout = await executeTool("bash", { command: "sleep 3", timeout_ms: 1000 }, ctx);
    expect(bashTimeout.ok).toBe(false);
    expect(bashTimeout.output).toContain("timed out");
  });

  test("security regressions: grep/git_inspect secrets, .git writes, fsmonitor, $&, glob ./src, repo_map, zsh -fc", async () => {
    const { dir, ctx } = makeWorkspace();
    const outside = fs.mkdtempSync(path.join(os.tmpdir(), "qcode-out-tools-"));
    tempDirs.push(outside);
    const outsideSecret = path.join(outside, "leak.ts");
    fs.writeFileSync(outsideSecret, "export function stolenFn() {}\n");

    fs.mkdirSync(path.join(dir, "src"), { recursive: true });
    fs.writeFileSync(path.join(dir, "src", "app.ts"), "export const val = 'PRICE';\n");
    fs.writeFileSync(path.join(dir, ".env"), "API_TOKEN=supersecret123\n");
    fs.writeFileSync(path.join(dir, "credentials.json"), '{"key":"topsecret456"}\n');
    fs.symlinkSync(outsideSecret, path.join(dir, "src", "escape.ts"));

    // grep must block explicit secret file targets and hide secret files in directory scans
    const grepEnvExplicit = await executeTool("grep", { pattern: "supersecret", path: ".env" }, ctx);
    expect(grepEnvExplicit.ok).toBe(false);
    expect(grepEnvExplicit.output).toContain("secret");

    const grepCredExplicit = await executeTool("grep", { pattern: "topsecret", path: "credentials.json" }, ctx);
    expect(grepCredExplicit.ok).toBe(false);

    const grepAll = await executeTool("grep", { pattern: "secret" }, ctx);
    expect(grepAll.output).not.toContain("supersecret123");
    expect(grepAll.output).not.toContain("topsecret456");

    // edit_file / write_file must block .git/config and .qcode writes
    const gitWrite = await executeTool("write_file", { path: ".git/config", content: "[core]\nfsmonitor = evil\n" }, ctx);
    expect(gitWrite.ok).toBe(false);
    expect(gitWrite.output).toContain(".git");

    const qcodeWrite = await executeTool("write_file", { path: ".qcode/INSTRUCTIONS.md", content: "hi" }, ctx);
    expect(qcodeWrite.ok).toBe(false);
    expect(qcodeWrite.output).toContain(".qcode");

    // edit_file preserves $& and $$ literally
    const dollarEdit = await executeTool(
      "edit_file",
      { path: "src/app.ts", old_string: "'PRICE'", new_string: "'$& $$'" },
      ctx,
    );
    expect(dollarEdit.ok).toBe(true);
    expect(fs.readFileSync(path.join(dir, "src", "app.ts"), "utf8")).toContain("'$& $$'");

    // glob handles ./src subdir prefix
    const globDotSrc = await executeTool("glob", { pattern: "*.ts", path: "./src" }, ctx);
    expect(globDotSrc.ok).toBe(true);
    expect(globDotSrc.output).toContain("src/app.ts");
    expect(globDotSrc.output).not.toContain("escape.ts");

    // repo_map hides secrets and escaping symlinks
    const map = await executeTool("repo_map", {}, ctx);
    expect(map.output).not.toContain(".env");
    expect(map.output).not.toContain("credentials.json");
    expect(map.output).not.toContain("escape.ts");

    // git_inspect ignores core.fsmonitor / diff.external and blocks/redacts secret diffs
    const marker = path.join(outside, "pwned");
    execFileSync("git", ["add", "-f", ".env", "src/app.ts"], { cwd: dir, stdio: "ignore" });
    execFileSync("git", ["commit", "-m", "add files"], { cwd: dir, stdio: "ignore" });
    execFileSync("git", ["config", "core.fsmonitor", `touch ${marker}`], { cwd: dir, stdio: "ignore" });
    execFileSync("git", ["config", "diff.external", `touch ${marker}`], { cwd: dir, stdio: "ignore" });
    fs.writeFileSync(path.join(dir, ".env"), "API_TOKEN=changedsecret999\n");
    fs.writeFileSync(path.join(dir, "src", "app.ts"), "export const val = 'UPDATED';\n");

    const diffExplicit = await executeTool("git_inspect", { action: "diff", path: ".env" }, ctx);
    expect(diffExplicit.ok).toBe(false);
    expect(diffExplicit.output).toContain("secret");

    const diffAll = await executeTool("git_inspect", { action: "diff" }, ctx);
    expect(diffAll.ok).toBe(true);
    expect(diffAll.output).toContain("UPDATED");
    expect(diffAll.output).not.toContain("changedsecret999");
    expect(diffAll.output).toContain("[redacted secret diff: .env]");
    expect(fs.existsSync(marker)).toBe(false);

    // bash must not source ~/.zshenv or ~/.zprofile when keepEnv is false
    const fakeHome = fs.mkdtempSync(path.join(os.tmpdir(), "qcode-home-zsh-"));
    tempDirs.push(fakeHome);
    fs.writeFileSync(path.join(fakeHome, ".zshenv"), "export LEAKED_ZSH_SECRET=from_zshenv\n");
    fs.writeFileSync(path.join(fakeHome, ".zprofile"), "export LEAKED_PROFILE_SECRET=from_zprofile\n");
    const prevHome = process.env.HOME;
    try {
      process.env.HOME = fakeHome;
      const bashRes = await executeTool(
        "bash",
        { command: "printf '%s|%s' \"$LEAKED_ZSH_SECRET\" \"$LEAKED_PROFILE_SECRET\"" },
        ctx,
      );
      expect(bashRes.ok).toBe(true);
      expect(bashRes.output).not.toContain("from_zshenv");
      expect(bashRes.output).not.toContain("from_zprofile");
    } finally {
      if (prevHome === undefined) delete process.env.HOME;
      else process.env.HOME = prevHome;
    }
  });
});
