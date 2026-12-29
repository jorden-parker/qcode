import { ansi } from "./ansi.ts";

interface DiffOp {
  type: "equal" | "delete" | "insert";
  line: string;
  oldLine: number;
  newLine: number;
}

const MAX_LCS_LINES = 4000;

function splitLines(text: string): string[] {
  if (text === "") return [];
  const normalized = text.replace(/\r\n/g, "\n");
  const lines = normalized.split("\n");
  if (lines.length > 0 && lines[lines.length - 1] === "") {
    lines.pop();
  }
  return lines;
}

function buildFallbackOps(oldLines: string[], newLines: string[]): DiffOp[] {
  let prefix = 0;
  const maxPrefix = Math.min(oldLines.length, newLines.length);
  while (prefix < maxPrefix && oldLines[prefix] === newLines[prefix]) {
    prefix++;
  }

  let suffix = 0;
  const maxSuffix = Math.min(oldLines.length - prefix, newLines.length - prefix);
  while (
    suffix < maxSuffix &&
    oldLines[oldLines.length - 1 - suffix] === newLines[newLines.length - 1 - suffix]
  ) {
    suffix++;
  }

  const ops: DiffOp[] = [];
  for (let i = 0; i < prefix; i++) {
    ops.push({ type: "equal", line: oldLines[i] ?? "", oldLine: i + 1, newLine: i + 1 });
  }
  for (let i = prefix; i < oldLines.length - suffix; i++) {
    ops.push({ type: "delete", line: oldLines[i] ?? "", oldLine: i + 1, newLine: prefix + 1 });
  }
  for (let j = prefix; j < newLines.length - suffix; j++) {
    ops.push({ type: "insert", line: newLines[j] ?? "", oldLine: prefix + 1, newLine: j + 1 });
  }
  for (let k = 0; k < suffix; k++) {
    const oi = oldLines.length - suffix + k;
    const ni = newLines.length - suffix + k;
    ops.push({ type: "equal", line: oldLines[oi] ?? "", oldLine: oi + 1, newLine: ni + 1 });
  }
  return ops;
}

function buildLcsOps(oldLines: string[], newLines: string[]): DiffOp[] {
  // Trim common prefix/suffix first to keep DP matrix tiny.
  let prefix = 0;
  const maxPrefix = Math.min(oldLines.length, newLines.length);
  while (prefix < maxPrefix && oldLines[prefix] === newLines[prefix]) {
    prefix++;
  }

  let suffix = 0;
  const maxSuffix = Math.min(oldLines.length - prefix, newLines.length - prefix);
  while (
    suffix < maxSuffix &&
    oldLines[oldLines.length - 1 - suffix] === newLines[newLines.length - 1 - suffix]
  ) {
    suffix++;
  }

  const midOld = oldLines.slice(prefix, oldLines.length - suffix);
  const midNew = newLines.slice(prefix, newLines.length - suffix);

  if (midOld.length * midNew.length > 2_500_000) {
    return buildFallbackOps(oldLines, newLines);
  }

  const m = midOld.length;
  const n = midNew.length;
  const dp: Int32Array[] = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));

  for (let i = m - 1; i >= 0; i--) {
    const row = dp[i]!;
    const nextRow = dp[i + 1]!;
    const a = midOld[i];
    for (let j = n - 1; j >= 0; j--) {
      if (a === midNew[j]) {
        row[j] = (nextRow[j + 1] ?? 0) + 1;
      } else {
        const down = nextRow[j] ?? 0;
        const right = row[j + 1] ?? 0;
        row[j] = down >= right ? down : right;
      }
    }
  }

  const ops: DiffOp[] = [];
  for (let i = 0; i < prefix; i++) {
    ops.push({ type: "equal", line: oldLines[i] ?? "", oldLine: i + 1, newLine: i + 1 });
  }

  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (midOld[i] === midNew[j]) {
      ops.push({
        type: "equal",
        line: midOld[i] ?? "",
        oldLine: prefix + i + 1,
        newLine: prefix + j + 1,
      });
      i++;
      j++;
    } else {
      const down = dp[i + 1]?.[j] ?? 0;
      const right = dp[i]?.[j + 1] ?? 0;
      if (down >= right) {
        ops.push({
          type: "delete",
          line: midOld[i] ?? "",
          oldLine: prefix + i + 1,
          newLine: prefix + j + 1,
        });
        i++;
      } else {
        ops.push({
          type: "insert",
          line: midNew[j] ?? "",
          oldLine: prefix + i + 1,
          newLine: prefix + j + 1,
        });
        j++;
      }
    }
  }
  while (i < m) {
    ops.push({
      type: "delete",
      line: midOld[i] ?? "",
      oldLine: prefix + i + 1,
      newLine: prefix + j + 1,
    });
    i++;
  }
  while (j < n) {
    ops.push({
      type: "insert",
      line: midNew[j] ?? "",
      oldLine: prefix + i + 1,
      newLine: prefix + j + 1,
    });
    j++;
  }

  for (let k = 0; k < suffix; k++) {
    const oi = oldLines.length - suffix + k;
    const ni = newLines.length - suffix + k;
    ops.push({ type: "equal", line: oldLines[oi] ?? "", oldLine: oi + 1, newLine: ni + 1 });
  }

  return ops;
}

export function createUnifiedDiff(
  filePath: string,
  oldText: string,
  newText: string,
  contextLines = 3,
): string {
  if (oldText === newText) return "";

  const oldLines = splitLines(oldText);
  const newLines = splitLines(newText);
  const ops =
    oldLines.length > MAX_LCS_LINES || newLines.length > MAX_LCS_LINES
      ? buildFallbackOps(oldLines, newLines)
      : buildLcsOps(oldLines, newLines);

  const changeIndices: number[] = [];
  for (let idx = 0; idx < ops.length; idx++) {
    if (ops[idx]?.type !== "equal") changeIndices.push(idx);
  }
  if (changeIndices.length === 0) return "";

  const hunks: Array<{ start: number; end: number }> = [];
  for (const idx of changeIndices) {
    const start = Math.max(0, idx - contextLines);
    const end = Math.min(ops.length - 1, idx + contextLines);
    const prev = hunks[hunks.length - 1];
    if (prev && start <= prev.end + 1) {
      prev.end = Math.max(prev.end, end);
    } else {
      hunks.push({ start, end });
    }
  }

  const out: string[] = [`--- a/${filePath}`, `+++ b/${filePath}`];
  for (const hunk of hunks) {
    const slice = ops.slice(hunk.start, hunk.end + 1);
    const first = slice[0];
    if (!first) continue;
    const oldStart = first.oldLine;
    const newStart = first.newLine;
    const oldCount = slice.filter((o) => o.type !== "insert").length;
    const newCount = slice.filter((o) => o.type !== "delete").length;
    out.push(`@@ -${oldStart},${oldCount} +${newStart},${newCount} @@`);
    for (const op of slice) {
      if (op.type === "equal") out.push(` ${op.line}`);
      else if (op.type === "delete") out.push(`-${op.line}`);
      else out.push(`+${op.line}`);
    }
  }

  return out.join("\n");
}

export function formatColoredDiff(diffText: string, maxLines = 80): string {
  if (!diffText) return "";
  const lines = diffText.split("\n");
  const truncated = lines.length > maxLines;
  const shown = truncated ? lines.slice(0, maxLines) : lines;

  const formatted = shown.map((line) => {
    if (line.startsWith("--- ") || line.startsWith("+++ ")) return ansi.bold(line);
    if (line.startsWith("@@ ")) return ansi.cyan(line);
    if (line.startsWith("+")) return ansi.green(line);
    if (line.startsWith("-")) return ansi.red(line);
    return ansi.dim(line);
  });

  if (truncated) {
    formatted.push(ansi.dim(`... (${lines.length - maxLines} more diff lines truncated)`));
  }
  return formatted.join("\n");
}
