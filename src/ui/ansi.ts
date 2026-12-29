const isColorEnabled = (): boolean => {
  if (process.env.NO_COLOR !== undefined && process.env.NO_COLOR !== "") return false;
  if (process.env.FORCE_COLOR === "0") return false;
  if (process.env.FORCE_COLOR !== undefined && process.env.FORCE_COLOR !== "") return true;
  return Boolean(process.stdout.isTTY);
};

function wrap(code: string, close: string, text: string): string {
  if (!isColorEnabled()) return text;
  return `\x1b[${code}m${text}\x1b[${close}m`;
}

export const ansi = {
  bold: (s: string) => wrap("1", "22", s),
  dim: (s: string) => wrap("2", "22", s),
  italic: (s: string) => wrap("3", "23", s),
  red: (s: string) => wrap("31", "39", s),
  green: (s: string) => wrap("32", "39", s),
  yellow: (s: string) => wrap("33", "39", s),
  blue: (s: string) => wrap("34", "39", s),
  magenta: (s: string) => wrap("35", "39", s),
  cyan: (s: string) => wrap("36", "39", s),
  gray: (s: string) => wrap("90", "39", s),
  bgRed: (s: string) => wrap("41", "49", s),
  bgGreen: (s: string) => wrap("42", "49", s),
  enabled: isColorEnabled,
};

export function stripAnsi(text: string): string {
  return text.replace(/\x1b\[[0-9;]*m/g, "");
}

export function sanitizeTerminalText(text: string): string {
  return text
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "")
    .replace(/\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g, "")
    .replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, "")
    .replace(/\x1b[@-Z\\-_]/g, "")
    .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]/g, "");
}

export function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "0ms";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(ms < 10_000 ? 1 : 0)}s`;
  const mins = Math.floor(ms / 60_000);
  const secs = Math.round((ms % 60_000) / 1000);
  return `${mins}m${secs}s`;
}

export function formatTokens(count: number): string {
  if (!Number.isFinite(count) || count < 0) return "0";
  if (count < 1000) return `${Math.round(count)}`;
  if (count < 1_000_000) {
    const k = count / 1000;
    return `${k < 10 ? k.toFixed(1) : Math.round(k)}k`;
  }
  return `${(count / 1_000_000).toFixed(2)}M`;
}

export function renderBar(ratio: number, width = 16): string {
  const clamped = Math.max(0, Math.min(1, ratio));
  const filled = Math.round(clamped * width);
  const empty = width - filled;
  return `${"█".repeat(filled)}${"░".repeat(empty)}`;
}

export function renderTable(headers: string[], rows: string[][]): string {
  const widths = headers.map((h, col) => {
    let max = stripAnsi(h).length;
    for (const row of rows) {
      const cell = row[col] ?? "";
      const len = stripAnsi(cell).length;
      if (len > max) max = len;
    }
    return max;
  });

  const pad = (cell: string, width: number): string => {
    const diff = width - stripAnsi(cell).length;
    return diff > 0 ? cell + " ".repeat(diff) : cell;
  };

  const lines: string[] = [];
  lines.push(headers.map((h, i) => ansi.bold(pad(h, widths[i] ?? 0))).join("  "));
  lines.push(widths.map((w) => ansi.dim("─".repeat(w))).join("  "));
  for (const row of rows) {
    lines.push(headers.map((_, i) => pad(row[i] ?? "", widths[i] ?? 0)).join("  "));
  }
  return lines.join("\n");
}
