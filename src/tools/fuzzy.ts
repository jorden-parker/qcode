export interface ClosestMatch {
  startLine: number;
  endLine: number;
  score: number;
  snippet: string;
}

function normalizeLine(line: string): string {
  return line.trim().replace(/\s+/g, " ");
}

function tokenize(text: string): Set<string> {
  const parts = text.toLowerCase().match(/[a-z0-9_]+/g) ?? [];
  return new Set(parts);
}

function jaccard(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 && b.size === 0) return 1;
  if (a.size === 0 || b.size === 0) return 0;
  let intersection = 0;
  for (const tok of a) {
    if (b.has(tok)) intersection++;
  }
  return intersection / (a.size + b.size - intersection);
}

export function findClosestMatch(fileContent: string, needle: string): ClosestMatch | null {
  const fileLines = fileContent.split("\n");
  const needleLines = needle.split("\n").filter((l) => l.trim().length > 0);
  if (fileLines.length === 0 || needleLines.length === 0) return null;

  const rawNeedleLines = needle.split("\n");
  const winSize = Math.min(fileLines.length, Math.max(1, rawNeedleLines.length));
  const normNeedle = needleLines.map(normalizeLine).join("\n");
  const needleTokens = tokenize(normNeedle);

  let bestStart = -1;
  let bestScore = 0;

  for (let start = 0; start <= fileLines.length - winSize; start++) {
    const windowLines = fileLines.slice(start, start + winSize);
    const normWindow = windowLines.map(normalizeLine).filter(Boolean).join("\n");

    let score = 0;
    if (normWindow === normNeedle) {
      score = 1;
    } else {
      const windowTokens = tokenize(normWindow);
      const tokenScore = jaccard(needleTokens, windowTokens);
      let lineMatches = 0;
      const windowNormSet = new Set(windowLines.map(normalizeLine));
      for (const nl of needleLines) {
        if (windowNormSet.has(normalizeLine(nl))) lineMatches++;
      }
      const lineScore = lineMatches / needleLines.length;
      score = tokenScore * 0.6 + lineScore * 0.4;
    }

    if (score > bestScore) {
      bestScore = score;
      bestStart = start;
      if (score === 1) break;
    }
  }

  if (bestStart === -1 || bestScore < 0.35) return null;

  const end = bestStart + winSize;
  const snippet = fileLines
    .slice(bestStart, end)
    .map((line, i) => `${bestStart + i + 1}\t${line}`)
    .join("\n");

  return {
    startLine: bestStart + 1,
    endLine: end,
    score: Math.round(bestScore * 100) / 100,
    snippet,
  };
}
