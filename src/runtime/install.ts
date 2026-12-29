import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { ansi } from "../ui/ansi.ts";

export interface InstallOptions {
  repoRoot: string;
  prefix?: string;
  env?: NodeJS.ProcessEnv;
}

export function resolveInstallPaths(opts: InstallOptions): {
  binDir: string;
  binLink: string;
  targetBin: string;
  zfuncDir: string;
  completionLink: string;
  targetCompletion: string;
} {
  const home = opts.env?.HOME || os.homedir();
  const prefix = opts.prefix ?? path.join(home, ".local");
  const binDir = path.join(prefix, "bin");
  const zfuncDir = path.join(home, ".zfunc");
  return {
    binDir,
    binLink: path.join(binDir, "qcode"),
    targetBin: path.join(opts.repoRoot, "bin", "qcode"),
    zfuncDir,
    completionLink: path.join(zfuncDir, "_qcode"),
    targetCompletion: path.join(opts.repoRoot, "completions", "_qcode"),
  };
}

export function runInstall(opts: InstallOptions): number {
  const p = resolveInstallPaths(opts);
  fs.mkdirSync(p.binDir, { recursive: true });
  if (fs.existsSync(p.binLink) || fs.lstatSync(p.binLink, { throwIfNoEntry: false })) {
    fs.unlinkSync(p.binLink);
  }
  fs.symlinkSync(p.targetBin, p.binLink);

  if (fs.existsSync(p.targetCompletion)) {
    fs.mkdirSync(p.zfuncDir, { recursive: true });
    if (fs.existsSync(p.completionLink) || fs.lstatSync(p.completionLink, { throwIfNoEntry: false })) {
      fs.unlinkSync(p.completionLink);
    }
    fs.symlinkSync(p.targetCompletion, p.completionLink);
  }

  process.stdout.write(`${ansi.green("Installed:")} ${p.binLink} -> ${p.targetBin}\n`);
  process.stdout.write(`${ansi.green("Completion:")} ${p.completionLink} -> ${p.targetCompletion}\n`);

  const pathEnv = (opts.env?.PATH ?? process.env.PATH ?? "").split(":");
  if (!pathEnv.includes(p.binDir)) {
    process.stdout.write(
      `\n${ansi.yellow("Note:")} Add ${ansi.cyan(p.binDir)} to your PATH (e.g. in ~/.zshrc):\n  export PATH="${p.binDir}:$PATH"\n`,
    );
  }
  return 0;
}

export function runUninstall(opts: InstallOptions): number {
  const p = resolveInstallPaths(opts);
  let removed = 0;

  for (const link of [p.binLink, p.completionLink]) {
    const stat = fs.lstatSync(link, { throwIfNoEntry: false });
    if (stat) {
      fs.unlinkSync(link);
      process.stdout.write(`${ansi.green("Removed:")} ${link}\n`);
      removed++;
    }
  }

  if (removed === 0) {
    process.stdout.write(`${ansi.dim("Nothing to remove.")}\n`);
  }
  return 0;
}
