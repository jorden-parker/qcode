import { spawnSync } from "node:child_process";
import { computeSafeWiredLimitMb, detectHardware } from "../hardware.ts";
import { ansi } from "../ui/ansi.ts";

const SUDO_BIN = "/usr/bin/sudo";
const SYSCTL_BIN = "/usr/sbin/sysctl";

export function runTune(opts: {
  apply?: boolean;
  reset?: boolean;
  memGbOverride?: number;
} = {}): number {
  const hw = detectHardware();
  const totalMemGb = opts.memGbOverride ?? hw.totalMemGb;
  const calc = computeSafeWiredLimitMb(totalMemGb);

  const currentText =
    hw.wiredLimitMb > 0
      ? `${hw.wiredLimitMb} MB (${(hw.wiredLimitMb / 1024).toFixed(1)} GB)`
      : `0 (macOS default, ~${calc.macOsDefaultApproxMb} MB / ${(calc.macOsDefaultApproxMb / 1024).toFixed(1)} GB)`;

  process.stdout.write(`${ansi.bold("macOS Metal wired memory limit")}\n`);
  process.stdout.write(`  Total RAM:      ${totalMemGb} GB${opts.memGbOverride ? " (override)" : ""}\n`);
  process.stdout.write(`  Current limit:  ${currentText}\n`);
  process.stdout.write(
    `  Recommended:    ${calc.recommendedMb} MB (${calc.recommendedMb / 1024} GB GPU, ${calc.reserveGb} GB reserved for macOS)\n\n`,
  );

  if (opts.reset) {
    if (process.platform !== "darwin") {
      process.stderr.write(`${ansi.red("iogpu.wired_limit_mb is macOS-only.")}\n`);
      return 1;
    }
    process.stdout.write(`Running: ${ansi.cyan(`${SUDO_BIN} ${SYSCTL_BIN} iogpu.wired_limit_mb=0`)}\n`);
    const res = spawnSync(SUDO_BIN, [SYSCTL_BIN, "iogpu.wired_limit_mb=0"], { stdio: "inherit" });
    return res.status === 0 ? 0 : 1;
  }

  const cmd = `${SUDO_BIN} ${SYSCTL_BIN} iogpu.wired_limit_mb=${calc.recommendedMb}`;
  if (!opts.apply) {
    process.stdout.write(`To apply (resets on reboot):\n  ${ansi.cyan(cmd)}\n`);
    process.stdout.write(`Or run: ${ansi.cyan("qcode tune --apply")}\n`);
    process.stdout.write(`To restore default: ${ansi.cyan("qcode tune --reset")}\n`);
    return 0;
  }

  if (process.platform !== "darwin") {
    process.stderr.write(`${ansi.red("iogpu.wired_limit_mb is macOS-only.")}\n`);
    return 1;
  }
  process.stdout.write(`Running: ${ansi.cyan(cmd)}\n`);
  const res = spawnSync(SUDO_BIN, [SYSCTL_BIN, `iogpu.wired_limit_mb=${calc.recommendedMb}`], {
    stdio: "inherit",
  });
  return res.status === 0 ? 0 : 1;
}