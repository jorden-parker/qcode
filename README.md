# qcode

A fast, intelligent local coding agent and Apple Silicon runtime manager built in zero-dependency TypeScript for running **Qwen4-35B-A3B** (and other local models) on a **MacBook Pro M4 Pro 48 GB** — with Claude Code–level ergonomics and strict work-machine privacy.

## Why qcode is both intelligent and fast on M4 Pro 48 GB

| Lever | How qcode uses it |
| --- | --- |
| **Right model for 48 GB** | Targets **`Qwen4-35B-A3B`** (~35B MoE core with only ~3B active params per token, Apache 2.0, hybrid Gated DeltaNet + sparse attention, native tool calling & reasoning). |
| **Memory budget (PLE SSD offload)** | Qwen4 includes a ~20B sparse N-gram/PLE lookup table. Enabling `qwen4_ple_ssd_offload` (oMLX) or `--lazy-mode on` (`llama-server`) streams that table from NVMe, freeing ~11–18 GB so **128K context + Q8 KV cache** fits cleanly beside macOS. |
| **Fast decode (DFlash2 / MTP)** | Defaults to **oMLX + Splash + DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2`) for block speculative decoding, with **oMLX in-process MTP** (`--no-splash`) and **`llama-server` native MTP** (`--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.75`) as built-in alternatives. |
| **95%+ KV prefix cache hits** | `STATIC_SYSTEM_PROMPT` is **byte-stable across turns and sessions** (no dates, cwd, git status, or file lists inside the system prompt). Dynamic workspace context, git status, `CLAUDE.md`/`AGENTS.md`, verification commands, and the compact `repo_map` are injected once into the initial user context message. |
| **Adaptive reasoning effort** | `--think auto` uses `high` for task planning, plan mode, error recovery, and loop recovery; `medium` when synthesizing after 4+ reads; and `low` for quick lookups and routine follow-up tool steps. Uses Qwen4's official sampling parameters (`temp=1.0, top_p=0.95, top_k=20` for thinking; `temp=0.7, top_p=0.80, presence_penalty=1.5` for `off`). |
| **Lean, surgical context** | 11 compact tools including atomic `multi_edit`, fuzzy closest-match hints on missed edits, `repo_map`, read-only `git_inspect`, and an isolated read-only `explore` sub-loop (max 8 turns, `low` effort) so searches don't bloat your main conversation. |
| **Auto-compaction & undo** | Automatically summarizes older turns past 75% of `contextWindow` (preserving the static prefix and recent tail), and snapshots every edited/created file per turn for instant `/undo`. |

## Quickstart (MacBook Pro M4 Pro 48 GB)

Optional — put `qcode` on your `PATH` (`~/.local/bin/qcode`) with zsh completion (`~/.zfunc/_qcode`):

```sh
cd ~/src/qcode
./bin/qcode install
```

### Option A: oMLX + Splash + DFlash2 (fastest on Apple Silicon)

Preview the full plan first (makes no changes):

```sh
qcode setup --profile m4-48gb --dry-run
```

Run setup (installs `omlx` + `splash` via Homebrew, reuses existing local MLX caches in `~/.omlx/models`, `~/.lmstudio/models`, or `~/.cache/huggingface/hub` when present, merges `~/.omlx/settings.json` and `~/.omlx/model_settings.json` with `.bak` backups, and saves `~/.config/qcode/config.json`):

```sh
qcode setup --profile m4-48gb
qcode serve --daemon
qcode doctor
qcode bench
```

Pass `--no-splash` to configure oMLX's in-process MTP mode (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) instead of Splash + DFlash2.

### Option B: llama.cpp / `llama-server` (zero-Python Homebrew path)

```sh
qcode setup --backend llama --profile m4-48gb
qcode serve --daemon
```

`qcode serve` launches `llama-server` with `-c 131072 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --lazy-mode on --parallel 1 -b 2048 -ub 2048 --cache-ram 16384 --cache-reuse 256 --slot-save-path ~/.local/share/qcode/llama-cache --jinja --reasoning-format deepseek --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.75` and Qwen4 thinking-mode sampling defaults.

### Option C: LM Studio or Ollama

```sh
qcode setup --backend lmstudio --profile m4-48gb
# or
qcode setup --backend ollama --profile m4-48gb
```

Note: This repo auto-detects RAM via `sysctl hw.memsize`:
- `>= 64 GB` -> `m-64gb` (`Qwen4-35B-A3B` 6-bit)
- `36–63 GB` -> `m4-48gb` (`Qwen4-35B-A3B` 4-bit + PLE SSD offload + 128K context)
- `< 36 GB` -> `m-16gb` (`Qwen3.5-9B` 4-bit + 32K context)

### Optional: Raise macOS Metal wired memory limit

macOS defaults Metal wired memory to ~67–75% of RAM (~36 GB on 48 GB). Inspect or raise it safely (leaving 8 GB for macOS; resets on reboot):

```sh
qcode tune            # read-only report + exact sudo command
qcode tune --apply    # applies 40960 MB on a 48 GB Mac
qcode tune --reset    # restores macOS default (0)
```

## Using qcode

Start an interactive session in any repository:

```sh
cd ~/src/my-project
qcode
```

Run a single prompt non-interactively (or pipe stdin):

```sh
qcode -p "find the failing test in src/auth and fix it" --mode accept-edits
git diff | qcode -p "review this diff for bugs"
```

### Tools (11)

1. `read_file` — line-numbered reads with offset/limit, binary guard, and 12 KB cap
2. `edit_file` — exact replacement with duplicate-match line listing and fuzzy closest-match diagnostics
3. `multi_edit` — validates all edits in memory before writing atomically
4. `write_file` — creates/overwrites files with diff preview
5. `glob` — workspace file globbing (secret files filtered by default)
6. `grep` — ripgrep-backed regex search with pure-Node fallback
7. `bash` — shell execution with timeout, safe env sanitizer, and head+tail output cap
8. `repo_map` — compact git-aware file and top-level symbol map
9. `git_inspect` — read-only `status`, `diff`, `log`, and `blame`
10. `todo_write` — task checklist for multi-step work
11. `explore` — isolated serial read-only sub-loop (max 8 turns, `low` effort)

### Slash Commands

| Command | Action |
| --- | --- |
| `/help` | List all built-in slash commands |
| `/mode <mode>` | Switch permission mode: `default`, `accept-edits`, `plan`, or `yolo` |
| `/plan` | Shortcut for `/mode plan` (read-only planning) |
| `/think <effort>` | Set reasoning effort: `auto`, `off`, `low`, `medium`, `high`, or `xhigh` |
| `/fast` / `/deep` | Shortcuts for `/think low` and `/think high` |
| `/thinking` | Toggle collapsed vs full thinking trace |
| `/trust [on|off]` | Show or toggle trusting repo instructions, custom commands, and `/verify` |
| `/compact` | Summarize older turns to reclaim context |
| `/clear` | Reset conversation (keeps static system prompt for warm KV cache) |
| `/undo` | Revert all file edits from the last agent turn |
| `/diff` | Show colored unstaged `git diff` |
| `/verify` | Auto-detect and run project typecheck/lint/tests |
| `/map [subdir]` | Print compact repository map |
| `/model [id]` | Show or switch active model id |
| `/status` | Show turn metrics, cache hit %, context usage bar, undo depth, and todos |
| `/sessions` / `/resume [--any] <id>` | List or resume persisted JSONL sessions (scoped to current workspace unless `--any`) |

Custom markdown slash commands are loaded from `~/.config/qcode/commands/*.md` first (user-global always takes precedence), and from `.qcode/commands/*.md` / `.claude/commands/*.md` only when `--trust-repo` or `/trust on` is enabled (supporting `$ARGUMENTS`).

User instruction files are loaded from `~/.config/qcode/INSTRUCTIONS.md`. Repo instruction files (`CLAUDE.md`, `AGENTS.md`, `.qcode/INSTRUCTIONS.md`) are only loaded when `--trust-repo` or `/trust on` is enabled, validated to stay within the workspace root, and wrapped in `<untrusted_repo_instructions>`.

### Optional: Isolated Claude Code bridge

Run Claude Code itself against your local server without touching `~/.claude` or leaking `ANTHROPIC_API_KEY`:

```sh
qcode claude
```

`qcode claude` sets `CLAUDE_CONFIG_DIR=~/.config/qcode/claude-profile`, strips any trailing `/v1` from `ANTHROPIC_BASE_URL`, deletes cloud auth env vars, disables telemetry/non-essential calls, maps all model aliases (Opus/Sonnet/Haiku/subagent), and passes `--exclude-dynamic-system-prompt-sections` to keep prefix caching hot.

## Work-Machine Privacy & Safety

- **Loopback-only by default:** Every HTTP request (including `qcode claude` and `qcode serve`) refuses non-loopback hosts unless `--allow-remote` (or `QCODE_ALLOW_REMOTE=1`) is explicitly passed, disables HTTP redirects (`redirect: "error"`), and ensures loopback hosts bypass corporate proxy env vars via `NO_PROXY`. Local backends (`llama-server`, `omlx serve`, `ollama serve`) bind explicitly to `127.0.0.1`.
- **Workspace containment:** Paths are canonicalized with `fs.realpathSync` and chained/dangling symlink resolution (handling macOS `/var` -> `/private/var` symlinks and blocking `../`, symlink escapes, and NUL bytes). Writes to `.git/**`, `.qcode/**`, and `.claude/**` are blocked. `/undo` re-checks symlinks and workspace bounds before restoring or deleting files.
- **Secret protection:** `.env` (except `.env.example`/`.sample`/`.template`/`.dist`), `*.pem`, `*.key`, `*.p12`, `*.pfx`, `*.jks`, `*.keystore`, `*.tfvars`, `*.tfstate*`, SSH keys, `.npmrc`, `.netrc`, `.pypirc`, `.pgpass`, `.git-credentials`, `.aws/*`, `.kube/config`, `.docker/config.json`, `credentials.json`, and `*service-account*.json` are blocked case-insensitively across `read_file`, `edit_file`, `multi_edit`, `write_file`, `glob`, `grep` (including explicit file targets), `git_inspect`, `/diff`, and `repo_map` unless `--allow-secrets` is passed.
- **Safe bash, git, and approval defaults:** `bash` and `/verify` invoke `/bin/zsh -fc` (no login rc files) with a minimal allowlisted environment unless `--keep-env` is passed, bounded stream capture, and process-group termination on timeout/abort. All `git` subprocesses run with `-c core.fsmonitor=false -c core.pager=cat -c diff.external= -c core.sshCommand=false` and sanitized env. Empty Enter denies tool approvals, `[a]lways` is disabled for `bash` and medium/high-risk commands, previews validate paths and strip terminal escape sequences, and `trust_remote_code` defaults to `false` in oMLX setup.
- **Private local storage & untrusted repos:** Config, session JSONL, history, logs, and cache files are created with `0700` directories and `0600` files. Use `--no-persist` (or `QCODE_NO_PERSIST=1`) for ephemeral sessions. Repo instructions, repo slash commands, and unprompted `/verify` require `--trust-repo` or `/trust on`. Legacy XML `<tool_call>` fallback parsing is opt-in via `--xml-tool-calls`.
`qcode setup` automatically audits the target (and draft) model before downloading or modifying config, pins built-in Hugging Face repos to commit SHAs audited on 2026-12-29, and verifies `llama-server` GGUF defaults against `ggml-org/Qwen4-35B-A3B-GGUF` (with `unsloth/Qwen4-35B-A3B-GGUF` as fallback/alt and `lmstudio-community/Qwen3.5-9B-GGUF` as the `m-16gb` alt). Run the read-only audit anytime:

```sh
qcode audit-model --backend llama
qcode audit-model --backend omlx
qcode audit-model --backend ollama
qcode audit-model --backend lmstudio
```

- **Zero runtime dependencies:** Uses only Node/Bun built-ins and native `fetch`.

## Configuration & Environment

Persisted config lives at `~/.config/qcode/config.json` (override with `QCODE_HOME` or `XDG_CONFIG_HOME`). Sessions, logs, PID file, and history live at `~/.local/share/qcode/` (override with `QCODE_DATA_HOME` or `XDG_DATA_HOME`).

Environment overrides: `QCODE_BACKEND`, `QCODE_BASE_URL`, `QCODE_API_KEY`, `QCODE_MODEL`, `QCODE_FAST_MODEL`, `QCODE_PROFILE`, `QCODE_EFFORT`, `QCODE_MODE`, `QCODE_CONTEXT`, `QCODE_ANTI_LOOP`, `QCODE_ALLOW_REMOTE`, `QCODE_ALLOW_SECRETS`, `QCODE_KEEP_ENV`, `QCODE_TRUST_REPO`, `QCODE_NO_PERSIST`, `QCODE_XML_TOOL_CALLS`.

## Development

```sh
bun install
bun run typecheck
bun test
bun run build
```

Both `./bin/qcode` (prefers Bun, falls back to `node dist/cli.js`) and `node dist/cli.js` work out of the box.
