# Relay

A provider-agnostic, local-first, BYOK AI coding agent for your terminal.

Relay understands existing codebases, plans and executes engineering tasks, runs tools and tests under strict permission boundaries, renders live Markdown responses, and persists sessions locally in SQLite.

---

## Key Features

- **Provider-Agnostic & BYOK:** Supports **OpenRouter**, **Groq**, **Anthropic Claude**, **OpenAI**, **Google Gemini**, and local **Ollama** models behind a single normalized interface.
- **Interactive Onboarding & Dark Terminal UI:** Launching `relay` opens an animated dark interface with a provider selection dropdown, masked OS-keyring API key prompt, model input box, live thinking/tool spinners, and real-time Markdown streaming.
- **Readable Tool Previews & Approval Dropdown:** Inspect syntax-highlighted `write_file` code panels, unified diffs for `edit_file` / `apply_patch`, and `run_command` previews before execution. Approve via an interactive dropdown (`Allow`, `Don't Allow`, or `Tell agent explicitly` to guide Relay and continue the chat).
- **Mid-Session Model Switching (`/model`):** Switch providers, API keys, or models seamlessly mid-conversation with automatic SQLite session updates.
- **Local-First & Private:** Source files, command execution, SQLite history, and OS keyring credentials remain strictly on your local machine.
- **Robust Security & Permissions:** 4 permission modes (`plan`, `ask`, `auto-edit`, `full-auto`), path-traversal protection, lexical command risk classification, and pre-write snapshots with unified diffs.
- **Resilient Runtime & Workspace Awareness:** Automatic workspace `.venv`/`venv` priority and Windows path normalization in Git Bash, duplicate tool-call protection, provider JSON error self-correction, and a **1M (`1,000,000`)** default session token budget.
- **Extensible:** Model Context Protocol (MCP) stdio client, `.agents/skills` discovery, and configurable lifecycle hooks.

---

## Installation & Setup

### Requirements
- Python 3.11 or newer
- Git

### Install via pip (editable)
```bash
git clone <your-repo-url>
cd Relay
python -m venv .venv

# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Windows (Git Bash):   source .venv/Scripts/activate
# macOS / Linux:        source .venv/bin/activate

pip install -e ".[dev]"
```

### Build & Install Standalone Windows `.exe` (Optional)
```powershell
pip install pyinstaller
.\scripts\build_exe.ps1          # Builds dist\relay.exe (or pass -OneDir)
.\scripts\install_windows.ps1    # Installs to %LOCALAPPDATA%\Programs\Relay and adds to User PATH
```

### Verify Environment
Run diagnostics to verify Python version, OS keyring availability, Git, Ripgrep, and SQLite migrations:
```bash
relay doctor
```

---

## Quick Start

### 1. Launch Interactive Session (Recommended)
Simply run `relay` in any repository directory:
```bash
relay
```
Relay launches a guided startup flow:
1. **Provider Dropdown:** Choose from OpenRouter, Groq, Anthropic, OpenAI, Google Gemini, or Ollama using `↑`/`↓` or number keys `1–6`.
2. **API Key Box:** Paste your API key (saved securely in your OS keyring; press `Enter` on future launches to reuse your saved key, or skip for local Ollama).
3. **Model Name Box:** Enter the model ID you want to use.

You can bypass the startup flow anytime with CLI flags:
```bash
relay --provider openai --model gpt-4o
relay --debug   # Enable verbose HTTP and diagnostic logging
```

### 2. Interactive Slash Commands
Inside an interactive `relay` session:
- `/help` — Show all interactive commands
- `/model` — Switch provider, API key, or model mid-session (also supports `/model <model>`, `/model <provider>`, or `/model <provider> <model>`)
- `/diff` — Show working tree unified git diff
- `/status` — Show active provider, model, permission mode, modified files, last permission decision, background processes, and token usage
- `/trace [--json]` — Inspect the chronological execution trace (`seq`, `correlation_id`, subagent `parent_correlation_id`, retries, compactions, tool outcomes)
- `/why` — Explain why the last permission decision was allowed, prompted, or denied (including rule/policy/taint details)
- `/permissions [mode|list|revoke <id>]` — Switch permission mode (`plan`, `ask`, `auto-edit`, `full-auto`), list active scoped rules & trusted MCP servers, or revoke a rule
- `/mcp [list|enable <name>|disable <name>]` — Inspect attached MCP servers and toggle server tool schemas for the current session
- `/sessions` — List recent sessions for the current workspace
- `/export [format]` — Export the session transcript (`markdown` or `json`)
- `/clear` — Clear the terminal screen
- `/quit` — Exit the interactive session

### 3. Pre-Configure Providers via CLI
You can also configure or test providers directly from the command line:
```bash
relay provider add openrouter --model <MODEL_ID> --api-key <YOUR_KEY>
relay provider add groq --model <MODEL_ID> --api-key <YOUR_KEY>
relay provider add anthropic --model <MODEL_ID> --api-key <YOUR_KEY>
relay provider add openai --model <MODEL_ID> --api-key <YOUR_KEY>
relay provider add gemini --model <MODEL_ID> --api-key <YOUR_KEY>
relay provider add ollama --model <MODEL_ID>

relay provider list
relay provider test <provider>
```

### 4. Workspace & Non-Interactive Tasks
```bash
# Generate .relay/ and AGENTS.md template
relay init

# Autonomous single-shot execution (supports CI / headless flags)
relay ask "Find all unused imports in the codebase and remove them"
relay ask --permission-mode ask --allow "pytest *" --output-format json "Run test suite"
relay ask --output-format stream-json "Audit codebase"

# Revert the latest turn's changes for a session (also available interactively as /undo and /rewind <n>)
relay undo --session <SESSION_ID>

# Read-only analysis and planning
relay plan "Refactor session database queries"

# Inspect recorded session execution trace timeline or structured JSON
relay trace <SESSION_ID> [--json]

# Inspect configuration provenance, validate config.toml, or export JSON Schema
relay config show [--json]
relay config validate
relay config schema --out config.schema.json
```

#### Headless `relay ask` Exit Codes
- `0`: Completed successfully
- `1`: Runtime or provider error
- `2`: Stopped by safety limit (`max_iterations`, `max_tool_calls`, `task_timeout`, token limit, loop detector)
- `3`: Permission denial prevented completion (or non-TTY auto-deny without a matching `--allow` rule)
- `130`: Cancelled by user (`Ctrl+C`)

---

## Configuration & Security

Relay resolves configuration in strict precedence order:
1. CLI flags (`--provider`, `--model`, `--api-key`, `--workspace`, `--debug`)
2. Environment variables (`OPENROUTER_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `RELAY_DEFAULT_PROVIDER`, `RELAY_PERMISSION_MODE`)
3. Workspace config (`.relay/config.toml` or `relay.toml`)
4. Global user config (`~/.config/relay/config.toml`)
5. Application defaults

### Permission Modes & Interactive Approvals
- **`plan`**: Read-only exploration. No file writes or state-changing commands permitted.
- **`ask`** (Default): Read operations run automatically; file writes and shell commands show a preview and open an approval dropdown (**Allow**, **Allow for this session**, **Always allow in this workspace** when safe to persist, **Don't Allow**, or **Tell agent explicitly**). Persisted workspace rules are stored in `.relay/permissions.toml` and managed via `/permissions list` and `/permissions revoke <id>`.
- **`auto-edit`**: In-workspace file edits are allowed automatically; terminal commands and out-of-workspace access prompt for approval.
- **`full-auto`**: Opt-in autonomous workflow mode scoped to the workspace; destructive commands remain gated.

Protected paths (`deny_paths` such as `.env`, `*.pem`, `~/.ssh/**`, `~/.aws/**`) are blocked across all modes (with `.env.example`/`.env.sample`/`.env.template` readable), tool outputs redact detected credentials by default (`security.redact_tool_secrets`), and MCP server calls prompt with the server name unless explicitly trusted (`[security] trusted_mcp_servers` or `[security.mcp_servers.<name>] trusted = true`).

Default session token budget is `1,000,000` / 1M (`[agent].max_context_tokens` in config, intersected with the active model's capability window). All persisted logs (including `--debug` headers), SQLite events, `/export` transcripts, and `RecordingProvider` cassettes redact detected API keys and bearer secrets. Workspace-level hooks (`.relay/hooks.toml` or `[hooks]`) and skills (`.agents/skills/`, `.relay/skills/`) require one-time user trust confirmation stored outside the workspace (re-prompted on content change), run with secret env variables stripped, and validate skill `allowed_tools` against the active permission mode. `relay doctor` reports model capabilities, config safety warnings, `rg` presence, and actual host sandbox availability.

### On-Demand Subagent Delegation (`delegate`)

The main loop can delegate bounded subtasks to isolated specialist roles (`analyst`, `reviewer`, `tester`) with depth-1 anti-recursion, non-escalating permission ceilings, SQLite child session lineage (`parent_session_id`), parallel read-only execution (`[agent].max_parallel_subagents = 2`), bounded summaries (`[agent].subagent_summary_max_tokens = 1500`), and aggregated token reporting in `/status`. Workflow stages and delegated roles also support per-role model overrides in `[workflows.models]` (`analyst`, `implementer`, `tester`, `reviewer`, `planner`) and compact `SubagentHandoff` checkpoints.

### Long-Running Commands & Environment Fidelity

Commands run with closed stdin (`DEVNULL`) and non-interactive environment defaults (`CI=1`, `GIT_TERMINAL_PROMPT=0`, `PAGER=cat`, `PIP_NO_INPUT=1`), per-command timeouts (`[terminal].timeout_seconds = 120`, capped at `max_command_timeout_seconds = 600`), process-tree cleanup on timeout/cancel, workspace `.venv` priority with manifest missing-module hints, and session-scoped background processes via `run_command(background=true)`, `read_process_output`, and `stop_process` (listed in `/status`).

### Context, Token & Output Configuration
Relay routes compaction through `[context.compaction]` (the sole auxiliary LLM call; no background title/commit LLM calls), strips transient `<think>`/`<thinking>` blocks from prior assistant history across provider adapters, caps tool-heavy turns via `[agent].tool_turn_max_output_tokens`, and performs targeted per-path invalidation on the within-turn read cache.

```toml
[agent]
max_context_tokens = 1000000
max_turn_spend_tokens = 1500000          # 0 disables
tool_turn_max_output_tokens = 4096       # bounded by 15% context reserve
# max_output_tokens = 8192               # optional explicit override
# max_output_tokens_bump = 8192          # retry cap after finish_reason="length"

[context]
auto_retrieval = "first_iteration"       # off | first_iteration | every_iteration
discovery_max_tokens = 4000
retrieval_max_tokens = 8000
max_skills_tokens = 300

[context.elision]
enabled = true
keep_recent_messages = 8
elide_min_chars = 600
elide_batch_size = 6

[context.compaction]
soft_threshold = 0.60
hard_threshold = 0.75
min_gap_iterations = 5
max_summary_tokens = 1500
# Optional faster/cheaper compactor model:
# provider = "groq"
# model = "llama-3.1-8b-instant"

[tools.limits]
read_file_default_lines = 250
search_max_matches = 50
command_max_chars = 20000
test_max_chars = 15000
line_max_width = 400

[providers.anthropic]
prompt_caching = true
```
If `[context.compaction]` omits `provider`/`model`, Relay uses the active session provider/model, and always falls back cleanly to non-LLM truncation on compactor failure or context-length overflow.

---

## Architecture & Testing

See [Relay/ARCHITECTURE.md](ARCHITECTURE.md) for system diagrams, module contracts, SQLite schema, and security boundaries.

Run the automated test suite, Ruff linter, and deterministic harness checks with pytest:
```bash
pytest -m "not live"
ruff check --no-cache Relay scripts
relay eval run --out evals/latest.json
```
