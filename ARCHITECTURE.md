# Relay Architecture & System Design Specification

Relay is a provider-agnostic, local-first autonomous AI coding agent designed to operate inside a developer's terminal. It understands codebases, plans and executes multi-step engineering tasks, runs shell commands under strict security controls, diagnoses and repairs failing tests, and persists state across sessions.

This document describes the complete system architecture, package structure, data contracts, security model, context engine, workflow graphs, and runtime execution loops of Relay.

---

## 1. High-Level Architecture Overview

Relay is structured into decoupled, independently testable layers. The core runtime is strictly provider-neutral: changing from a cloud frontier model (e.g., Anthropic Claude 3.5 Sonnet or OpenAI GPT-4o) to a high-speed inference engine (Groq) or a fully local model (Ollama) requires no changes to tools, permissions, context management, or workflow logic.

```mermaid
flowchart TD
    User(["Developer / Terminal"]) <--> CLI["CLI & Presentation Layer<br/>Relay/cli"]
    
    subgraph Core["Core Orchestration"]
        CLI --> AppCtx["App Bootstrap & Context<br/>Relay/app.py"]
        AppCtx --> Runtime["Custom Agent Runtime<br/>Relay/agent"]
        AppCtx --> Workflows["LangGraph Workflow Engine<br/>Relay/workflows"]
    end

    subgraph Providers["Provider Abstraction"]
        Runtime <--> ProviderFactory["Provider Factory & Registry<br/>Relay/providers"]
        Workflows <--> ProviderFactory
        ProviderFactory <--> OpenRouter["OpenRouter Adapter"]
        ProviderFactory <--> Groq["Groq Adapter"]
        ProviderFactory <--> Anthropic["Anthropic Adapter"]
        ProviderFactory <--> OpenAI["OpenAI Adapter"]
        ProviderFactory <--> Gemini["Google Gemini Adapter"]
        ProviderFactory <--> Ollama["Local Ollama Adapter"]
    end

    subgraph Security["Security & Execution"]
        Runtime --> PermEngine["Permission Manager & Policy<br/>Relay/security"]
        PermEngine --> ToolRegistry["Tool Registry & MCP Client<br/>Relay/tools"]
        ToolRegistry --> Sandbox["OS Sandbox Runner<br/>Windows / Linux / macOS"]
        ToolRegistry --> Snapshot["File Snapshots & Audit<br/>Relay/security/snapshots.py"]
    end

    subgraph Context["Context & Intelligence"]
        Runtime <--> ContextEngine["Context Engine & Compaction<br/>Relay/context"]
        ContextEngine --> AST["Tree-sitter AST & BM25 Ranking"]
        ContextEngine --> ProjectDisc["Project Discovery & Ignore Rules"]
        ContextEngine --> Compactor["Autonomous Compactor Agent"]
    end

    subgraph Storage["Persistence & Integrations"]
        Runtime --> StorageEngine["SQLite Storage Engine<br/>WAL Mode & Schema Migrations"]
        Workflows --> StorageEngine
        Runtime --> Integrations["Skills & Lifecycle Hooks<br/>Relay/integrations"]
    end
```

---

## 2. Package & Layer Decomposition

The codebase is organized into dedicated functional modules under `Relay/`:

| Package / Module | Responsibility | Key Classes & Functions |
| :--- | :--- | :--- |
| **`Relay.agent`** | Custom autonomous agent runtime, streaming turn loop, message conversions, safety stops, and retry policies. | `AgentRuntime`, `AgentLoop`, `AgentState`, `StopConditions`, `RetryPolicy`, `ErrorClassifier` |
| **`Relay.cli`** | Developer CLI commands, interactive onboarding wizard, dark theme UI, live Markdown & spinner animations, readable tool-call previews (`write_file`, diffs, commands), and slash commands (`/model`, `/diff`, etc.). | `app`, `commands.py`, `display.py`, `prompts.py`, `render_tool_call` |
| **`Relay.config`** | Configuration schemas, TOML loading, OS keyring secret storage, environment variable overrides. | `load_config`, `RootConfig`, `SecretManager` |
| **`Relay.context`** | Project discovery, AST parsing, BM25 symbol ranking, token budgeting, and transcript compaction. | `ProjectDiscovery`, `ContextBuilder`, `Compactor`, `IgnoreRules`, `CodeSearch` |
| **`Relay.integrations`** | Extensibility mechanisms: custom markdown skill discovery and lifecycle hook event dispatchers. | `SkillLoader`, `HookDispatcher`, `LifecycleEvent` |
| **`Relay.providers`** | Provider-agnostic adapter interfaces, message normalization, clean async teardown (`aclose`), capability registries, and vendor implementations. | `BaseProvider`, `LLMProvider`, `OpenAICompatibleProvider`, `CapabilityRegistry`, `ProviderRegistry`, `create_provider` |
| **`Relay.security`** | 4-tier permission modes, shell command risk classification, sandbox execution, approval prompts, and filesystem snapshots. | `PermissionManager`, `CommandPolicy`, `SandboxRunner`, `SnapshotManager`, `ApprovalHandler` |
| **`Relay.storage`** | Local SQLite persistence, WAL configuration, zero-dependency schema migration runner, and session/event stores. | `Database`, `SessionStore`, `EventStore`, `001_initial_schema.sql` |
| **`Relay.tools`** | Built-in file, terminal, git, search, diagnostics tools, tool registry, and MCP client integration. | `ToolRegistry`, `BaseTool`, `FileSystemTools`, `TerminalTool`, `MCPClient`, `PatchTool` |
| **`Relay.utils`** | Cross-platform utilities, unified exception hierarchy, secret-redacting logging (`WARNING` default for HTTP transports), and path sanitization. | `RelayError`, `get_platform_name`, `configure_logging`, `redact_secrets` |
| **`Relay.workflows`** | LangGraph orchestration graphs, specialist subagents (`Analyst`, `Implementer`, etc.), and checkpointing. | `GraphFactory`, `WorkflowState`, `WorkflowCheckpointer`, `SubagentFactory` |

---

## 3. Provider Abstraction & Model Interchangeability

Relay enforces strict normalization: no provider-specific SDK types, headers, or error objects leak into the agent runtime or tools.

### 3.1 Supported Providers Matrix

| Provider | Adapter Class | Transport / Base | Capabilities Supported | Authentication |
| :--- | :--- | :--- | :--- | :--- |
| **OpenRouter** | `OpenRouterProvider` | `OpenAICompatibleProvider` | Streaming, Tool Calling, Multi-provider Gateway | Bearer Token (`OPENROUTER_API_KEY`) |
| **Groq** | `GroqProvider` | `OpenAICompatibleProvider` | Ultra-fast Streaming, Parallel Tool Calling | Bearer Token (`GROQ_API_KEY`) |
| **Anthropic** | `AnthropicProvider` | Native `httpx` Messages API | Streaming, Tool Calling, System Prompt, Vision | Header `x-api-key` (`ANTHROPIC_API_KEY`) |
| **OpenAI** | `OpenAIProvider` | `OpenAICompatibleProvider` | Streaming, Parallel Tool Calls, Strict JSON | Bearer Token (`OPENAI_API_KEY`) |
| **Google Gemini** | `GeminiProvider` | `OpenAICompatibleProvider` (OpenAI-compat endpoint) | Streaming, Tool Calling, Large Context | Bearer / Key (`GEMINI_API_KEY`) |
| **Ollama** | `OllamaProvider` | Native `httpx` Local API | Local Streaming, Tool Calling, Offline Execution | None (Local `http://localhost:11434`) |

### 3.2 Universal Contract Data Model

```mermaid
classDiagram
    class ModelMessage {
        +str role
        +str content
        +List~ToolCall~ tool_calls
        +str tool_call_id
        +str name
    }
    class ToolCall {
        +str id
        +str name
        +str arguments
        +dict parsed_arguments()
    }
    class ModelRequest {
        +str model
        +List~ModelMessage~ messages
        +List~ToolDefinition~ tools
        +float temperature
        +int max_tokens
        +bool stream
    }
    class ModelResponse {
        +str content
        +List~ToolCall~ tool_calls
        +UsageInfo usage
        +str finish_reason
    }
    class ModelEvent {
        +str event_type
        +str text_delta
        +ToolCall tool_call_delta
        +UsageInfo usage
    }
    class ProviderHealth {
        +bool healthy
        +str provider
        +str message
        +List~str~ models
    }

    ModelRequest "1" *-- "many" ModelMessage
    ModelMessage "1" *-- "many" ToolCall
    ModelResponse "1" *-- "many" ToolCall
```

### 3.3 Provider Request/Response & Clean Teardown Flow

```mermaid
sequenceDiagram
    autonumber
    participant Runtime as Agent Runtime
    participant Adapter as Provider Adapter (e.g. GeminiProvider)
    participant API as External Provider API (HTTP/SSE)

    Runtime->>Adapter: stream(ModelRequest)
    Adapter->>Adapter: _convert_messages(ModelRequest -> Vendor JSON Payload)
    Adapter->>API: POST /chat/completions (stream=true)
    loop SSE Stream Processing
        API-->>Adapter: SSE Chunk (raw JSON)
        Adapter->>Adapter: Parse Vendor Delta -> ModelEvent(text_delta / tool_call_delta)
        Adapter-->>Runtime: Yield ModelEvent
    end
    API-->>Adapter: Final Frame (usage & finish_reason)
    Adapter-->>Runtime: Yield ModelEvent(event_type="completion", usage=UsageInfo)
    Runtime->>Adapter: aclose() (inside finally before event loop closes)
    Adapter->>Adapter: Close HTTP connection pool & settle Windows Proactor transports
```

### 3.4 Interactive Terminal UI & Session Lifecycle (`Relay/cli`)

Running `relay` in an interactive TTY executes an explicit onboarding and mid-session switching workflow built on `prompt_toolkit` and `Rich`:

```mermaid
flowchart LR
    Start(["relay CLI launch"]) --> Banner["Animated Dark Banner<br/>Rich Live Reveal"]
    Banner --> Flags{"CLI --provider flag<br/>or resume?"}
    Flags -- No --> Dropdown["Provider Dropdown<br/>openrouter / groq / anthropic / openai / gemini / ollama"]
    Dropdown --> KeyBox["Masked API Key Box<br/>Keyring Lookup & Save"]
    KeyBox --> ModelBox["Model Name Input Box<br/>Empty Default, No Demo Names"]
    Flags -- Yes --> Init
    ModelBox --> Init["pulse_status Spinner &<br/>Session Card"]
    Init --> REPL["Dark REPL Loop<br/>relay prompt + Bottom Toolbar"]
    REPL -- "/model" --> Dropdown
    REPL -- "User Prompt" --> Stream["Live Markdown Renderer +<br/>Thinking & Tool Spinners"]
    Stream --> REPL
```

---

## 4. Custom Agent Runtime & Turn Lifecycle

The agent runtime in `Relay/agent` executes an autonomous loop cycling between model inference and tool resolution until completion criteria are met.

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> LoadingContext: User Prompt Received
    LoadingContext --> ModelGeneration: Context Assembled & Budgeted
    
    state ModelGeneration {
        [*] --> StreamingTokens
        StreamingTokens --> AccumulatingToolCalls: Tool Call Tokens Detected
        AccumulatingToolCalls --> ModelComplete: Finish Reason Received
    }

    ModelGeneration --> CheckingStopConditions: Model Completed Turn
    
    state CheckingStopConditions {
        [*] --> ValidateLimits
        ValidateLimits --> StopHalt: Max Iterations / Token Budget Exceeded
        ValidateLimits --> DispatchTools: Has Tool Calls
        ValidateLimits --> StopHalt: No Tool Calls (Finished)
    }

    CheckingStopConditions --> ExecutingTools: DispatchTools
    CheckingStopConditions --> TurnCompleted: StopHalt

    state ExecutingTools {
        [*] --> RenderPreview
        RenderPreview --> SecurityEvaluation: Parsed Strictly via parse_arguments_strict
        SecurityEvaluation --> UserApprovalGate: Policy Requires Approval
        SecurityEvaluation --> SandboxExecution: Policy Pre-approved
        UserApprovalGate --> SandboxExecution: Allow
        UserApprovalGate --> RejectionOutput: Don't Allow
        UserApprovalGate --> GuidanceOutput: Tell agent explicitly
        SandboxExecution --> RecordResult: Tool Returns Output
        RejectionOutput --> RecordResult: Return Denial Error
        GuidanceOutput --> RecordResult: Inject User Guidance & Continue
    }

    ExecutingTools --> ModelGeneration: Tool Results Appended to Messages
    TurnCompleted --> PersistingState: Save Session & Messages to SQLite
    PersistingState --> Idle: Ready for Next User Input
```

### 4.1 Safety Stop Conditions & Resource Guards

The runtime enforces deterministic guardrails configured via `StopConditionEvaluator`:
1. **Iteration Limit**: Caps execution at `max_iterations` (default: `30`) to prevent infinite reasoning loops.
2. **Tool Call Limit**: Restricts cumulative tool calls per user turn (`max_tool_calls`, default: `100`).
3. **Timeout Limit**: Wall-clock timeout (`task_timeout_seconds`, default: `1800` seconds) terminating unresponsive operations.
4. **Token Budget Limit**: Monitors prompt and completion tokens against `min(max_context_tokens, model.max_context_tokens)` (default session limit: **`1,000,000`** / 1M tokens).
5. **Repetitive Tool-Loop Breaker, Parallel Read Batching & Read Cache**: Deduplicates identical batch calls, executes independent read-only tool batches concurrently via `asyncio.gather` (bounded by `max_parallel_tools`, preserving exact call order while keeping approvals/mutations sequential), caches unchanged read-only calls per turn with targeted path invalidation on `write_file`/`edit_file`/`multi_edit`/`apply_patch` and full invalidation after non-read-only `run_command`/`run_tests`, caps tool-turn `max_output_tokens` at `min(15% window reserve, agent.tool_turn_max_output_tokens, model.max_output_tokens)` unless overridden or bumped on `finish_reason="length"`, and halts cleanly (`repetitive_tool_loop`) after 2 consecutive all-duplicate iterations.
6. **Cancellation Signal**: `asyncio.Event` / `KeyboardInterrupt` enabling safe cancellation (`state.is_cancelled`).

### 4.2 Error Classification, Validation & Self-Correction

The `ErrorClassifier` and `AgentLoop` handle runtime failures cleanly:
- **Rate Limit (`429`) / Server Overload (`503`, `529`) & Stream Drops**: `RetryPolicy` enforces exponential backoff, honors HTTP `Retry-After` headers, discards any partially streamed `tool_call_delta` buffer before retry, and optionally fails over to `[agent] fallback_provider`/`fallback_model`.
- **Provider Tool-Use Failures (`tool_use_failed`, `not in request.tools`) & Length Cutoffs**: Bounded self-correction (up to `3` attempts) replaces active correction prompts cleanly; `finish_reason="length"` with incomplete tool JSON is never executed and prompts smaller targeted edits (with optional `max_output_tokens_bump`).
- **Malformed Local Tool JSON (`parse_arguments_strict` / `parse_arguments_with_repair`)**: Attempts one conservative non-semantic repair (`json_repair.py`: code fences, raw newlines, trailing commas, unmatched closed brackets) before failing; logs `json_repaired` events and never invents truncated file bodies.
- **Capability-Driven Context Limit & Text-Tool Fallback**: `AgentLoop` bounds compaction and stop limits by `min(max_context_tokens, model.max_context_tokens)` via `capabilities.toml` + user `[capabilities]` overrides, while models marked `tool_calling = false` automatically run fenced `tool_call` protocol translation inside the adapter layer.
- **Test-and-Repair Bounds**: `TestAndRepairWorkflow` defaults to `max_repair_count = 2` and passes only the latest failure output reduced via `reduce_test_output`.
- **Context Length Exceeded**: Triggers `Compactor` / `ContextBuilder.fit_messages` trimming while preserving `assistant.tool_calls` ↔ `tool` message pairing.
- **Authentication Failure (`401`, `403`)**: Non-retryable; immediately surfaces clear instructions to re-enter credentials (`relay provider add <name>` or `/model`).

---

## 5. Advanced Workflows & LangGraph Integration

For multi-stage or high-complexity software engineering tasks, Relay pairs the custom runtime with structured **LangGraph** workflow graphs (`Relay/workflows`).

### 5.1 Specialist Subagents

Relay provides specialized subagents with strictly bounded tool permissions:

| Subagent | Role | Permitted Tools | Forbidden Actions |
| :--- | :--- | :--- | :--- |
| **Analyst** | Architecture analysis & call-tree inspection | `read_file`, `list_directory`, `search_code`, `find_files` | No file modifications, no shell execution |
| **Implementer**| Code changes & feature creation | `read_file`, `write_file`, `edit_file`, `apply_patch`, `search_code` | No destructive commands, no git push |
| **Tester** | Test authoring & execution | `read_file`, `write_file`, `run_tests`, `get_diagnostics` | No arbitrary terminal execution |
| **Reviewer** | Diff verification & vulnerability scan | `read_file`, `search_code`, `git_diff` | Read-only; cannot alter workspace files |

### 5.2 Workflow Graphs

```mermaid
flowchart TD
    subgraph PlanExec["Plan and Execute Workflow"]
        P1["User Goal"] --> P2["Planner Subagent"]
        P2 --> P3{"Review Plan"}
        P3 -- "Approved" --> P4["Execution Subagent"]
        P4 --> P5{"Verification"}
        P5 -- "Pass" --> P6["Completed"]
        P5 -- "Fail" --> P2
    end

    subgraph TestRepair["Test and Repair Workflow"]
        T1["Test Failure Detected"] --> T2["Tester: Diagnose Failure"]
        T2 --> T3["Implementer: Targeted Patch"]
        T3 --> T4["Tester: Run Tests"]
        T4 -- "Pass" --> T5["Verified Fix"]
        T4 -- "Fail and retries remain" --> T2
        T4 -- "Fail and max retries reached" --> T6["Halt & Escalate to User"]
    end
```

### 5.3 Checkpointing & Compact Handoff Discipline

Every workflow node transition writes a compact checkpoint to the `workflow_runs` table (`WorkflowState.to_compact_checkpoint_json()`):
- **Structured Subagent Handoffs**: Subagent nodes receive a fresh history seeded with a compact `SubagentHandoff` (`goal`, `relevant_files`, `findings`, `plan`, `last_failure`) rather than full prior-node transcripts, sharing `ContextBuilder` Phase 3 elision and Phase 2 tool truncation. In `TestAndRepairWorkflow`, failure diagnosis is persisted as structured `last_failure` before invoking the implementer.
- **Bounded Checkpoints & Model Overrides**: SQLite checkpoints strip transient `messages`/`tool_results` lists to stay bounded across retries. Role-specific models can be overridden in config via `[workflows.models]` (`analyst`, `implementer`, `tester`, `reviewer`, `planner`).
- **Side-Effect Detection**: Prevents accidental re-execution of side-effecting operations (file edits or commands) when resuming a run.

### 5.4 On-Demand Subagent Delegation (`delegate`)

From the main `AgentLoop`, Relay can invoke `delegate(role, task, context?, max_iterations?)` for bounded subtasks (`analyst`, `reviewer`, `tester`):
- **Isolated Child Execution**: Each delegation creates a SQLite child session (`parent_session_id`, `correlation_id`, `role`), scoped `ToolRegistry`, and fresh `AgentLoop` (`delegation_depth=1`) so intermediate exploration reads never bloat parent history. Only a single summary bounded by `agent.subagent_summary_max_tokens` (`1,500` default) returns to the parent.
- **Permission Ceiling & Anti-Recursion**: Child permissions inherit deny rules/paths/MCP trust and never exceed the parent mode; nested delegation (`depth >= 2`) is blocked and `delegate` is stripped from child tool schemas.
- **Parallel Read-Only Batching & Accounting**: Multiple read-only delegations (`analyst`/`reviewer`) in one response run concurrently via `asyncio.Semaphore(agent.max_parallel_subagents)` (`2` default), while `tester` runs serially. Child token spend aggregates into `AgentState` and `/status`.

---

## 6. Security Architecture & Sandbox Boundary

Security in Relay is governed by the `PermissionManager`, which evaluates every operation against workspace boundaries and command risk profiles.

```mermaid
flowchart TD
    ToolCall["Model Tool Call Request"] --> ModeCheck{"Active Permission Mode"}

    ModeCheck -- "plan" --> PlanGate{"Is Tool Read-Only?"}
    PlanGate -- "Yes" --> AllowExec["Allow Execution"]
    PlanGate -- "No" --> BlockPlan["Block: Plan mode permits reads only"]

    ModeCheck -- "ask" --> AskGate{"Risk Classification"}
    AskGate -- "Read-Only" --> AllowExec
    AskGate -- "Mutation / Network / Destructive / Unknown" --> PromptUser["Approval Dropdown:<br/>Allow / Don't Allow / Tell agent explicitly"]
    PromptUser -- "Allow" --> AllowExec
    PromptUser -- "Don't Allow" --> BlockAsk["Return User Denial (user_denied)"]
    PromptUser -- "Tell agent explicitly" --> InstructAgent["Capture Guidance Input Box &<br/>Redirect Agent (user_instructed)"]

    ModeCheck -- "auto-edit" --> AutoGate{"Is In-Workspace Edit?"}
    AutoGate -- "Yes" --> AllowExec
    AutoGate -- "Terminal / Network / Destructive" --> PromptUser

    ModeCheck -- "full-auto" --> FullGate{"Is Destructive or Credential?"}
    FullGate -- "Destructive / Credential Sensitive" --> PromptUser
    FullGate -- "Standard Development Action" --> AllowExec

    AllowExec --> Sandbox["OS Sandbox Execution Boundary"]
    Sandbox --> Snapshot["Record Filesystem Snapshot Hash"]
```

### 6.1 Four-Tier Permission Modes

1. **`plan` (Inspection Only)**: Read-only operations allowed (`read_file`, `search_code`, `list_directory`, `git_status`). Any mutation attempt is immediately blocked.
2. **`ask` (Default)**: Safe inspection runs automatically; file modifications and terminal commands require user interactive confirmation.
3. **`auto-edit` (Autonomous Coding)**: Files within the workspace boundary can be edited or written without prompting; external access, package installation, network calls, and destructive operations still require confirmation.
4. **`full-auto` (Opt-in Unattended)**: Executes non-destructive coding and test workflows without prompt; highly destructive commands (`rm -rf`, disk writes, credential access) remain gated.

### 6.2 Command Risk Classification (`CommandPolicy`)

The `CommandPolicy` engine classifies shell commands using lexical parsing rather than simplistic substring matching:
- **Read-Only**: `ls`, `dir`, `cat`, `head`, `tail`, `grep`, `rg`, `git status`, `git diff`, `git log`.
- **Workspace Mutation**: `pytest`, `python -m pytest`, code formatters (`black`, `ruff`, `prettier`).
- **Network Operations**: `curl`, `wget`, `npm install`, `pip install`, `git fetch`.
- **Destructive**: `rm`, `del`, `format`, `dropdb`, `git reset --hard`, `git push --force`.
- **Privileged**: `sudo`, `chmod`, `chown`, `systemctl`, `reg`.

### 6.3 Platform-Native Sandbox Runners & Background Processes

| OS | Sandbox Isolation Mechanism | Default Boundaries |
| :--- | :--- | :--- |
| **Windows** | Git Bash / PowerShell + Process Trees + Workspace `.venv` Priority | Normalizes Windows backslash paths to forward slashes for Git Bash (`normalize_windows_paths_for_bash`), prioritizes workspace `.venv/Scripts`, closes stdin (`DEVNULL`) with non-interactive env defaults, kills child process trees via `taskkill /F /T`. |
| **Linux** | Bubblewrap (`bwrap`) / Process Groups + Workspace `.venv` Priority | New session process groups (`start_new_session=True`), `SIGTERM`/`SIGKILL` tree cleanup on timeout or cancel, closed stdin (`DEVNULL`), non-interactive env defaults. |
| **macOS** | Seatbelt Profiles / Process Groups + Workspace `.venv` Priority | New session process groups (`start_new_session=True`), `SIGTERM`/`SIGKILL` tree cleanup on timeout or cancel, closed stdin (`DEVNULL`), non-interactive env defaults. |

- **Long-Running & Background Commands**: `run_command(timeout?)` clamps per-command timeouts (`120s` default, `600s` max cap), kills timed-out trees and returns partial output + hints. `run_command(background=true)` starts session-managed processes via `BackgroundProcessManager` with capped `200 KB` ring buffers (`read_process_output`, `stop_process`) that inherit the underlying command's permission class and terminate automatically on cancellation or session exit.

### 6.4 Scoped Approvals, Deny Rules & Secret Redaction

- **Approval Scopes**: Interactive prompts offer **Allow for this session** and **Always allow in this workspace** (persisted to `.relay/permissions.toml`) using structural tool/command signatures (`PermissionManager.derive_rule_signature`). Rules record a `baseline_risk` ceiling so flag/compound risk escalations (e.g., `find src` vs `find src -delete`, `sed -n` vs `sed -i`, `pytest` vs `pytest && curl`) re-trigger approval, and `DESTRUCTIVE` / `PRIVILEGED` commands or protected paths cannot be persisted.
- **Explicit Deny Paths & Symlink Safety**: `SecurityConfig.deny_paths` blocks sensitive paths (`.env`, `.env.*`, `**/*.pem`, `~/.ssh/**`, `~/.aws/**`, excluding `.env.example`/`.env.sample`/`.env.template`) across all modes including `full-auto`, resolving symlinks in both `PermissionManager`, `read_file`, and `search_code`.
- **Tool Output Redaction**: `SecurityConfig.redact_tool_secrets` passes tool outputs and file search results through `redact_secrets` before persistence or model exposure.

---

## 7. Context Engineering & Compaction Engine

Relay avoids indiscriminate context dumping by combining on-demand discovery, BM25 symbol ranking, and autonomous transcript compaction.

```mermaid
flowchart TD
    subgraph ContextAssembly["Context Assembly"]
        Discovery["Project Discovery: Manifests, Frameworks, AGENTS.md"] --> BudgetManager["Token Budget Allocator"]
        Search["Code Search & Tree-sitter AST"] --> Ranker["BM25 Lexical & Symbol Ranker"]
        Ranker --> BudgetManager
        BudgetManager --> FinalPrompt["Assembled System & User Context"]
    end

    subgraph DynamicCompaction["Dynamic Compaction"]
        FinalPrompt --> CheckPressure{"Prompt > 85% Model Context Window?"}
        CheckPressure -- "No" --> PassToModel["Dispatch to Model Adapter"]
        CheckPressure -- "Yes" --> CompactorAgent["Autonomous Compactor Agent"]
        CompactorAgent --> Extract["Extract Goal, Decisions, File Diffs, State"]
        Extract --> SummaryBlock["Generate Structured Handoff Note"]
        SummaryBlock --> Truncate["Preserve System + Summary + Recent Tail"]
        Truncate --> PassToModel
    end
```

### 7.1 Dynamic Token Budgeting

For any model, Relay dynamically calculates token allocations using explicit **caps** (minimum of percentage and absolute token limit):
- **System Instructions & Tool Definitions**: Fixed baseline (~2,500 tokens).
- **Project Discovery & `AGENTS.md`**: Capped at `min(4% of window, 4,000 tokens)` (configurable via `[context] discovery_max_pct` / `discovery_max_tokens`); oversized `AGENTS.md` files are truncated cleanly with a note.
- **Retrieved Code Snippets**: Capped at `min(8% of window, 8,000 tokens)` (configurable via `[context] retrieval_max_pct` / `retrieval_max_tokens`), quality-gated by minimum relevance score (`retrieval_min_score`), range-deduplicated, AST-summarized for large matches, and injected only on the **first iteration** of each user prompt (`auto_retrieval = "first_iteration"`).
- **Conversation Transcript**: Managed with two-tier thresholds based on latest `context_tokens`: **60%** soft threshold triggers aggressive non-LLM elision, and **75%** hard threshold triggers structured compaction (enforcing `min_gap_iterations = 5` and bounded middle-segment input, with optional `[context.compaction]` dedicated provider/model and pairing-safe non-LLM fallback).
- **Completion Output Reserve**: Preserves up to 15% of the model's context window as a ceiling while capping normal tool-turn requests via `agent.tool_turn_max_output_tokens` (`4,096` default) and compaction summaries via `context.compaction.max_summary_tokens` (`1,500` default). Relay makes no extra auxiliary LLM calls (such as title or commit generation).

### 7.2 Structured Compaction Handoff

When compaction triggers, prior summaries are folded (never nested) alongside the middle transcript into a standardized schema persisted to SQLite events so `/sessions` resume restores `[system, summary, trailing messages]` without replaying full history while `/export` retains the full transcript:
```markdown
<summary>
## Goal
[Original user request and acceptance criteria]

## What Happened
[Architectural decisions, hypotheses tested, failed approaches eliminated]

## Files Modified
[Full list of paths created, edited, or deleted]

## Current State
[Passing tests, broken components, current error diagnostics]

## Next Step
[Immediate next action required to complete the task]
</summary>
```

---

## 8. Tool Architecture & Model Context Protocol (MCP)

### 8.1 Built-in Tool Suite

Relay includes 15 first-party engineering tools registered in `create_default_registry()`:

| Category | Tool Name | Description | Terminal Preview & Security Check |
| :--- | :--- | :--- | :--- |
| **Filesystem** | `list_files` | Lists files and directories honoring ignore rules. | Compact header; path traversal blocked. |
| | `read_file` | Reads file content with optional `offset` and `limit` line bounds. | Compact header; path must reside within workspace. |
| | `write_file` | Creates or overwrites files with pre-write snapshots. | Syntax-highlighted `WRITE FILE` preview; mode gate. |
| **Patch** | `edit_file` | Performs exact string replacements (`allow_multi_edit` optional). | Unified diff `EDIT FILE` preview; unique match guard. |
| | `apply_patch` | Atomically applies unified diff hunks and rejects line-number prefixes. | Unified diff `APPLY PATCH` preview; workspace & snapshot gate. |
| **Search** | `search_code` | Ripgrep/fallback regex and `file_glob` search across codebase. | Compact header; honors `.gitignore` and `.relayignore`. |
| **Terminal** | `run_command` | Executes shell commands inside `SandboxRunner`. | Highlighted `RUN COMMAND` panel; evaluated by `CommandPolicy`. |
| **Testing** | `run_tests` | Auto-discovers or runs project test commands. | Highlighted `RUN TESTS` panel; workspace `.venv` prioritized. |
| **Git** | `git_status` | Returns working tree status (`git status --short`). | Read-only header; bounded output. |
| | `git_diff` | Computes unified git diffs against index/HEAD. | Read-only header; bounded output. |
| | `git_log` | Shows recent commits (`--oneline`). | Read-only header. |
| | `git_branch` | Creates or switches git branches. | Gated by `PermissionManager`. |
| | `git_commit` | Commits staged/modified changes. | Gated by `PermissionManager`. |
| **Diagnostics**| `diagnose_project` | Detects languages, manifests, test/lint commands, and `AGENTS.md`. | Read-only header. |
| | `get_environment` | Reports OS, platform, Python version, and CPU architecture. | Read-only header. |

### 8.2 Model Context Protocol (MCP) Client Integration

Relay acts as an MCP host via `Relay/tools/mcp`:
- **Stdio Transport**: Connects to external MCP servers running as child processes.
- **Dynamic Namespacing**: Discovered tools are namespaced (`mcp__<server_name>__<tool_name>`) to avoid collisions with built-in tools.
- **Per-Server MCP Trust & Gating**: All `mcp__<server>__<tool>` calls default to `ASK` across every permission mode (`ask`, `auto-edit`, `full-auto`) unless explicitly trusted via `trusted_mcp_servers` or `[security.mcp_servers.<name>] trusted = true`. Even trusted MCP outputs are wrapped as untrusted for session taint tracking and audited through `PermissionManager`.
- **Permission & Role-Scoped Exposure**: `ToolRegistry.get_schemas()` omits non-read-only tools in `plan` mode, honors subagent `allowed_tools`, supports per-session `[mcp.servers.<name>] enabled` / `/mcp enable|disable <name>` toggles, and warns under `--debug` when exposed MCP schemas exceed `mcp.schema_warn_threshold_tokens` (`3,000` default).
- **Metadata-Only Skills Injection & Workspace Extension Trust**: `SkillManager` (`SkillLoader`) injects only skill names and one-line descriptions into `<skills>` (bounded by `context.max_skills_tokens`), validates YAML frontmatter and rejects skills whose `allowed_tools` exceed the active permission mode, and pairs with `HookDispatcher` (`session_start`, `user_prompt_submit`, `pre_tool_use`, `post_tool_use`, `permission_request`, `pre_compact`, `stop`) under a user-level `TrustStore` (`trusted_extensions.json` outside the repo, keyed by workspace path + SHA-256). Trusted hooks run with secret environment variables stripped, bounded `16 KB` I/O, process-tree timeout cleanup, and untrusted output tainting.
- **Adapter Reasoning Hygiene**: Both `OpenAICompatibleProvider` and `AnthropicProvider` omit transient reasoning/thinking blocks and strip `<think>`/`<thinking>` tags (`strip_reasoning_blocks`) from prior assistant turns before resending history, preserving tool calls cleanly.

---

## 9. Persistence & Storage Architecture

Relay uses a local, zero-dependency SQLite database stored in `.relay/relay.db` (or user cache dir).

### 9.1 Entity-Relationship Model

```mermaid
erDiagram
    sessions ||--o{ messages : contains
    sessions ||--o{ tool_calls : records
    sessions ||--o{ file_changes : tracks
    sessions ||--o{ approvals : logs
    sessions ||--o{ workflow_runs : checkpoints
    tool_calls ||--o| tool_results : generates

    sessions {
        string id PK
        string workspace
        string provider
        string model
        string title
        string created_at
        string updated_at
        string status
    }

    messages {
        string id PK
        string session_id FK
        integer sequence
        string role
        string content
        string raw_payload
        string created_at
    }

    tool_calls {
        string id PK
        string session_id FK
        string call_id
        string tool_name
        string arguments
        string status
        integer duration_ms
        string created_at
    }

    tool_results {
        string id PK
        string call_id FK
        string output
        integer exit_code
        string redaction_metadata
        string created_at
    }

    file_changes {
        string id PK
        string session_id FK
        string path
        string before_hash
        string after_hash
        string diff
        string created_at
    }

    approvals {
        string id PK
        string session_id FK
        string action
        string risk
        string decision
        string reason
        string user_scope
        string created_at
    }

    workflow_runs {
        string id PK
        string session_id FK
        string graph_id
        string status
        string checkpoint_ref
        string created_at
        string updated_at
    }

    events {
        string id PK
        string session_id
        string correlation_id
        string parent_correlation_id
        integer seq
        string event_type
        string payload
        string created_at
    }
```

---

## 10. End-to-End Interaction Trace

```mermaid
sequenceDiagram
    autonumber
    actor User as Developer
    participant CLI as CLI App (app.py)
    participant Runtime as Agent Runtime (runtime.py)
    participant Context as Context Builder (builder.py)
    participant Provider as Provider Adapter (e.g. GroqProvider)
    participant Perm as Permission Engine (permissions.py)
    participant Tools as Tool Execution (tools/registry.py)
    participant DB as SQLite Storage (database.py)

    User->>CLI: relay ask "Fix division by zero in calculator.py"
    CLI->>Runtime: run_task(prompt, workspace)
    Runtime->>DB: create_session(id, workspace, provider, model)
    Runtime->>Context: assemble_context(prompt)
    Context-->>Runtime: Assembled ModelRequest with System & Manifests
    
    loop Turn Resolution Cycle
        Runtime->>Provider: stream(ModelRequest)
        Provider-->>Runtime: Stream ModelEvents (Text & Tool Calls)
        alt Emitted Text Delta
            Runtime-->>CLI: Buffer & render via Rich Live Markdown
        else Emitted Tool Call (e.g. write_file or edit_file)
            Runtime-->>CLI: Emit tool_call_requested -> Render syntax-highlighted preview
            Runtime->>Perm: evaluate_tool(tool_call, mode="ask")
            alt Requires User Approval
                Perm->>CLI: Open 3-choice dropdown (Allow / Don't Allow / Tell agent)
                User-->>CLI: Choose Allow, Don't Allow, or Tell agent guidance
                CLI-->>Perm: Return ApprovalResult
            end
            Perm->>Tools: Execute if Allow (else return user_denied or user_instructed)
            Tools->>Tools: Execute inside Sandbox with workspace .venv priority
            Tools-->>Runtime: Structured ToolResult
            Runtime->>DB: record_tool_call & record_file_change
            Runtime->>Runtime: Append ToolResult to message history & continue loop
        else Finished (finish_reason="stop")
            Runtime->>CLI: Flush final rendered Markdown & summary
        end
    end

    Runtime->>Provider: aclose() (graceful HTTP client shutdown)
    Runtime->>DB: update_session / persist event log
    Runtime-->>CLI: Task completed (unified diff available)
    CLI-->>User: Display modified files and token usage bar
```

---

## 11. Architectural Decision Matrix

| Decision Area | Selected Approach | Alternatives Considered | Rational Architecture Trade-off |
| :--- | :--- | :--- | :--- |
| **Agent Runtime** | Custom Python Async Turn Loop | Heavy agent frameworks (CrewAI, AutoGen) | Total transparency over message serialization, zero unwanted abstractions, direct control over stop conditions and streaming. |
| **Workflow Engine**| LangGraph | Custom DAG runner | Standardized checkpointing, cyclic multi-agent graph flows, and robust state serialization. |
| **Persistence** | SQLite with WAL Mode | Flat JSONL files / Postgres | ACID compliance, zero external server dependencies, immediate indexed query performance, foreign key integrity, turn-level `/undo`, `/rewind`, and crash-safe resume (`validate_and_repair_history`). |
| **Secret Storage** | OS Keyring (`keyring` lib) | Plaintext `.env` files | High security standard across Windows Credential Locker, macOS Keychain, and Linux SecretService. |
| **Snapshots & Undo** | Content-addressed `.relay/snapshots/` blobs + `file_changes` | In-memory only diffs | Byte-for-byte CRLF/LF rollback, newly-created file deletion on undo, conflict detection via `after_hash`, optional `refs/relay/<session>/start` git safety ref. |
| **Observability & Hygiene** | Structured `events` (`correlation_id`, `parent_correlation_id`, `seq`), `/trace`, `/why`, `redact_secrets_recursive` | Ad-hoc logs without trace correlation | Deterministic turn/subagent causality reconstruction (`relay trace <id> [--json]`), explainable permissions, and uniform redaction across logs, events, `/export`, and cassettes. |
| **Local Quality Gates** | AST vendor-leakage check (`agent`/`tools`/`context`/`security`), SQLite migration equivalence check, Ruff lint, deterministic eval/token benchmarks | Manual ad-hoc checks | Prevents vendor SDK leakage into core layers, migration drift across releases, and harness regressions without external CI dependencies. |
| **Headless / CI Mode** | `relay ask --output-format json\|stream-json` + `--allow`/`--deny` | TTY-only prompts | Non-TTY auto-denies unapproved actions without hanging; deterministic exit codes (`0`, `1`, `2`, `3`, `130`). |
| **Context Retrieval**| Tree-sitter AST + BM25 | External Vector DB (Chroma, Pinecone) | Lightweight, instantaneous startup, zero API embedding costs, exact symbol matches for codebases. |
| **Tool Execution** | In-process Registry + OS Sandbox | Container-only (Docker) | Instant execution without Docker overhead, while providing container modes when explicitly requested. |

---

## 12. Cross-Platform Boundary Matrix

| Capability | Windows (Win32) | macOS (Darwin) | Linux (GNU/Linux) |
| :--- | :--- | :--- | :--- |
| **Shell Runner** | PowerShell / `cmd.exe` / Git Bash | `/bin/zsh` or `/bin/bash` | `/bin/bash` or `/bin/sh` |
| **Process Tree Cleanup** | `taskkill /F /T /PID` | `os.killpg(pgid, SIGKILL)` | `os.killpg(pgid, SIGKILL)` |
| **Sandbox Isolation** | VirtualEnv PATH + Subprocess Quotas | Seatbelt (`sandbox-exec`) | Bubblewrap (`bwrap`) Namespaces |
| **Secure Keyring** | Windows Credential Manager | macOS Keychain | SecretService / DBus Keyring |
| **Path Handling** | Windows Long Paths (`\\?\`) & Normalized forward slashes | POSIX standard | POSIX standard |
