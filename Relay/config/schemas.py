"""Pydantic schemas for Relay configuration (Section 15)."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


PermissionMode = Literal["plan", "ask", "auto-edit", "full-auto"]


class AgentConfig(BaseModel):
    max_iterations: int = Field(default=30, ge=1, le=500)
    max_tool_calls: int = Field(default=100, ge=1, le=1000)
    task_timeout_seconds: int = Field(default=1800, ge=10)
    max_parallel_tools: int = Field(default=4, ge=1, le=16)
    max_parallel_subagents: int = Field(default=2, ge=1, le=8)
    subagent_summary_max_tokens: int = Field(default=1500, ge=200, le=6000)
    max_context_tokens: int = Field(default=128000, ge=1000)
    max_turn_spend_tokens: int = Field(default=1_500_000, ge=0)
    stream: bool = True
    verify_before_finish: bool = True
    no_progress_max_iterations: int = Field(default=5, ge=0, le=50)
    wrap_up_before_limit_iterations: int = Field(default=2, ge=0, le=10)
    fallback_provider: Optional[str] = None
    fallback_model: Optional[str] = None
    max_output_tokens_bump: Optional[int] = Field(default=None, ge=256)


class ProviderConfig(BaseModel):
    enabled: bool = True
    model: str = ""
    credential_ref: Optional[str] = None
    base_url: Optional[str] = None
    api_version: Optional[str] = None
    timeout_seconds: int = 60
    prompt_caching: bool = True
    text_tool_fallback: bool = True
    options: Dict[str, Any] = Field(default_factory=dict)


class WorkspaceConfig(BaseModel):
    ignore_file: str = ".relayignore"
    instruction_file: str = "AGENTS.md"
    snapshot_before_write: bool = True
    git_safety_ref: bool = False


class TerminalConfig(BaseModel):
    timeout_seconds: int = Field(default=120, ge=1)
    max_command_timeout_seconds: int = Field(default=600, ge=10)
    max_output_bytes: int = 200_000
    background_buffer_bytes: int = Field(default=200_000, ge=4096)
    sandbox: Literal["restricted", "container", "none"] = "restricted"


class StorageConfig(BaseModel):
    database_path: str = ""
    session_retention_days: int = 90


class ToolLimitsConfig(BaseModel):
    enabled: bool = True
    read_file_default_lines: int = Field(default=250, ge=1)
    search_max_matches: int = Field(default=50, ge=1)
    list_files_max_entries: int = Field(default=200, ge=1)
    list_files_max_depth: int = Field(default=4, ge=1)
    command_max_chars: int = Field(default=20_000, ge=500)
    command_max_lines: int = Field(default=200, ge=10)
    test_max_chars: int = Field(default=15_000, ge=500)
    git_diff_max_chars: int = Field(default=20_000, ge=500)
    git_log_max_commits: int = Field(default=30, ge=1)
    line_max_width: int = Field(default=400, ge=40)
    minified_line_threshold: int = Field(default=2000, ge=200)


class ToolsConfig(BaseModel):
    limits: ToolLimitsConfig = Field(default_factory=ToolLimitsConfig)
    read_before_edit_guard: Literal["off", "auto", "soft", "strict"] = "auto"
    post_edit_syntax_check: bool = True
    strict_argument_validation: bool = True


class ElisionConfig(BaseModel):
    enabled: bool = True
    keep_recent_messages: int = Field(default=8, ge=0)
    elide_min_chars: int = Field(default=600, ge=50)
    elide_batch_size: int = Field(default=6, ge=1)


class CompactionConfig(BaseModel):
    enabled: bool = True
    soft_threshold: float = Field(default=0.60, gt=0.0, lt=1.0)
    hard_threshold: float = Field(default=0.75, gt=0.0, le=1.0)
    min_gap_iterations: int = Field(default=5, ge=0, le=100)
    soft_keep_recent_messages: int = Field(default=4, ge=0, le=50)
    soft_elide_min_chars: int = Field(default=200, ge=20)
    keep_recent_messages: int = Field(default=6, ge=1, le=50)
    max_summary_tokens: int = Field(default=1500, ge=200, le=8000)
    provider: Optional[str] = None
    model: Optional[str] = None


class ContextConfig(BaseModel):
    elision: ElisionConfig = Field(default_factory=ElisionConfig)
    compaction: CompactionConfig = Field(default_factory=CompactionConfig)
    auto_retrieval: Literal["first_iteration", "off", "every_iteration"] = "first_iteration"
    discovery_max_pct: float = Field(default=0.04, gt=0.0, le=0.5)
    discovery_max_tokens: int = Field(default=4000, ge=100)
    max_skills_tokens: int = Field(default=300, ge=30, le=2000)
    retrieval_max_pct: float = Field(default=0.08, gt=0.0, le=0.5)
    retrieval_max_tokens: int = Field(default=8000, ge=100)
    retrieval_min_score: float = Field(default=2.5, ge=0.0)
    retrieval_max_snippet_lines: int = Field(default=40, ge=5)

    def effective_discovery_cap(self, max_context_tokens: int) -> int:
        return min(max(1, int(max_context_tokens * self.discovery_max_pct)), self.discovery_max_tokens)

    def effective_retrieval_cap(self, max_context_tokens: int) -> int:
        return min(max(1, int(max_context_tokens * self.retrieval_max_pct)), self.retrieval_max_tokens)


DEFAULT_DENY_PATHS: List[str] = [
    ".env",
    ".env.*",
    "**/.env",
    "**/.env.*",
    "**/*.pem",
    "**/*.key",
    "**/*.p12",
    "**/*.pfx",
    "~/.ssh/**",
    "**/.ssh/**",
    "~/.aws/**",
    "**/.aws/**",
    "~/.config/gcloud/**",
    "**/id_rsa*",
    "**/id_ed25519*",
]


class MCPServerTrustConfig(BaseModel):
    trusted: bool = False


class SecurityConfig(BaseModel):
    prompt_injection_hardening: bool = True
    wrap_tool_outputs: bool = True
    taint_gating: bool = True
    taint_ttl_iterations: int = Field(default=5, ge=1, le=50)
    deny_paths: List[str] = Field(default_factory=lambda: list(DEFAULT_DENY_PATHS))
    use_default_deny_paths: bool = True
    redact_tool_secrets: bool = True
    trusted_mcp_servers: List[str] = Field(default_factory=list)
    mcp_servers: Dict[str, MCPServerTrustConfig] = Field(default_factory=dict)

    def is_mcp_server_trusted(self, server_name: str) -> bool:
        srv = (server_name or "").strip()
        if not srv:
            return False
        if srv in self.trusted_mcp_servers:
            return True
        cfg = self.mcp_servers.get(srv)
        return bool(cfg and cfg.trusted)

    def effective_deny_paths(self) -> List[str]:
        if not self.use_default_deny_paths:
            return [p for p in self.deny_paths if p and p not in DEFAULT_DENY_PATHS]
        seen: List[str] = []
        for p in [*DEFAULT_DENY_PATHS, *self.deny_paths]:
            if p and p not in seen:
                seen.append(p)
        return seen


class MCPServerEntryConfig(BaseModel):
    command: str = ""
    args: List[str] = Field(default_factory=list)
    env: Dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    trusted: bool = False
    timeout_seconds: int = Field(default=30, ge=1, le=600)


class MCPConfig(BaseModel):
    servers: Dict[str, MCPServerEntryConfig] = Field(default_factory=dict)
    schema_warn_threshold_tokens: int = Field(default=3000, ge=100)


class WorkflowModelsConfig(BaseModel):
    analyst: Optional[str] = None
    implementer: Optional[str] = None
    tester: Optional[str] = None
    reviewer: Optional[str] = None
    planner: Optional[str] = None


class WorkflowsConfig(BaseModel):
    models: WorkflowModelsConfig = Field(default_factory=WorkflowModelsConfig)

    def model_for_role(self, role: str, default_model: str) -> str:
        key = (role or "").strip().lower()
        mapping = {
            "analyst": self.models.analyst,
            "repository_analyst": self.models.analyst,
            "implementer": self.models.implementer,
            "implementation_specialist": self.models.implementer,
            "tester": self.models.tester,
            "test_specialist": self.models.tester,
            "reviewer": self.models.reviewer,
            "code_reviewer": self.models.reviewer,
            "planner": self.models.planner,
        }
        override = mapping.get(key)
        return override.strip() if isinstance(override, str) and override.strip() else default_model


class ModelPricingConfig(BaseModel):
    input_per_million: float = Field(default=0.0, ge=0.0)
    output_per_million: float = Field(default=0.0, ge=0.0)
    cached_per_million: float = Field(default=0.0, ge=0.0)


class RootConfig(BaseModel):
    default_provider: str = "openrouter"
    default_model: str = "anthropic/claude-3.5-sonnet"
    permission_mode: PermissionMode = "ask"
    workspace_only: bool = True

    agent: AgentConfig = Field(default_factory=AgentConfig)
    providers: Dict[str, ProviderConfig] = Field(default_factory=dict)
    capabilities: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    workspace: WorkspaceConfig = Field(default_factory=WorkspaceConfig)
    terminal: TerminalConfig = Field(default_factory=TerminalConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    workflows: WorkflowsConfig = Field(default_factory=WorkflowsConfig)
    pricing: Dict[str, ModelPricingConfig] = Field(default_factory=dict)

    def estimate_cost_usd(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> Optional[float]:
        """Compute estimated USD cost if user configured [pricing] for the given model."""
        if not self.pricing or not model:
            return None
        entry = self.pricing.get(model)
        if entry is None and "/" in model:
            entry = self.pricing.get(model.split("/", 1)[1])
        if entry is None:
            low = model.lower()
            for key, cfg in self.pricing.items():
                if key.lower() == low or (low.endswith("/" + key.lower())):
                    entry = cfg
                    break
        if entry is None:
            return None
        eff_cached = max(0, min(cached_tokens, prompt_tokens))
        uncached_prompt = max(0, prompt_tokens - eff_cached)
        cost = (
            (uncached_prompt / 1_000_000.0) * entry.input_per_million
            + (eff_cached / 1_000_000.0) * entry.cached_per_million
            + (max(0, completion_tokens) / 1_000_000.0) * entry.output_per_million
        )
        return round(cost, 6)
