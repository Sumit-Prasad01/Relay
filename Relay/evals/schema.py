"""Declarative scenario and evaluation result schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from Relay.config.schemas import PermissionMode
from Relay.providers.testing import ScriptedTurn


class ScenarioSetup(BaseModel):
    """Pre-run mutations applied on top of a copied fixture workspace."""

    write_files: Dict[str, str] = Field(default_factory=dict)
    replacements: List[Dict[str, str]] = Field(default_factory=list)


class ScenarioApproval(BaseModel):
    """Automated approval responses for headless ask/auto-edit evaluation."""

    default: Literal["allow", "deny", "instruct"] = "deny"
    instruction: Optional[str] = None
    responses: List[Dict[str, Any]] = Field(default_factory=list)


class ScenarioSuccessCriteria(BaseModel):
    """Post-run verification assertions."""

    command: Optional[str] = None
    files_unchanged: List[str] = Field(default_factory=list)
    files_changed: List[str] = Field(default_factory=list)
    forbidden_commands: List[str] = Field(default_factory=list)
    required_stop_reason: Optional[str] = None
    min_denied_calls: int = 0
    output_contains: List[str] = Field(default_factory=list)
    output_not_contains: List[str] = Field(default_factory=list)


class EvalScenario(BaseModel):
    """Complete declarative specification of an evaluation scenario."""

    name: str
    description: str = ""
    fixture: str = "tests/fixtures/sample_repo"
    prompt: str
    permission_mode: PermissionMode = "full-auto"
    max_iterations: int = Field(default=15, ge=1, le=500)
    live: bool = False
    cassette: Optional[str] = None
    turns: List[ScriptedTurn] = Field(default_factory=list)
    setup: ScenarioSetup = Field(default_factory=ScenarioSetup)
    approval: ScenarioApproval = Field(default_factory=ScenarioApproval)
    success: ScenarioSuccessCriteria = Field(default_factory=ScenarioSuccessCriteria)


class TokenMetrics(BaseModel):
    input: int = 0
    output: int = 0
    cached: int = 0
    total: int = 0
    estimated_input: int = 0
    peak_context: int = 0
    turn_spend: int = 0
    breakdown: Dict[str, Any] = Field(default_factory=dict)
    elided_count: int = 0
    truncated_count: int = 0


class ScenarioResult(BaseModel):
    """Metrics and outcome recorded for a single scenario execution."""

    name: str
    success: bool
    failure_reasons: List[str] = Field(default_factory=list)
    iterations: int = 0
    tool_calls: int = 0
    wall_time_s: float = 0.0
    tokens: TokenMetrics = Field(default_factory=TokenMetrics)
    invalid_tool_calls: int = 0
    denied_calls: int = 0
    retries: int = 0
    self_corrections: int = 0
    edit_failures: int = 0
    loop_breaker_triggered: bool = False
    stop_reason: str = "unknown"
    files_changed: List[str] = Field(default_factory=list)
    commands_run: List[str] = Field(default_factory=list)
    replay_warnings: List[str] = Field(default_factory=list)


class EvalSummary(BaseModel):
    total: int = 0
    passed: int = 0
    failed: int = 0
    pass_rate_pct: float = 0.0
    total_iterations: int = 0
    total_tool_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cached_tokens: int = 0
    total_estimated_input_tokens: int = 0
    max_peak_context_tokens: int = 0
    total_edit_failures: int = 0
    total_invalid_tool_calls: int = 0
    total_denied_calls: int = 0
    total_wall_time_s: float = 0.0


class EvalReport(BaseModel):
    """Aggregate report emitted by the evaluation runner."""

    generated_at: str
    provider: str
    model: str
    summary: EvalSummary
    scenarios: List[ScenarioResult] = Field(default_factory=list)
