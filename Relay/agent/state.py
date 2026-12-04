"""Agent state maintained across session execution and turns (Section 7.1 & 11.2)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from Relay.providers.base import ModelMessage


@dataclass
class AgentState:
    """Serializable runtime state of an agent session."""

    session_id: str
    workspace_root: Path
    provider_name: str
    model_name: str
    messages: List[ModelMessage] = field(default_factory=list)
    iteration_count: int = 0
    turn_count: int = 0
    prompt_tokens_used: int = 0
    completion_tokens_used: int = 0
    total_tokens_used: int = 0
    cached_tokens_used: int = 0
    subagent_prompt_tokens_used: int = 0
    subagent_completion_tokens_used: int = 0
    subagent_total_tokens_used: int = 0
    subagent_runs_count: int = 0
    context_tokens: int = 0
    turn_spend_tokens: int = 0
    changed_files: List[str] = field(default_factory=list)
    commands_run: List[str] = field(default_factory=list)
    denied_actions: List[Dict[str, str]] = field(default_factory=list)
    last_permission_decision: Optional[Dict[str, Any]] = None
    git_safety_ref: Optional[str] = None
    read_file_hashes: Dict[str, str] = field(default_factory=dict)
    todos: List[Dict[str, str]] = field(default_factory=list)
    last_compaction_iteration: Optional[int] = None
    is_cancelled: bool = False
    is_finished: bool = False
    finish_reason: Optional[str] = None
    last_error: Optional[str] = None
    tainted: bool = False
    taint_iterations_remaining: int = 0
    taint_reason: Optional[str] = None
    taint_source: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_changed_file(self, path: str) -> None:
        if path not in self.changed_files:
            self.changed_files.append(path)

    def set_taint(
        self,
        reason: str,
        source: Optional[str] = None,
        ttl_iterations: int = 5,
    ) -> None:
        """Mark the session as tainted by untrusted or suspicious tool output."""
        self.tainted = True
        self.taint_iterations_remaining = max(1, int(ttl_iterations))
        self.taint_reason = reason
        self.taint_source = source

    def decay_taint(self) -> None:
        """Decrement remaining taint iterations and clear taint once expired."""
        if not self.tainted:
            return
        self.taint_iterations_remaining -= 1
        if self.taint_iterations_remaining <= 0:
            self.clear_taint()

    def clear_taint(self) -> None:
        """Reset active taint state (e.g. on a fresh user message or TTL expiry)."""
        self.tainted = False
        self.taint_iterations_remaining = 0
        self.taint_reason = None
        self.taint_source = None

    def reset_turn_spend(self) -> None:
        self.turn_spend_tokens = 0

    def update_usage(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> None:
        self.prompt_tokens_used += prompt_tokens
        self.completion_tokens_used += completion_tokens
        self.total_tokens_used += prompt_tokens + completion_tokens
        self.cached_tokens_used += cached_tokens
        self.context_tokens = prompt_tokens
        self.turn_spend_tokens += prompt_tokens + completion_tokens

    def record_subagent_usage(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> None:
        """Aggregate subagent token spend into both subagent counters and session totals."""
        total = prompt_tokens + completion_tokens
        self.subagent_prompt_tokens_used += prompt_tokens
        self.subagent_completion_tokens_used += completion_tokens
        self.subagent_total_tokens_used += total
        self.subagent_runs_count += 1
        self.prompt_tokens_used += prompt_tokens
        self.completion_tokens_used += completion_tokens
        self.total_tokens_used += total
        self.cached_tokens_used += cached_tokens
        self.turn_spend_tokens += total

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "workspace_root": str(self.workspace_root),
            "provider_name": self.provider_name,
            "model_name": self.model_name,
            "messages": [m.model_dump() for m in self.messages],
            "iteration_count": self.iteration_count,
            "turn_count": self.turn_count,
            "prompt_tokens_used": self.prompt_tokens_used,
            "completion_tokens_used": self.completion_tokens_used,
            "total_tokens_used": self.total_tokens_used,
            "cached_tokens_used": self.cached_tokens_used,
            "subagent_prompt_tokens_used": self.subagent_prompt_tokens_used,
            "subagent_completion_tokens_used": self.subagent_completion_tokens_used,
            "subagent_total_tokens_used": self.subagent_total_tokens_used,
            "subagent_runs_count": self.subagent_runs_count,
            "context_tokens": self.context_tokens,
            "turn_spend_tokens": self.turn_spend_tokens,
            "changed_files": list(self.changed_files),
            "commands_run": list(self.commands_run),
            "denied_actions": [dict(d) for d in self.denied_actions],
            "last_permission_decision": dict(self.last_permission_decision) if self.last_permission_decision else None,
            "git_safety_ref": self.git_safety_ref,
            "todos": [dict(t) for t in self.todos],
            "last_compaction_iteration": self.last_compaction_iteration,
            "is_cancelled": self.is_cancelled,
            "is_finished": self.is_finished,
            "finish_reason": self.finish_reason,
            "last_error": self.last_error,
            "tainted": self.tainted,
            "taint_iterations_remaining": self.taint_iterations_remaining,
            "taint_reason": self.taint_reason,
            "taint_source": self.taint_source,
            "metadata": dict(self.metadata),
        }
