"""Serializable workflow state and structured subagent handoff schemas (Section 11.2 & Token Plan Phase 9)."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ReviewFinding(BaseModel):
    severity: Literal["CRITICAL", "WARNING", "SUGGESTION"]
    file: str
    line: Optional[int] = None
    title: str
    description: str


class SubagentHandoff(BaseModel):
    """Structured compact handoff passed between workflow nodes instead of full transcripts."""

    goal: str
    relevant_files: List[str] = Field(default_factory=list)
    findings: List[str] = Field(default_factory=list)
    plan: List[str] = Field(default_factory=list)
    last_failure: Optional[str] = None

    def compacted(
        self,
        max_files: int = 20,
        max_findings: int = 12,
        max_failure_chars: int = 2500,
    ) -> "SubagentHandoff":
        """Return a bounded copy suitable for prompts and SQLite checkpoints."""
        trimmed_findings = [f.strip()[:300] for f in self.findings[-max_findings:] if f and f.strip()]
        trimmed_failure = (
            self.last_failure.strip()[:max_failure_chars]
            if isinstance(self.last_failure, str) and self.last_failure.strip()
            else None
        )
        return SubagentHandoff(
            goal=self.goal.strip()[:1000],
            relevant_files=list(dict.fromkeys(self.relevant_files))[:max_files],
            findings=trimmed_findings,
            plan=[p.strip()[:240] for p in self.plan[:10] if p and p.strip()],
            last_failure=trimmed_failure,
        )

    def to_prompt(self) -> str:
        """Render the structured handoff as a concise user prompt without raw transcript replay."""
        c = self.compacted()
        sections = [f"<handoff>\nGoal: {c.goal}"]
        if c.relevant_files:
            sections.append("Relevant files: " + ", ".join(c.relevant_files))
        if c.plan:
            sections.append("Plan:\n" + "\n".join(f"- {step}" for step in c.plan))
        if c.findings:
            sections.append("Findings:\n" + "\n".join(f"- {f}" for f in c.findings))
        if c.last_failure:
            sections.append(f"Latest failure diagnosis:\n{c.last_failure}")
        sections.append("</handoff>")
        return "\n".join(sections)


class WorkflowState(BaseModel):
    """Unified serializable state object for multi-step agent workflows."""

    session_id: str
    workspace: str
    user_request: str
    workflow_id: str = "default"

    # Planning and execution steps
    plan: List[str] = Field(default_factory=list)
    current_step: int = 0
    step_descriptions: List[str] = Field(default_factory=list)

    # Context and history (kept transient in memory; checkpoints store compact handoff only)
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    relevant_files: List[str] = Field(default_factory=list)
    tool_results: List[Dict[str, Any]] = Field(default_factory=list)
    changed_files: List[str] = Field(default_factory=list)

    # Structured subagent handoff & diagnosis (Token Plan Phase 9)
    handoff: Optional[SubagentHandoff] = None
    last_failure: str = ""

    # Verification and repair
    test_results: Dict[str, Any] = Field(default_factory=dict)
    review_findings: List[Dict[str, Any]] = Field(default_factory=list)
    approval_status: Literal["pending", "approved", "rejected", "auto_approved"] = "approved"

    # Control bounds
    errors: List[str] = Field(default_factory=list)
    iteration_count: int = 0
    max_repair_count: int = 2
    repair_count: int = 0
    is_completed: bool = False
    final_summary: str = ""

    def add_error(self, err: str) -> None:
        self.errors.append(err)

    def add_changed_file(self, path: str) -> None:
        if path not in self.changed_files:
            self.changed_files.append(path)

    def add_relevant_file(self, path: str) -> None:
        if path not in self.relevant_files:
            self.relevant_files.append(path)

    def build_handoff(self, goal: Optional[str] = None, findings: Optional[List[str]] = None) -> SubagentHandoff:
        """Assemble and store a compact structured handoff for the next workflow node."""
        merged_files = list(dict.fromkeys([*self.relevant_files, *self.changed_files]))
        existing_findings = self.handoff.findings if self.handoff else []
        merged_findings = [*existing_findings, *(findings or [])]
        ho = SubagentHandoff(
            goal=goal or self.user_request,
            relevant_files=merged_files,
            findings=merged_findings,
            plan=list(self.plan),
            last_failure=self.last_failure or None,
        ).compacted()
        self.handoff = ho
        return ho

    def to_compact_checkpoint_json(self) -> str:
        """Serialize compact workflow checkpoint excluding full message/tool_result histories."""
        compact_test = dict(self.test_results)
        if isinstance(compact_test.get("output"), str) and len(compact_test["output"]) > 1500:
            compact_test["output"] = compact_test["output"][:1500] + "\n... [truncated in checkpoint]"

        compact_handoff = (
            self.handoff.compacted()
            if self.handoff is not None
            else self.build_handoff()
        )
        snapshot = self.model_copy(
            update={
                "messages": [],
                "tool_results": [],
                "relevant_files": list(dict.fromkeys(self.relevant_files))[:30],
                "changed_files": list(dict.fromkeys(self.changed_files))[:30],
                "handoff": compact_handoff,
                "last_failure": self.last_failure[:2500] if self.last_failure else "",
                "test_results": compact_test,
                "review_findings": list(self.review_findings)[:20],
                "errors": [e[:300] for e in self.errors[-10:]],
            }
        )
        return snapshot.model_dump_json()
