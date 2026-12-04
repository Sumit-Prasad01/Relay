"""Specialist subagents with bounded scopes and non-escalating permissions (Section 11.4)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from Relay.agent.messages import assistant_message, tool_result_message, user_message
from Relay.config.schemas import ContextConfig, ElisionConfig
from Relay.context.builder import ContextBuilder
from Relay.context.elision import ElisionState
from Relay.context.tokenizer import TokenEstimator
from Relay.providers.base import LLMProvider, ModelMessage, ModelRequest
from Relay.security.permissions import PermissionManager
from Relay.tools.output_limits import truncate_middle
from Relay.tools.registry import ToolRegistry
from Relay.workflows.state import SubagentHandoff


@dataclass
class SubagentResult:
    """Structured output returned by a subagent upon task completion."""

    subagent_name: str
    role: str
    summary: str
    tool_calls_count: int
    findings: List[str]
    success: bool = True
    error: Optional[str] = None
    relevant_files: List[str] = field(default_factory=list)
    changed_files: List[str] = field(default_factory=list)


class SpecialistSubagent:
    """A bounded subagent operating on an explicit tool subset with restricted permissions."""

    def __init__(
        self,
        name: str,
        role: str,
        system_prompt: str,
        allowed_tools: List[str],
        provider: LLMProvider,
        base_registry: ToolRegistry,
        permission_manager: Optional[PermissionManager] = None,
        max_iterations: int = 6,
    ):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.allowed_tools = set(allowed_tools)
        self.provider = provider
        self.permission_manager = permission_manager
        self.max_iterations = max_iterations

        # Build scoped registry restricted to allowed_tools
        self.scoped_registry = ToolRegistry(permission_manager=permission_manager)
        for t in base_registry.list_tools():
            if t.name in self.allowed_tools:
                self.scoped_registry.register(t)

    async def execute(
        self,
        task: str,
        model: str,
        context: Any,
        *,
        handoff: Optional[SubagentHandoff] = None,
        context_builder: Optional[ContextBuilder] = None,
        elision_config: Optional[ElisionConfig] = None,
    ) -> SubagentResult:
        """Run bounded task execution on fresh history with optional SubagentHandoff & Phase 3 elision."""
        initial_prompt = handoff.to_prompt() if handoff is not None else task
        if handoff is not None and task and task.strip() and task.strip() != handoff.goal.strip():
            initial_prompt = f"{task.strip()}\n\n{handoff.to_prompt()}"

        ws_root = getattr(context, "workspace_root", None)
        builder = context_builder
        if builder is None and ws_root is not None:
            builder = ContextBuilder(
                workspace_root=Path(ws_root),
                elision_config=elision_config or ElisionConfig(),
                context_config=ContextConfig(elision=elision_config or ElisionConfig()),
            )
        elision_state = ElisionState()
        effective_sys_prompt = (
            builder.build_system_prompt(self.system_prompt)
            if builder is not None
            else self.system_prompt
        )

        # Fresh per-node message history (no full prior node transcripts)
        history: List[ModelMessage] = [user_message(initial_prompt)]
        tool_schemas = self.scoped_registry.get_schemas(allowed_tools=self.allowed_tools)
        total_tool_calls = 0
        findings: List[str] = []
        relevant_files: List[str] = list(handoff.relevant_files) if handoff else []
        changed_files: List[str] = []

        for _ in range(self.max_iterations):
            if builder is not None:
                fitted_messages = builder.fit_messages(
                    effective_sys_prompt,
                    history,
                    elision_state=elision_state,
                    elision_config=elision_config,
                )
            else:
                fitted_messages = [ModelMessage(role="system", content=effective_sys_prompt), *history]

            req = ModelRequest(
                model=model,
                messages=fitted_messages,
                tools=tool_schemas if tool_schemas else None,
                temperature=0.1,
            )

            try:
                res = await self.provider.generate(req)
            except Exception as e:
                return SubagentResult(
                    subagent_name=self.name,
                    role=self.role,
                    summary=f"Failed during execution: {e}",
                    tool_calls_count=total_tool_calls,
                    findings=findings,
                    success=False,
                    error=str(e),
                    relevant_files=relevant_files,
                    changed_files=changed_files,
                )

            history.append(assistant_message(content=res.content, tool_calls=res.tool_calls))

            if not res.tool_calls:
                return SubagentResult(
                    subagent_name=self.name,
                    role=self.role,
                    summary=res.content or "Completed analysis.",
                    tool_calls_count=total_tool_calls,
                    findings=findings,
                    success=True,
                    relevant_files=relevant_files,
                    changed_files=changed_files,
                )

            # Execute allowed tools (inherits Phase 2 tool output limits from context/registry)
            for tc in res.tool_calls:
                total_tool_calls += 1
                args = tc.parsed_arguments()
                tool_res = self.scoped_registry.execute(
                    name=tc.name,
                    arguments=args,
                    context=context,
                )
                path_arg = args.get("path") or args.get("file")
                if isinstance(path_arg, str) and path_arg.strip():
                    rel_p = path_arg.strip()
                    if rel_p not in relevant_files:
                        relevant_files.append(rel_p)
                    if tc.name in ("write_file", "edit_file", "multi_edit", "apply_patch") and tool_res.success:
                        if rel_p not in changed_files:
                            changed_files.append(rel_p)
                if tool_res.content:
                    compact = truncate_middle(tool_res.content.strip(), max_chars=240).text
                    findings.append(f"{tc.name}: {compact}")
                history.append(tool_result_message(tc.id, tool_res))

        return SubagentResult(
            subagent_name=self.name,
            role=self.role,
            summary="Subagent reached iteration budget limit.",
            tool_calls_count=total_tool_calls,
            findings=findings,
            success=True,
            relevant_files=relevant_files,
            changed_files=changed_files,
        )


@dataclass(frozen=True)
class SubagentRoleSpec:
    """Declarative specification for an on-demand specialist subagent role."""

    role: str
    display_name: str
    system_prompt: str
    allowed_tools: tuple[str, ...]
    read_only: bool = True


_ROLE_SPECS: Dict[str, SubagentRoleSpec] = {
    "analyst": SubagentRoleSpec(
        role="analyst",
        display_name="Repository Analyst",
        system_prompt=(
            "You are a read-only repository analysis specialist. Inspect files, search symbols, "
            "and report concise findings with exact file paths and line numbers."
        ),
        allowed_tools=(
            "list_files",
            "find_files",
            "read_file",
            "search_code",
            "git_status",
            "git_diff",
            "git_log",
            "diagnose_project",
            "get_environment",
            "load_skill",
        ),
        read_only=True,
    ),
    "reviewer": SubagentRoleSpec(
        role="reviewer",
        display_name="Reviewer",
        system_prompt=(
            "You are a strict read-only code review specialist. Inspect diffs and code for bugs, "
            "security risks, and test gaps, and summarize actionable findings cleanly."
        ),
        allowed_tools=(
            "git_diff",
            "git_status",
            "git_log",
            "read_file",
            "search_code",
            "find_files",
            "list_files",
            "get_diagnostics",
        ),
        read_only=True,
    ),
    "tester": SubagentRoleSpec(
        role="tester",
        display_name="Test Specialist",
        system_prompt=(
            "You are a test verification specialist. Run project tests or diagnostic commands "
            "without editing files, and report exact failing assertions and root causes."
        ),
        allowed_tools=(
            "run_tests",
            "run_command",
            "read_file",
            "search_code",
            "find_files",
            "list_files",
            "get_diagnostics",
            "diagnose_project",
        ),
        read_only=False,
    ),
}

_ROLE_ALIASES: Dict[str, str] = {
    "analyst": "analyst",
    "repository_analyst": "analyst",
    "reviewer": "reviewer",
    "code_reviewer": "reviewer",
    "tester": "tester",
    "test_specialist": "tester",
}


class SubagentFactory:
    """Factory creating isolated subagent specs, registries, and non-escalating permissions."""

    @staticmethod
    def normalize_role(role: str) -> str:
        key = (role or "").strip().lower()
        canonical = _ROLE_ALIASES.get(key)
        if canonical is None:
            raise ValueError(f"Unknown subagent role '{role}'. Valid roles: {', '.join(sorted(_ROLE_SPECS))}.")
        return canonical

    @classmethod
    def get_spec(cls, role: str) -> SubagentRoleSpec:
        return _ROLE_SPECS[cls.normalize_role(role)]

    @classmethod
    def is_read_only_role(cls, role: str) -> bool:
        try:
            return cls.get_spec(role).read_only
        except ValueError:
            return False

    @staticmethod
    def build_scoped_permission_manager(
        parent_perm: Optional[PermissionManager],
        workspace_root: Path,
        role: str,
        read_only_role: bool = True,
    ) -> PermissionManager:
        """Create a child PermissionManager that never exceeds the parent's permission ceiling."""
        parent_mode = parent_perm.mode if parent_perm is not None else "ask"
        child_mode = "plan" if (read_only_role and parent_mode == "plan") else parent_mode
        if parent_perm is None:
            return PermissionManager(workspace_root=workspace_root, mode=child_mode)

        child = PermissionManager(
            workspace_root=workspace_root,
            mode=child_mode,
            deny_rules=list(parent_perm.deny_rules),
            deny_paths=list(parent_perm.deny_paths),
            trusted_mcp_servers=list(parent_perm.trusted_mcp_servers),
            load_persisted_rules=False,
        )
        child.cli_allow_rules = list(parent_perm.cli_allow_rules)
        child.session_rules = list(parent_perm.session_rules)
        child.workspace_rules = list(parent_perm.workspace_rules)
        return child

    @staticmethod
    def build_scoped_registry(
        base_registry: ToolRegistry,
        allowed_tools: Sequence[str],
        permission_manager: PermissionManager,
    ) -> ToolRegistry:
        """Build a child ToolRegistry strictly limited to allowed_tools and never including 'delegate'."""
        allowed_set = set(allowed_tools) - {"delegate"}
        scoped = ToolRegistry(permission_manager=permission_manager)
        for tool in base_registry.list_tools():
            if tool.name in allowed_set:
                if permission_manager.mode == "plan" and tool.category != "read":
                    continue
                scoped.register(tool)
        return scoped

    @staticmethod
    def cap_summary(summary: str, max_tokens: int = 1500) -> str:
        """Bound the returned subagent summary to at most max_tokens."""
        clean = (summary or "").strip() or "Completed subtask with no additional output."
        if TokenEstimator.estimate_text(clean) <= max_tokens:
            return clean
        max_chars = max(200, max_tokens * 4)
        res = truncate_middle(clean, max_chars=max_chars, head_ratio=0.7)
        while TokenEstimator.estimate_text(res.text) > max_tokens and max_chars > 120:
            max_chars = int(max_chars * 0.8)
            res = truncate_middle(clean, max_chars=max_chars, head_ratio=0.7)
        return res.text


def create_analyst_subagent(provider: LLMProvider, registry: ToolRegistry, permissions: Optional[PermissionManager] = None) -> SpecialistSubagent:
    """Read-only repository analyst subagent."""
    return SpecialistSubagent(
        name="repository_analyst",
        role="Repository Analyst",
        system_prompt="You are a read-only repository analysis specialist. Inspect code, locate relevant symbols, and report concise findings.",
        allowed_tools=["list_files", "find_files", "read_file", "search_code", "diagnose_project", "get_environment"],
        provider=provider,
        base_registry=registry,
        permission_manager=permissions,
    )


def create_test_subagent(provider: LLMProvider, registry: ToolRegistry, permissions: Optional[PermissionManager] = None) -> SpecialistSubagent:
    """Test verification specialist subagent."""
    return SpecialistSubagent(
        name="test_specialist",
        role="Test Specialist",
        system_prompt="You are a test verification specialist. Run and diagnose project tests. Report exact failure messages and causes.",
        allowed_tools=["run_tests", "run_command", "read_file"],
        provider=provider,
        base_registry=registry,
        permission_manager=permissions,
    )


def create_reviewer_subagent(provider: LLMProvider, registry: ToolRegistry, permissions: Optional[PermissionManager] = None) -> SpecialistSubagent:
    """Code reviewer subagent."""
    return SpecialistSubagent(
        name="code_reviewer",
        role="Reviewer",
        system_prompt="You are a strict code review specialist. Inspect diffs and code for bugs, style deviations, security risks, and test coverage.",
        allowed_tools=["git_diff", "git_status", "read_file"],
        provider=provider,
        base_registry=registry,
        permission_manager=permissions,
    )


def create_implementer_subagent(provider: LLMProvider, registry: ToolRegistry, permissions: Optional[PermissionManager] = None) -> SpecialistSubagent:
    """Implementation specialist subagent."""
    return SpecialistSubagent(
        name="implementation_specialist",
        role="Implementation Specialist",
        system_prompt="You are an implementation specialist. Apply targeted, precise code edits and patches.",
        allowed_tools=["edit_file", "write_file", "apply_patch", "read_file"],
        provider=provider,
        base_registry=registry,
        permission_manager=permissions,
    )
