"""On-demand subagent delegation tool (Harness Phase 4)."""

from __future__ import annotations

import asyncio
import copy
import uuid
from pathlib import Path
from typing import Any, Optional

from Relay.agent.state import AgentState
from Relay.tools.base import BaseTool, ToolResult
from Relay.tools.registry import ToolRegistry
from Relay.workflows.subagents import SubagentFactory


class DelegateTool(BaseTool):
    name = "delegate"
    description = "Delegate subtask to isolated specialist ('analyst', 'reviewer', or 'tester')."
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "role": {"type": "string", "enum": ["analyst", "reviewer", "tester"]},
            "task": {"type": "string", "description": "Subtask"},
            "context": {"type": "string", "description": "Brief"},
            "max_iterations": {"type": "integer", "default": 12},
        },
        "required": ["role", "task"],
    }

    @staticmethod
    def _validate_request(arguments: dict[str, Any], context: Any) -> tuple[Optional[Any], Optional[ToolResult]]:
        depth = int(getattr(context, "delegation_depth", 0) or 0)
        if depth >= 1 or getattr(context, "subagent_role", None):
            return None, ToolResult.failure(
                code="permission_denied",
                message="Nested subagent delegation (depth >= 2) is disallowed.",
                hint="Complete the assigned subtask using your direct tools instead of calling delegate.",
                content="Blocked by policy: nested subagent delegation is disallowed.",
            )

        raw_role = str(arguments.get("role", "")).strip()
        try:
            spec = SubagentFactory.get_spec(raw_role)
        except ValueError as e:
            return None, ToolResult.failure(
                code="invalid_arguments",
                message=str(e),
                hint="Pass role='analyst', 'reviewer', or 'tester'.",
            )

        task = str(arguments.get("task", "")).strip()
        if not task:
            return None, ToolResult.failure(
                code="invalid_arguments",
                message="task must be a non-empty string.",
                hint="Provide a clear subtask instruction for the subagent.",
            )

        perm_mode = str(getattr(context, "permission_mode", "ask") or "ask")
        if perm_mode == "plan" and not spec.read_only:
            return None, ToolResult.failure(
                code="permission_denied",
                message=f"Subagent role '{spec.role}' is blocked in 'plan' permission mode.",
                hint="Use role='analyst' or role='reviewer' for read-only inspection in plan mode.",
                content=f"Blocked by policy: subagent role '{spec.role}' is not permitted in 'plan' mode.",
            )

        return spec, None

    async def run_delegated(
        self,
        arguments: dict[str, Any],
        context: Any,
        *,
        provider: Any,
        base_registry: ToolRegistry,
        config: Any,
        event_store: Any = None,
    ) -> ToolResult:
        """Execute the subtask in a fresh isolated AgentLoop and return a bounded summary."""
        from Relay.agent.loop import AgentLoop
        from Relay.context.builder import ContextBuilder
        from Relay.context.tokenizer import TokenBudget

        spec, err_res = self._validate_request(arguments, context)
        if err_res is not None or spec is None:
            return err_res  # type: ignore[return-value]

        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        parent_perm = base_registry.permission_manager
        child_perm = SubagentFactory.build_scoped_permission_manager(
            parent_perm=parent_perm,
            workspace_root=workspace_root,
            role=spec.role,
            read_only_role=spec.read_only,
        )
        scoped_registry = SubagentFactory.build_scoped_registry(
            base_registry=base_registry,
            allowed_tools=spec.allowed_tools,
            permission_manager=child_perm,
        )

        raw_max_iter = arguments.get("max_iterations")
        max_iter = min(20, max(1, int(raw_max_iter))) if raw_max_iter is not None else 12
        child_cfg = copy.deepcopy(config)
        child_cfg.permission_mode = child_perm.mode
        child_cfg.agent.max_iterations = max_iter
        child_cfg.agent.verify_before_finish = False
        child_cfg.context.auto_retrieval = "off"

        session_store = getattr(context, "session_store", None)
        parent_session_id = getattr(context, "session_id", None)
        corr_id = getattr(context, "correlation_id", None) or str(uuid.uuid4())
        provider_name = getattr(provider, "name", getattr(config, "default_provider", "unknown"))
        base_model = getattr(context, "model_name", None) or getattr(config, "default_model", "unknown")
        workflows_cfg = getattr(config, "workflows", None)
        model_name = (
            workflows_cfg.model_for_role(spec.role, base_model)
            if workflows_cfg is not None
            else base_model
        )

        if session_store is not None:
            child_session_id = session_store.create_session(
                workspace=workspace_root,
                provider=provider_name,
                model=model_name,
                title=f"Subagent ({spec.display_name})",
                parent_session_id=parent_session_id,
                correlation_id=corr_id,
                role=spec.role,
            )
        else:
            child_session_id = str(uuid.uuid4())

        child_state = AgentState(
            session_id=child_session_id,
            workspace_root=workspace_root,
            provider_name=provider_name,
            model_name=model_name,
        )

        budget = TokenBudget(
            max_context_tokens=child_cfg.agent.max_context_tokens,
            discovery_max_pct=child_cfg.context.discovery_max_pct,
            discovery_max_tokens=child_cfg.context.discovery_max_tokens,
            retrieval_max_pct=child_cfg.context.retrieval_max_pct,
            retrieval_max_tokens=child_cfg.context.retrieval_max_tokens,
        )
        child_builder = ContextBuilder(
            workspace_root=workspace_root,
            budget=budget,
            elision_config=child_cfg.context.elision,
            context_config=child_cfg.context,
        )

        task = str(arguments["task"]).strip()
        extra_brief = str(arguments.get("context") or "").strip()
        child_prompt = f"Task: {task}"
        if extra_brief:
            child_prompt += f"\n\nContext brief:\n{extra_brief}"

        child_loop = AgentLoop(
            provider=provider,
            tool_registry=scoped_registry,
            context_builder=child_builder,
            session_store=session_store,
            event_store=event_store,
            config=child_cfg,
            base_system_prompt=spec.system_prompt,
            delegation_depth=int(getattr(context, "delegation_depth", 0) or 0) + 1,
            subagent_role=spec.role,
            parent_correlation_id=getattr(context, "parent_correlation_id", None) or getattr(context, "correlation_id", None),
        )

        final_assistant_text = ""
        tool_calls_count = 0
        async for ev in child_loop.run_turn(child_state, child_prompt):
            if ev.event_type == "tool_call_started":
                tool_calls_count += 1

        for msg in reversed(child_state.messages):
            if msg.role == "assistant" and msg.content and msg.content.strip():
                final_assistant_text = msg.content.strip()
                break

        max_summary_tokens = int(getattr(config.agent, "subagent_summary_max_tokens", 1500))
        bounded = SubagentFactory.cap_summary(final_assistant_text, max_tokens=max_summary_tokens)
        return ToolResult(
            content=f"[{spec.display_name} Summary]\n{bounded}",
            success=True,
            metadata={
                "role": spec.role,
                "display_name": spec.display_name,
                "subagent_session_id": child_session_id,
                "correlation_id": corr_id,
                "tool_calls_count": tool_calls_count,
                "prompt_tokens": child_state.prompt_tokens_used,
                "completion_tokens": child_state.completion_tokens_used,
                "cached_tokens": child_state.cached_tokens_used,
                "total_tokens": child_state.total_tokens_used,
            },
        )

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        """Synchronous guard / fallback entry point if called directly outside AgentLoop."""
        _, err_res = self._validate_request(arguments, context)
        if err_res is not None:
            return err_res

        runner = getattr(context, "delegate_runner", None)
        if callable(runner):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(runner(arguments, context))

        return ToolResult.failure(
            code="execution_error",
            message="delegate requires an active AgentLoop runtime provider.",
            hint="Invoke delegate inside an active AgentLoop turn.",
        )
