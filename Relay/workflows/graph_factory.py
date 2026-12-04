"""Workflow graph factory and runner supporting all five Section 11 workflows."""

from typing import Literal, Optional

from Relay.app import AppContext
from Relay.context.builder import ContextBuilder
from Relay.context.tokenizer import TokenBudget
from Relay.providers.base import LLMProvider
from Relay.providers.factory import create_provider
from Relay.security.permissions import PermissionManager
from Relay.tools.registry import ToolRegistry, create_default_registry
from Relay.workflows.checkpoints import WorkflowCheckpointer
from Relay.workflows.planner import PlanAndExecuteWorkflow
from Relay.workflows.repair import TestAndRepairWorkflow
from Relay.workflows.reviewer import CodeReviewWorkflow
from Relay.workflows.state import SubagentHandoff, WorkflowState
from Relay.workflows.subagents import (
    create_analyst_subagent,
    create_implementer_subagent,
    create_reviewer_subagent,
    create_test_subagent,
)

WorkflowType = Literal["plan_execute", "code_review", "test_repair", "parallel_specialist"]


class WorkflowRunner:
    """Factory and execution coordinator for advanced multi-step workflows."""

    def __init__(
        self,
        app_context: AppContext,
        provider: Optional[LLMProvider] = None,
        tool_registry: Optional[ToolRegistry] = None,
        model: Optional[str] = None,
    ):
        self.app_context = app_context
        self.workspace_root = app_context.workspace_root
        self.config = app_context.config

        p_name = self.config.default_provider
        self.model = model or (
            self.config.providers[p_name].model
            if p_name in self.config.providers and self.config.providers[p_name].model
            else self.config.default_model
        )
        self.provider = provider or create_provider(
            p_name,
            self.config.providers.get(p_name),
            capability_overrides=self.config.capabilities,
        )

        self.permission_manager = PermissionManager(
            mode=self.config.permission_mode,
            workspace_root=self.workspace_root,
            security_config=self.config.security,
        )
        self.tool_registry = tool_registry or create_default_registry(permission_manager=self.permission_manager)
        self.checkpointer = WorkflowCheckpointer(db=app_context.db)
        budget = TokenBudget(
            max_context_tokens=self.config.agent.max_context_tokens,
            discovery_max_pct=self.config.context.discovery_max_pct,
            discovery_max_tokens=self.config.context.discovery_max_tokens,
            retrieval_max_pct=self.config.context.retrieval_max_pct,
            retrieval_max_tokens=self.config.context.retrieval_max_tokens,
        )
        self.context_builder = ContextBuilder(
            workspace_root=self.workspace_root,
            budget=budget,
            elision_config=self.config.context.elision,
            context_config=self.config.context,
        )

    def _model_for_role(self, role: str) -> str:
        return self.config.workflows.model_for_role(role, self.model)

    async def run(
        self,
        workflow_type: WorkflowType,
        user_request: str,
        session_id: Optional[str] = None,
    ) -> WorkflowState:
        """Run an explicit workflow graph."""
        sess_id = session_id or self.app_context.session_store.create_session(
            workspace=self.workspace_root,
            provider=self.config.default_provider,
            model=self.model,
            title=f"Workflow: {workflow_type}",
        )

        state = WorkflowState(
            session_id=sess_id,
            workspace=str(self.workspace_root),
            user_request=user_request,
            workflow_id=f"wf_{sess_id[:8]}_{workflow_type}",
        )

        # Shared execution context enforcing Phase 2 tool output limits and security policies
        from Relay.agent.loop import ToolExecutionContext
        from Relay.security.snapshots import SnapshotManager
        context = ToolExecutionContext(
            workspace_root=self.workspace_root,
            session_id=sess_id,
            session_store=self.app_context.session_store,
            snapshots=SnapshotManager(self.workspace_root),
            tool_limits=self.config.tools.limits,
            permission_mode=self.permission_manager.mode,
            deny_paths=self.config.security.effective_deny_paths(),
            redact_tool_secrets=self.config.security.redact_tool_secrets,
        )

        if workflow_type == "plan_execute":
            workflow = PlanAndExecuteWorkflow(
                provider=self.provider,
                tool_registry=self.tool_registry,
                model=self.model,
                checkpointer=self.checkpointer,
                planner_model=self._model_for_role("planner"),
                implementer_model=self._model_for_role("implementer"),
            )
            return await workflow.run(state, context)

        elif workflow_type == "code_review":
            workflow = CodeReviewWorkflow(
                provider=self.provider,
                tool_registry=self.tool_registry,
                model=self._model_for_role("reviewer"),
                checkpointer=self.checkpointer,
            )
            return await workflow.run(state, context)

        elif workflow_type == "test_repair":
            workflow = TestAndRepairWorkflow(
                provider=self.provider,
                tool_registry=self.tool_registry,
                model=self._model_for_role("tester"),
                checkpointer=self.checkpointer,
                implementer_model=self._model_for_role("implementer"),
                context_builder=self.context_builder,
            )
            return await workflow.run(state, context)

        elif workflow_type == "parallel_specialist":
            elision_cfg = self.config.context.elision

            # 1. Analyst inspects repository with fresh history + structured handoff
            analyst = create_analyst_subagent(self.provider, self.tool_registry, self.permission_manager)
            analyst_handoff = SubagentHandoff(goal=f"Analyze repository files relevant to: {user_request}")
            analyst_res = await analyst.execute(
                user_request,
                model=self._model_for_role("analyst"),
                context=context,
                handoff=analyst_handoff,
                context_builder=self.context_builder,
                elision_config=elision_cfg,
            )
            for rf in analyst_res.relevant_files:
                state.add_relevant_file(rf)

            # 2. Implementer receives structured handoff only (no raw analyst transcript)
            implementer = create_implementer_subagent(self.provider, self.tool_registry, self.permission_manager)
            impl_handoff = SubagentHandoff(
                goal=user_request,
                relevant_files=list(state.relevant_files),
                findings=[analyst_res.summary, *analyst_res.findings],
                plan=list(state.plan),
            ).compacted()
            state.handoff = impl_handoff
            self.checkpointer.save_checkpoint(state.workflow_id, state.session_id, "analyst_handoff", state)

            impl_res = await implementer.execute(
                "Implement the necessary changes cleanly.",
                model=self._model_for_role("implementer"),
                context=context,
                handoff=impl_handoff,
                context_builder=self.context_builder,
                elision_config=elision_cfg,
            )
            for cf in impl_res.changed_files:
                state.add_changed_file(cf)
                state.add_relevant_file(cf)

            # 3. Test specialist runs & produces structured failure/status diagnosis
            tester = create_test_subagent(self.provider, self.tool_registry, self.permission_manager)
            test_handoff = SubagentHandoff(
                goal="Run and verify project tests",
                relevant_files=list(dict.fromkeys([*state.relevant_files, *state.changed_files])),
                findings=[impl_res.summary],
                plan=list(state.plan),
            ).compacted()
            state.handoff = test_handoff
            test_res = await tester.execute(
                "Run and verify project tests.",
                model=self._model_for_role("tester"),
                context=context,
                handoff=test_handoff,
                context_builder=self.context_builder,
                elision_config=elision_cfg,
            )
            if not test_res.success or "fail" in (test_res.summary or "").lower():
                state.last_failure = test_res.summary[:2000]

            # 4. Reviewer checks diff from compact structured handoff
            reviewer = create_reviewer_subagent(self.provider, self.tool_registry, self.permission_manager)
            rev_handoff = SubagentHandoff(
                goal="Review changes for bugs, security risks, and test coverage",
                relevant_files=list(dict.fromkeys([*state.changed_files, *state.relevant_files])),
                findings=[impl_res.summary, test_res.summary],
                last_failure=state.last_failure or None,
            ).compacted()
            state.handoff = rev_handoff
            rev_res = await reviewer.execute(
                "Review current git diff.",
                model=self._model_for_role("reviewer"),
                context=context,
                handoff=rev_handoff,
                context_builder=self.context_builder,
                elision_config=elision_cfg,
            )

            state.is_completed = True
            state.final_summary = (
                f"Parallel Specialist Pipeline Complete:\n"
                f"- Analyst: {analyst_res.summary[:150]}\n"
                f"- Implementation: {impl_res.summary[:150]}\n"
                f"- Tests: {test_res.summary[:150]}\n"
                f"- Review: {rev_res.summary[:150]}"
            )
            self.checkpointer.save_checkpoint(state.workflow_id, state.session_id, "specialists_complete", state, status="completed")
            return state

        else:
            state.add_error(f"Unknown workflow type: {workflow_type}")
            return state
