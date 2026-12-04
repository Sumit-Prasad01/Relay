"""Debug-and-repair and test-and-repair workflows (Section 11.1 C & E)."""

from typing import Any, Optional

from Relay.agent.messages import user_message
from Relay.context.builder import ContextBuilder
from Relay.providers.base import LLMProvider, ModelRequest
from Relay.tools.output_limits import reduce_test_output
from Relay.tools.registry import ToolRegistry
from Relay.workflows.checkpoints import WorkflowCheckpointer
from Relay.workflows.state import WorkflowState


class TestAndRepairWorkflow:
    """Discovers tests, runs them, diagnoses failures, applies bounded fixes, and verifies."""

    __test__ = False

    def __init__(
        self,
        provider: LLMProvider,
        tool_registry: ToolRegistry,
        model: str,
        checkpointer: Optional[WorkflowCheckpointer] = None,
        implementer_model: Optional[str] = None,
        context_builder: Optional[ContextBuilder] = None,
    ):
        self.provider = provider
        self.tool_registry = tool_registry
        self.model = model
        self.implementer_model = implementer_model or model
        self.context_builder = context_builder
        self.checkpointer = checkpointer

    async def run(self, state: WorkflowState, context: Any) -> WorkflowState:
        """Run tests, persist structured diagnosis, repair with fresh handoff, and verify."""
        run_tests_tool = self.tool_registry.get_tool("run_tests")
        if not run_tests_tool:
            state.add_error("run_tests tool not registered in registry.")
            state.is_completed = True
            return state

        builder = self.context_builder
        tool_schemas = self.tool_registry.get_schemas()

        while state.repair_count < state.max_repair_count:
            # 1. Tester: Run tests
            test_res = run_tests_tool.run({}, context)
            state.test_results = {"output": test_res.content, "success": test_res.success}

            if test_res.success:
                state.last_failure = ""
                state.build_handoff(findings=["All tests passing."])
                state.is_completed = True
                state.final_summary = (
                    f"All tests passing! Verified after {state.repair_count} repairs. "
                    f"Changed files: {', '.join(state.changed_files) if state.changed_files else 'None'}."
                )
                if self.checkpointer:
                    self.checkpointer.save_checkpoint(state.workflow_id, state.session_id, "test_pass", state, status="completed")
                return state

            # 2. Tester: Diagnose Failure -> persist structured diagnosis text before handoff to Implementer
            state.repair_count += 1
            reduced_failure = reduce_test_output(test_res.content).text
            diagnosis_text = (
                f"Attempt {state.repair_count}/{state.max_repair_count} failure diagnosis:\n"
                f"{reduced_failure}"
            )
            state.last_failure = diagnosis_text
            handoff = state.build_handoff(
                goal=state.user_request or "Diagnose failing tests and apply minimal fix",
                findings=[f"Test failure #{state.repair_count} recorded."],
            )
            if self.checkpointer:
                self.checkpointer.save_checkpoint(
                    state.workflow_id,
                    state.session_id,
                    f"diagnose_attempt_{state.repair_count}",
                    state,
                )

            # 3. Implementer: Fresh history + structured diagnosis handoff only
            repair_prompt = (
                f"{handoff.to_prompt()}\n\n"
                "Diagnose the root cause from the failure diagnosis above and apply the minimal fix via edit_file or apply_patch."
            )
            messages = (
                builder.fit_messages(
                    "You are a focused repair implementer. Apply targeted fixes based on the failure diagnosis.",
                    [user_message(repair_prompt)],
                )
                if builder is not None
                else [user_message(repair_prompt)]
            )
            req = ModelRequest(
                model=self.implementer_model,
                messages=messages,
                tools=tool_schemas if tool_schemas else None,
                temperature=0.1,
            )

            res = await self.provider.generate(req)
            if res.tool_calls:
                for tc in res.tool_calls:
                    args = tc.parsed_arguments()
                    t_res = self.tool_registry.execute(tc.name, args, context)
                    p = args.get("path")
                    if p:
                        state.add_relevant_file(p)
                    if tc.name in ("write_file", "edit_file", "multi_edit", "apply_patch") and t_res.success and p:
                        state.add_changed_file(p)

            if self.checkpointer:
                self.checkpointer.save_checkpoint(
                    state.workflow_id,
                    state.session_id,
                    f"repair_attempt_{state.repair_count}",
                    state,
                )

        # Re-run after max attempts
        final_test = run_tests_tool.run({}, context)
        state.test_results = {"output": final_test.content, "success": final_test.success}
        state.is_completed = True
        state.final_summary = (
            f"Test and repair finished: {'SUCCESS' if final_test.success else 'UNRESOLVED'}. "
            f"Attempted {state.repair_count} repairs. "
            f"Changed files: {', '.join(state.changed_files) if state.changed_files else 'None'}."
        )

        if self.checkpointer:
            self.checkpointer.save_checkpoint(state.workflow_id, state.session_id, "repair_finished", state, status="completed")

        return state
