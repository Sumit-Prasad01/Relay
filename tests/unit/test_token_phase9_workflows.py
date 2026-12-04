"""Tests for Token Optimization Plan Phase 9: workflow handoff discipline, checkpoints, and role models."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from Relay.app import AppContext
from Relay.config.loader import load_config
from Relay.config.schemas import ElisionConfig, ToolLimitsConfig
from Relay.context.builder import ContextBuilder
from Relay.providers.base import ModelRequest, ModelResponse, ToolCall
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore
from Relay.tools.base import BaseTool, ToolResult
from Relay.tools.registry import ToolRegistry
from Relay.workflows.checkpoints import WorkflowCheckpointer
from Relay.workflows.graph_factory import WorkflowRunner
from Relay.workflows.repair import TestAndRepairWorkflow
from Relay.workflows.state import SubagentHandoff, WorkflowState
from Relay.workflows.subagents import SpecialistSubagent


class _FakeReadTool(BaseTool):
    name = "read_file"
    description = "Read"
    category = "read"
    parameters = {"type": "object", "properties": {"path": {"type": "string"}}}

    def run(self, arguments, context):
        return ToolResult(
            content=f"RAW_ANALYST_TOOL_TRANSCRIPT_NOISE in {arguments.get('path')}: " + ("Z" * 200),
            success=True,
        )


class _FakeEditTool(BaseTool):
    name = "edit_file"
    description = "Edit"
    category = "write"
    parameters = {"type": "object", "properties": {"path": {"type": "string"}}}

    def run(self, arguments, context):
        return ToolResult(content=f"Edited {arguments.get('path')}", success=True)


class _FakeRunTestsTool(BaseTool):
    name = "run_tests"
    description = "Run tests"
    category = "execute"
    parameters = {"type": "object", "properties": {}}

    def __init__(self, fail_times: int = 1):
        self.fail_times = fail_times
        self.calls = 0

    def run(self, arguments, context):
        self.calls += 1
        if self.calls <= self.fail_times:
            return ToolResult(
                content=(
                    "FAILED tests/test_math.py::test_mul - AssertionError: assert 4 == 6\n"
                    + ("verbose framework noise line\n" * 40)
                ),
                success=False,
                exit_code=1,
                error="nonzero_exit",
            )
        return ToolResult(content="2 passed in 0.05s", success=True, exit_code=0)


class _FakeGitDiffTool(BaseTool):
    name = "git_diff"
    description = "Diff"
    category = "read"
    parameters = {"type": "object", "properties": {}}

    def run(self, arguments, context):
        return ToolResult(content="diff --git a/mod.py b/mod.py\n+return a * b", success=True)


@pytest.mark.asyncio
async def test_workflow_subagent_handoff_starts_fresh_without_prior_tool_transcripts(tmp_path: Path):
    relay_dir = tmp_path / ".relay"
    relay_dir.mkdir()
    (relay_dir / "config.toml").write_text(
        "\n".join(
            [
                "[workflows.models]",
                'analyst = "cheap-analyst-model"',
                'implementer = "coder-model"',
                'tester = "tester-model"',
                'reviewer = "fast-reviewer-model"',
            ]
        ),
        encoding="utf-8",
    )
    cfg = load_config(workspace_root=tmp_path)
    cfg.permission_mode = "full-auto"

    db = Database(tmp_path / "wf.db")
    db.run_migrations()
    app_ctx = AppContext(
        config=cfg,
        workspace_root=tmp_path,
        db=db,
        session_store=SessionStore(db),
        event_store=EventStore(db),
    )

    reg = ToolRegistry()
    reg.register(_FakeReadTool())
    reg.register(_FakeEditTool())
    reg.register(_FakeRunTestsTool(fail_times=0))
    reg.register(_FakeGitDiffTool())

    recorded_requests: list[ModelRequest] = []

    async def _fake_generate(req: ModelRequest) -> ModelResponse:
        recorded_requests.append(req)
        if req.model == "cheap-analyst-model":
            # Turn 1 of analyst: call read_file; Turn 2: summarize
            has_tool = any(m.role == "tool" for m in req.messages)
            if not has_tool:
                return ModelResponse(
                    content="Reading mod.py",
                    tool_calls=[ToolCall(id="an_1", name="read_file", arguments='{"path": "mod.py"}')],
                )
            return ModelResponse(content="Root cause: mod.py computes addition instead of multiplication.")
        elif req.model == "coder-model":
            return ModelResponse(content="Applied fix to mod.py.")
        elif req.model == "tester-model":
            return ModelResponse(content="All tests pass.")
        else:
            return ModelResponse(content="Review clean: APPROVED.")

    mock_provider = MagicMock()
    mock_provider.generate = AsyncMock(side_effect=_fake_generate)

    runner = WorkflowRunner(app_context=app_ctx, provider=mock_provider, tool_registry=reg, model="default-session-model")
    state = await runner.run("parallel_specialist", "Fix multiplication bug in mod.py")
    assert state.is_completed is True

    # Verify per-role model overrides routed to configured models
    models_used = [r.model for r in recorded_requests]
    assert models_used == [
        "cheap-analyst-model",
        "cheap-analyst-model",
        "coder-model",
        "tester-model",
        "fast-reviewer-model",
    ]

    # Implementer's request MUST start with fresh history + structured <handoff> only
    impl_req = recorded_requests[2]
    assert all(m.role != "tool" for m in impl_req.messages)
    impl_user_text = impl_req.messages[-1].content
    assert "<handoff>" in impl_user_text
    assert "Relevant files: mod.py" in impl_user_text
    assert "Root cause: mod.py computes addition instead of multiplication." in impl_user_text
    # Truncation/handoff discipline keeps raw oversized noise out when not directly needed or only brief snippets
    assert len(impl_req.messages) == 2  # [system, user(<handoff>)]


@pytest.mark.asyncio
async def test_subagent_uses_context_builder_phase3_elision_and_truncation(tmp_path: Path):
    reg = ToolRegistry()
    reg.register(_FakeReadTool())

    requests_seen: list[ModelRequest] = []
    call_idx = 0

    async def _gen(req: ModelRequest) -> ModelResponse:
        nonlocal call_idx
        requests_seen.append(req)
        call_idx += 1
        if call_idx == 1:
            return ModelResponse(
                content="Read step 1",
                tool_calls=[ToolCall(id="t1", name="read_file", arguments='{"path": "a.py"}')],
            )
        if call_idx == 2:
            return ModelResponse(
                content="Read step 2",
                tool_calls=[ToolCall(id="t2", name="read_file", arguments='{"path": "b.py"}')],
            )
        return ModelResponse(content="Done after elision.")

    mock_provider = MagicMock()
    mock_provider.generate = AsyncMock(side_effect=_gen)

    elision_cfg = ElisionConfig(enabled=True, keep_recent_messages=1, elide_min_chars=50, elide_batch_size=1)
    cb = ContextBuilder(workspace_root=tmp_path, elision_config=elision_cfg)
    sub = SpecialistSubagent(
        name="analyst",
        role="Analyst",
        system_prompt="Analyze files.",
        allowed_tools=["read_file"],
        provider=mock_provider,
        base_registry=reg,
        max_iterations=5,
    )
    ctx = SimpleNamespace(workspace_root=tmp_path, tool_limits=ToolLimitsConfig())
    res = await sub.execute(
        "Inspect files",
        model="m",
        context=ctx,
        handoff=SubagentHandoff(goal="Inspect files"),
        context_builder=cb,
        elision_config=elision_cfg,
    )
    assert res.success is True
    assert len(requests_seen) == 3

    # By turn 3, older tool result t1 was elided by ContextBuilder + ElisionConfig
    third_tool_msgs = [m for m in requests_seen[2].messages if m.role == "tool"]
    assert len(third_tool_msgs) == 2
    assert "chars elided" in third_tool_msgs[0].content
    assert "RAW_ANALYST_TOOL_TRANSCRIPT_NOISE in b.py" in third_tool_msgs[1].content


@pytest.mark.asyncio
async def test_test_and_repair_persists_structured_diagnosis_and_bounds_checkpoints(tmp_path: Path):
    db = Database(tmp_path / "repair.db")
    db.run_migrations()
    checkpointer = WorkflowCheckpointer(db=db)

    reg = ToolRegistry()
    reg.register(_FakeRunTestsTool(fail_times=5))  # Always fails for 5 attempts
    reg.register(_FakeEditTool())

    prompts_seen: list[ModelRequest] = []

    async def _gen(req: ModelRequest) -> ModelResponse:
        prompts_seen.append(req)
        return ModelResponse(
            content="Applying fix",
            tool_calls=[ToolCall(id=f"ed_{len(prompts_seen)}", name="edit_file", arguments='{"path": "math.py"}')],
        )

    mock_provider = MagicMock()
    mock_provider.generate = AsyncMock(side_effect=_gen)

    wf = TestAndRepairWorkflow(
        provider=mock_provider,
        tool_registry=reg,
        model="tester-default",
        implementer_model="repair-implementer-model",
        checkpointer=checkpointer,
        context_builder=ContextBuilder(workspace_root=tmp_path),
    )
    # Seed oversized transient lists to verify checkpoint compaction strips them cleanly across 5 retries
    state = WorkflowState(
        session_id="sess_rep",
        workspace=str(tmp_path),
        user_request="Fix failing math test",
        workflow_id="wf_rep_5",
        max_repair_count=5,
        messages=[{"role": "assistant", "content": "X" * 2000} for _ in range(30)],
        tool_results=[{"output": "Y" * 2000} for _ in range(20)],
    )
    ctx = SimpleNamespace(workspace_root=tmp_path)
    out = await wf.run(state, ctx)
    assert out.repair_count == 5
    assert len(prompts_seen) == 5

    # Every implementer prompt uses implementer_model and fresh [system, user(<handoff>)] without raw history
    for req in prompts_seen:
        assert req.model == "repair-implementer-model"
        assert len(req.messages) == 2
        assert "<handoff>" in req.messages[1].content
        assert "AssertionError: assert 4 == 6" in req.messages[1].content

    # Persisted checkpoint in SQLite stays compact (< 8 KB) and strips raw messages/tool_results
    with db.transaction() as conn:
        row = conn.execute("SELECT checkpoint_ref FROM workflow_runs WHERE id = ?", ("wf_rep_5",)).fetchone()
    assert row is not None
    raw_ref = row["checkpoint_ref"]
    assert len(raw_ref) < 8000
    restored = checkpointer.load_checkpoint("wf_rep_5")
    assert restored is not None
    assert restored.messages == []
    assert restored.tool_results == []
    assert restored.handoff is not None
    assert "AssertionError: assert 4 == 6" in (restored.handoff.last_failure or "")
