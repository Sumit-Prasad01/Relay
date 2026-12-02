"""Unit tests for Token Plan Phase 7: concurrent read-only batches, write_file hints, early exit, and retry replacement."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from Relay.agent.loop import AgentLoop, ToolExecutionContext
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.config.schemas import RootConfig
from Relay.providers.base import ModelRequest
from Relay.providers.testing import FakeProvider, ScriptedTurn
from Relay.security.permissions import PermissionManager
from Relay.security.snapshots import SnapshotManager
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore
from Relay.tools.base import BaseTool, ToolResult
from Relay.tools.filesystem import WriteFileTool
from Relay.tools.registry import ToolRegistry
from Relay.workflows.repair import TestAndRepairWorkflow
from Relay.workflows.state import WorkflowState


def _make_runtime(tmp_path: Path, cfg: RootConfig | None = None, mode: str = "full-auto"):
    config = cfg or RootConfig()
    config.permission_mode = mode  # type: ignore[assignment]
    db = Database(tmp_path / "phase7.db")
    db.run_migrations()
    app_ctx = AppContext(
        config=config,
        workspace_root=tmp_path,
        db=db,
        session_store=SessionStore(db),
        event_store=EventStore(db),
    )
    rt = AgentRuntime(app_context=app_ctx, permission_manager=PermissionManager(mode=mode, workspace_root=tmp_path))
    return config, app_ctx, rt


@pytest.mark.asyncio
async def test_read_only_batch_runs_concurrently_and_preserves_call_order(tmp_path: Path):
    active_lock = threading.Lock()
    active_count = 0
    max_concurrent = 0

    class SlowReadTool(BaseTool):
        name = "read_file"
        description = "Slow stub read tool"
        category = "read"
        parameters = {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }

        def run(self, arguments: dict, context) -> ToolResult:
            nonlocal active_count, max_concurrent
            with active_lock:
                active_count += 1
                max_concurrent = max(max_concurrent, active_count)
            try:
                time.sleep(0.12)
                return ToolResult(content=f"content_of:{arguments['path']}", success=True)
            finally:
                with active_lock:
                    active_count -= 1

    class MutatingStubTool(BaseTool):
        name = "write_file"
        description = "Write stub"
        category = "write"
        parameters = {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        }

        def run(self, arguments: dict, context) -> ToolResult:
            return ToolResult(content=f"wrote:{arguments['path']}", success=True)

    cfg, app_ctx, rt = _make_runtime(tmp_path)
    cfg.agent.max_parallel_tools = 4
    state = rt.create_session(provider="fake", model="fake-model")

    registry = ToolRegistry(permission_manager=PermissionManager(workspace_root=tmp_path, mode="full-auto"))
    registry.register(SlowReadTool())
    registry.register(MutatingStubTool())

    # Batch 3 read_file calls followed by 1 write_file call in a single response
    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    {"id": "c1", "name": "read_file", "arguments": '{"path": "a.py"}'},
                    {"id": "c2", "name": "read_file", "arguments": '{"path": "b.py"}'},
                    {"id": "c3", "name": "read_file", "arguments": '{"path": "c.py"}'},
                    {"id": "c4", "name": "write_file", "arguments": '{"path": "out.py", "content": "ok"}'},
                ]
            ),
            ScriptedTurn(text="Completed in two model calls."),
        ]
    )

    loop = AgentLoop(
        provider=fake,
        tool_registry=registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt=rt.base_system_prompt,
    )

    events = [ev async for ev in loop.run_turn(state, "Read 3 files then write out.py")]
    # Concurrent execution achieved >= 2 overlapping threads across the 3 read calls
    assert max_concurrent >= 2

    # Tool result messages must stay strictly in original call order: c1, c2, c3, c4
    tool_msgs = [m for m in state.messages if m.role == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2", "c3", "c4"]
    assert "content_of:a.py" in tool_msgs[0].content
    assert "content_of:b.py" in tool_msgs[1].content
    assert "content_of:c.py" in tool_msgs[2].content
    assert "wrote:out.py" in tool_msgs[3].content

    # System prompt contains batching + targeted edit guidance and early exit makes only 2 LLM calls
    assert len(fake.requests) == 2
    assert any(ev.event_type == "turn_completed" for ev in events)
    assert "together in one response" in rt.base_system_prompt
    assert "Use `edit_file` or `apply_patch` for modifying existing files" in rt.base_system_prompt


def test_write_file_targeted_edit_hint_on_high_overlap_only(tmp_path: Path):
    tool = WriteFileTool()
    assert "edit_file or apply_patch for modifying existing files" in tool.description

    ctx = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id="s1",
        session_store=None,  # type: ignore[arg-type]
        snapshots=SnapshotManager(tmp_path),
    )

    # 1. Brand new file -> no targeted-edit hint
    res_new = tool.run(
        {"path": "mod.py", "content": "\n".join(f"line_{i} = {i}" for i in range(10)) + "\n"},
        ctx,
    )
    assert res_new.success
    assert "prefer_targeted_edit_hint" not in res_new.metadata

    # 2. Overwriting existing file changing only 1 of 10 lines (>80% overlap) -> soft hint emitted, still succeeds
    res_small_edit = tool.run(
        {
            "path": "mod.py",
            "content": "\n".join(f"line_{i} = {999 if i == 5 else i}" for i in range(10)) + "\n",
        },
        ctx,
    )
    assert res_small_edit.success
    assert res_small_edit.metadata.get("prefer_targeted_edit_hint") is True
    assert "prefer edit_file or apply_patch" in res_small_edit.content

    # 3. Full rewrite (<80% overlap) -> no hint
    res_rewrite = tool.run(
        {"path": "mod.py", "content": "\n".join(f"completely_new_{i} = {i}" for i in range(10)) + "\n"},
        ctx,
    )
    assert res_rewrite.success
    assert "prefer_targeted_edit_hint" not in res_rewrite.metadata


@pytest.mark.asyncio
async def test_provider_self_correction_replaces_failed_attempts_and_caps_at_three(tmp_path: Path):
    cfg, app_ctx, rt = _make_runtime(tmp_path)
    state = rt.create_session(provider="fake", model="fake-model")

    # Fails JSON parsing twice, then succeeds on attempt 3
    fake = FakeProvider(
        turns=[
            ScriptedTurn(error="tool_use_failed: Failed to parse tool call arguments as JSON (1)", error_type="runtime"),
            ScriptedTurn(error="tool_use_failed: Failed to parse tool call arguments as JSON (2)", error_type="runtime"),
            ScriptedTurn(text="Recovered on attempt 3."),
        ]
    )
    loop = AgentLoop(
        provider=fake,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt="System.",
    )
    events = [ev async for ev in loop.run_turn(state, "Fix syntax")]
    assert len([e for e in events if e.event_type == "retry_attempt"]) == 2
    assert any(e.event_type == "turn_completed" for e in events)

    # On call 3, request had at most ONE self-correction user message (replaced in-place, not stacked)
    third_req_user_msgs = [m for m in fake.requests[2].messages if m.role == "user"]
    correction_msgs = [m for m in third_req_user_msgs if "failed JSON argument parsing" in m.content]
    assert len(correction_msgs) == 1
    assert "(2)" in correction_msgs[0].content

    # And after recovery, transient correction message is cleaned from state.messages
    assert [m.role for m in state.messages] == ["user", "assistant"]


@pytest.mark.asyncio
async def test_test_and_repair_defaults_to_two_retries_and_passes_latest_reduced_output(tmp_path: Path):
    ws_state = WorkflowState(session_id="s1", workspace=str(tmp_path), user_request="Fix tests")
    assert ws_state.max_repair_count == 2

    class _AlwaysFailingTests(BaseTool):
        name = "run_tests"
        description = "Simulates noisy pytest failure"
        category = "execute"
        parameters = {"type": "object", "properties": {}}

        def __init__(self):
            self.attempt = 0

        def run(self, arguments: dict, context) -> ToolResult:
            self.attempt += 1
            noise = ("." * 120 + "\n") * 150
            return ToolResult(
                content=(
                    "=== test session starts ===\n"
                    f"{noise}"
                    "=== FAILURES ===\n"
                    f"def test_case(): assert {self.attempt} == 0\n"
                    f"UNIQUE_ATTEMPT_MARKER_{self.attempt}\n"
                    "=== 1 failed, 99 passed ==="
                ),
                success=False,
                error="tests_failed",
            )

    reg = ToolRegistry()
    reg.register(_AlwaysFailingTests())
    prompts_seen: list[ModelRequest] = []

    class _CaptureRepairProvider(FakeProvider):
        async def generate(self, request: ModelRequest):
            prompts_seen.append(request)
            return await super().generate(request)

    fake = _CaptureRepairProvider(turns=[ScriptedTurn(text="fix1"), ScriptedTurn(text="fix2")])
    wf = TestAndRepairWorkflow(provider=fake, tool_registry=reg, model="fake-model")
    final_state = await wf.run(ws_state, ToolExecutionContext(workspace_root=tmp_path, session_id="s1", session_store=None, snapshots=SnapshotManager(tmp_path)))  # type: ignore[arg-type]

    assert final_state.repair_count == 2
    assert len(prompts_seen) == 2
    # Attempt 2 prompt includes reduced attempt 2 failure and NOT attempt 1 failure or passing-dot noise
    second_prompt = prompts_seen[1].messages[0].content
    assert "UNIQUE_ATTEMPT_MARKER_2" in second_prompt
    assert "UNIQUE_ATTEMPT_MARKER_1" not in second_prompt
    assert ("." * 100) not in second_prompt
