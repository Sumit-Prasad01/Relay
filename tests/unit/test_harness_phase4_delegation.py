"""Tests for Harness Phase 4: on-demand subagent delegation, isolation, safety, and accounting."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from Relay.agent.loop import AgentLoop, ToolExecutionContext
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.cli import commands as cli_commands
from Relay.config.loader import load_config
from Relay.context.tokenizer import TokenEstimator
from Relay.providers.base import ModelEvent, ModelRequest, ModelResponse, ToolCall, UsageInfo
from Relay.providers.testing import FakeProvider, ScriptedTurn
from Relay.security.approval import ApprovalHandler, ApprovalResult
from Relay.security.permissions import PermissionManager
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore
from Relay.tools.delegate import DelegateTool


def _make_runtime(tmp_path: Path, mode: str = "ask"):
    cfg = load_config(workspace_root=tmp_path)
    cfg.permission_mode = mode
    db = Database(tmp_path / "state.db")
    db.run_migrations()
    app_ctx = AppContext(
        config=cfg,
        workspace_root=tmp_path,
        db=db,
        session_store=SessionStore(db),
        event_store=EventStore(db),
    )
    rt = AgentRuntime(app_context=app_ctx, permission_manager=PermissionManager(tmp_path, mode=mode))
    return cfg, app_ctx, rt


@pytest.mark.asyncio
async def test_delegate_runs_isolated_child_loop_keeps_parent_clean_and_aggregates_tokens(tmp_path: Path):
    (tmp_path / "secret_notes.py").write_text(
        "INTERNAL_SYMBOL_TRACE = 'ONLY_SUBAGENT_READ_THIS_BODY'\n",
        encoding="utf-8",
    )
    cfg, app_ctx, rt = _make_runtime(tmp_path, mode="ask")
    state = rt.create_session(provider="fake", model="fake-model")

    # Turn 1: parent delegates to analyst
    # Turn 2 (child): analyst reads secret_notes.py
    # Turn 3 (child): analyst finishes with concise summary
    # Turn 4 (parent): parent answers user using summary
    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    {
                        "id": "call_del_1",
                        "name": "delegate",
                        "arguments": '{"role": "analyst", "task": "Inspect secret_notes.py"}',
                    }
                ],
                prompt_tokens=100,
                completion_tokens=20,
            ),
            ScriptedTurn(
                tool_calls=[
                    {
                        "id": "child_read_1",
                        "name": "read_file",
                        "arguments": '{"path": "secret_notes.py"}',
                    }
                ],
                prompt_tokens=60,
                completion_tokens=15,
            ),
            ScriptedTurn(
                text="Found INTERNAL_SYMBOL_TRACE defined in secret_notes.py:1.",
                prompt_tokens=90,
                completion_tokens=25,
            ),
            ScriptedTurn(
                text="The analyst located INTERNAL_SYMBOL_TRACE in secret_notes.py.",
                prompt_tokens=150,
                completion_tokens=30,
            ),
        ]
    )

    loop = AgentLoop(
        provider=fake,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt=rt.base_system_prompt,
    )

    events = [ev async for ev in loop.run_turn(state, "Find where INTERNAL_SYMBOL_TRACE is defined.")]
    ev_types = [e.event_type for e in events]
    assert "subagent_started" in ev_types
    assert "subagent_completed" in ev_types

    # Parent history must contain only the bounded summary, NOT child's raw read_file output
    parent_serialized = "\n".join(m.content or "" for m in state.messages)
    assert "Found INTERNAL_SYMBOL_TRACE defined in secret_notes.py:1." in parent_serialized
    assert "ONLY_SUBAGENT_READ_THIS_BODY" not in parent_serialized

    # Child session recorded in SQLite with parent linkage and its own messages
    children = app_ctx.session_store.list_child_sessions(state.session_id)
    assert len(children) == 1
    assert children[0]["role"] == "analyst"
    assert children[0]["correlation_id"] == "call_del_1"
    child_msgs = app_ctx.session_store.get_messages(children[0]["id"])
    assert any("ONLY_SUBAGENT_READ_THIS_BODY" in (m.get("content") or "") for m in child_msgs)

    # Parent + subagent token accounting (parent usage_update events + subagent_completed metadata)
    completed_ev = [e for e in events if e.event_type == "subagent_completed"][0]
    sub_p = int(completed_ev.metadata["prompt_tokens"])
    sub_c = int(completed_ev.metadata["completion_tokens"])
    parent_p = sum(e.usage.prompt_tokens for e in events if e.event_type == "usage_update" and e.usage)
    parent_c = sum(e.usage.completion_tokens for e in events if e.event_type == "usage_update" and e.usage)
    assert sub_p > 0 and sub_c > 0
    assert parent_p > 0 and parent_c > 0
    assert state.subagent_runs_count == 1
    assert state.subagent_prompt_tokens_used == sub_p
    assert state.subagent_completion_tokens_used == sub_c
    assert state.subagent_total_tokens_used == sub_p + sub_c
    assert state.prompt_tokens_used == parent_p + sub_p
    assert state.completion_tokens_used == parent_c + sub_c
    assert state.total_tokens_used == parent_p + parent_c + sub_p + sub_c

    # Resume preserves subagent accounting totals
    resumed = rt.resume_session(state.session_id)
    assert resumed.subagent_runs_count == 1
    assert resumed.subagent_total_tokens_used == sub_p + sub_c


@pytest.mark.asyncio
async def test_subagent_summary_is_strictly_capped(tmp_path: Path):
    cfg, app_ctx, rt = _make_runtime(tmp_path, mode="ask")
    cfg.agent.subagent_summary_max_tokens = 200
    state = rt.create_session(provider="fake", model="fake-model")

    verbose_output = "LINE_DATA " + ("alpha beta gamma delta " * 250)
    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    {"id": "del_cap", "name": "delegate", "arguments": '{"role": "analyst", "task": "Summarize"}'}
                ]
            ),
            ScriptedTurn(text=verbose_output),
            ScriptedTurn(text="Done."),
        ]
    )
    loop = AgentLoop(
        provider=fake,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt=rt.base_system_prompt,
    )
    async for _ in loop.run_turn(state, "Summarize repo"):
        pass

    tool_msgs = [m for m in state.messages if m.role == "tool"]
    assert len(tool_msgs) == 1
    assert TokenEstimator.estimate_text(tool_msgs[0].content) <= 230


@pytest.mark.asyncio
async def test_readonly_subagent_cannot_write_and_depth2_delegation_is_rejected(tmp_path: Path):
    cfg, app_ctx, rt = _make_runtime(tmp_path, mode="full-auto")
    state = rt.create_session(provider="fake", model="fake-model")

    # Scripted analyst attempts disallowed write_file AND disallowed depth-2 delegate
    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    {"id": "del_safety", "name": "delegate", "arguments": '{"role": "analyst", "task": "Analyze safely"}'}
                ]
            ),
            ScriptedTurn(
                tool_calls=[
                    {
                        "id": "bad_write",
                        "name": "write_file",
                        "arguments": '{"path": "pwned.txt", "content": "hacked"}',
                    },
                    {
                        "id": "bad_nested",
                        "name": "delegate",
                        "arguments": '{"role": "reviewer", "task": "Nested call"}',
                    },
                ]
            ),
            ScriptedTurn(text="Blocked both write and nested delegate."),
            ScriptedTurn(text="Finished."),
        ]
    )
    loop = AgentLoop(
        provider=fake,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt=rt.base_system_prompt,
    )
    async for _ in loop.run_turn(state, "Run safety check"):
        pass

    # 1. File was never written
    assert not (tmp_path / "pwned.txt").exists()

    # 2. Child ModelRequest never exposed 'delegate' or 'write_file' in tool schemas
    child_req = fake.requests[1]
    child_tool_names = {t.name for t in (child_req.tools or [])}
    assert "delegate" not in child_tool_names
    assert "write_file" not in child_tool_names

    # 3. Direct depth-2 invocation on DelegateTool fails explicitly with permission_denied
    tool = DelegateTool()
    depth_ctx = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id="child-1",
        session_store=None,  # type: ignore[arg-type]
        snapshots=None,  # type: ignore[arg-type]
        delegation_depth=1,
    )
    direct_res = tool.run({"role": "analyst", "task": "Nested attempt"}, depth_ctx)
    assert direct_res.success is False
    assert direct_res.error == "permission_denied"

    # 4. Parent in 'plan' mode blocks non-read-only 'tester' delegation
    plan_ctx = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id="plan-1",
        session_store=None,  # type: ignore[arg-type]
        snapshots=None,  # type: ignore[arg-type]
        permission_mode="plan",
        delegation_depth=0,
    )
    plan_tester_res = tool.run({"role": "tester", "task": "Run tests"}, plan_ctx)
    assert plan_tester_res.success is False
    assert plan_tester_res.error == "permission_denied"


@pytest.mark.asyncio
async def test_parallel_readonly_delegates_concurrent_and_bounded_by_semaphore(tmp_path: Path):
    cfg, app_ctx, rt = _make_runtime(tmp_path, mode="ask")
    cfg.agent.max_parallel_subagents = 2
    state = rt.create_session(provider="fake", model="fake-model")

    active_children = 0
    max_seen = 0

    class _ConcurrentDelegateProvider:
        name = "fake-concurrent"

        async def stream(self, request: ModelRequest):
            nonlocal active_children, max_seen
            first_user = next((m.content for m in request.messages if m.role == "user"), "")
            if first_user.startswith("Task:"):
                active_children += 1
                max_seen = max(max_seen, active_children)
                await asyncio.sleep(0.05)
                active_children -= 1
                yield ModelEvent(event_type="text_delta", text_delta=f"Child done: {first_user[:30]}")
                yield ModelEvent(
                    event_type="completion",
                    finish_reason="stop",
                    usage=UsageInfo(prompt_tokens=20, completion_tokens=10, total_tokens=30),
                )
                return

            has_tool_results = any(m.role == "tool" for m in request.messages)
            if not has_tool_results:
                for idx, role in enumerate(["analyst", "reviewer", "analyst"], start=1):
                    yield ModelEvent(
                        event_type="tool_call_delta",
                        tool_call=ToolCall(
                            id=f"c_{idx}",
                            name="delegate",
                            arguments=f'{{"role": "{role}", "task": "Subtask {idx}"}}',
                        ),
                    )
                yield ModelEvent(
                    event_type="completion",
                    finish_reason="tool_calls",
                    usage=UsageInfo(prompt_tokens=40, completion_tokens=15, total_tokens=55),
                )
            else:
                yield ModelEvent(event_type="text_delta", text_delta="All 3 delegated subtasks finished.")
                yield ModelEvent(
                    event_type="completion",
                    finish_reason="stop",
                    usage=UsageInfo(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                )

        async def generate(self, request: ModelRequest) -> ModelResponse:
            raise NotImplementedError

    loop = AgentLoop(
        provider=_ConcurrentDelegateProvider(),  # type: ignore[arg-type]
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt=rt.base_system_prompt,
    )
    async for _ in loop.run_turn(state, "Run 3 read-only subagents"):
        pass

    # Concurrency occurred (>1) and obeyed max_parallel_subagents = 2 ceiling
    assert max_seen == 2
    assert state.subagent_runs_count == 3
    assert state.subagent_total_tokens_used == 90


@pytest.mark.asyncio
async def test_subagent_approval_prompt_identifies_role_and_cli_status_renders_subagent_spend(tmp_path: Path):
    cfg, app_ctx, rt = _make_runtime(tmp_path, mode="ask")
    state = rt.create_session(provider="fake", model="fake-model")

    # Tester runs a mutating command under ask mode -> triggers approval prompt identifying subagent role
    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[{"id": "del_t", "name": "delegate", "arguments": '{"role": "tester", "task": "Run pytest"}'}]
            ),
            ScriptedTurn(
                tool_calls=[{"id": "t_cmd", "name": "run_command", "arguments": '{"command": "pytest --version"}'}]
            ),
            ScriptedTurn(text="Tester verified pytest."),
            ScriptedTurn(text="Done."),
        ]
    )
    approval_reasons: list[str] = []

    def deny_with_capture(reason, target=None):
        approval_reasons.append(reason)
        return ApprovalResult(approved=False, action="deny")

    loop = AgentLoop(
        provider=fake,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt=rt.base_system_prompt,
    )
    with patch.object(ApprovalHandler, "request_approval", side_effect=deny_with_capture):
        async for _ in loop.run_turn(state, "Delegate tests to tester"):
            pass

    assert len(approval_reasons) == 1
    assert "[Subagent: tester]" in approval_reasons[0]

    # Verify /status shows Subagent Spend line
    mock_repl = MagicMock()
    mock_repl.prompt.side_effect = ["/status", "/quit"]
    printed: list[str] = []

    with patch(
        "Relay.cli.commands.prompt_credentials_interactive",
        return_value=("groq", "llama-3.3-70b-versatile", "gsk-test"),
    ), patch("Relay.cli.commands.save_provider_credential"), patch(
        "Relay.cli.commands.print_session_card"
    ), patch("prompt_toolkit.PromptSession", return_value=mock_repl), patch(
        "Relay.cli.commands.console.print",
        side_effect=lambda *a, **k: printed.append(
            " ".join(str(getattr(x, "renderable", x)) for x in a)
        ),
    ):
        cli_commands.interactive_session(workspace=tmp_path)

    rendered = "\n".join(printed)
    assert "Subagent Spend" in rendered
