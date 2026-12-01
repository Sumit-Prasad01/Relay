"""Tests for Harness Phase 3: todo_write, verify-before-finish, plan artifacts, and loop/limit handling."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from Relay.agent.loop import AgentLoop
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.cli.app import app
from Relay.cli.display import render_todo_panel
from Relay.config.loader import load_config
from Relay.context.compaction import ContextCompactor
from Relay.providers.base import ModelMessage
from Relay.providers.testing import FakeProvider, ScriptedTurn
from Relay.security.permissions import PermissionManager
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore
from Relay.tools.todo import TodoWriteTool


def _make_runtime(tmp_path: Path, mode: str = "full-auto"):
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
    perm_mgr = PermissionManager(mode=mode, workspace_root=tmp_path)
    rt = AgentRuntime(app_context=app_ctx, permission_manager=perm_mgr)
    return cfg, app_ctx, perm_mgr, rt


def test_todo_write_validation_rendering_and_compaction(tmp_path: Path):
    todos_holder: list[dict[str, str]] = []

    class Ctx:
        workspace_root = tmp_path
        todos = todos_holder

    tool = TodoWriteTool()

    # Reject >1 in_progress
    res_bad = tool.run(
        {
            "todos": [
                {"id": "1", "content": "Step A", "status": "in_progress"},
                {"id": "2", "content": "Step B", "status": "in_progress"},
            ]
        },
        Ctx(),
    )
    assert res_bad.success is False
    assert "at most 1" in res_bad.content

    # Reject duplicate ids
    res_dup = tool.run(
        {
            "todos": [
                {"id": "1", "content": "Step A", "status": "pending"},
                {"id": "1", "content": "Step B", "status": "completed"},
            ]
        },
        Ctx(),
    )
    assert res_dup.success is False

    # Valid update
    res_ok = tool.run(
        {
            "todos": [
                {"id": "1", "content": "Inspect calculator", "status": "completed"},
                {"id": "2", "content": "Fix bug", "status": "in_progress"},
                {"id": "3", "content": "Run pytest", "status": "pending"},
            ]
        },
        Ctx(),
    )
    assert res_ok.success is True
    assert len(todos_holder) == 3

    # CLI panel renders cleanly
    buf = StringIO()
    render_todo_panel(todos_holder, target_console=Console(file=buf, force_terminal=False, width=100))
    rendered = buf.getvalue()
    assert "Inspect calculator" in rendered
    assert "Fix bug" in rendered

    # Compaction preserves todo state
    msgs = [
        ModelMessage(role="system", content="System"),
        ModelMessage(role="user", content="Fix calculator"),
        ModelMessage(role="assistant", content="Working..."),
        ModelMessage(role="user", content="Continue"),
        ModelMessage(role="assistant", content="Ok"),
    ]
    compacted = ContextCompactor.compact(msgs, cut_index=3, todos=todos_holder)
    summary_text = compacted[1].content
    assert "Fix bug" in summary_text
    assert "Run pytest" in summary_text


@pytest.mark.asyncio
async def test_todo_persistence_and_verify_before_finish_nudge(tmp_path: Path):
    (tmp_path / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (tmp_path / "test_app.py").write_text("from app import add\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n[tool.pytest.ini_options]\ntestpaths=['.']\n", encoding="utf-8")

    cfg, app_ctx, _, rt = _make_runtime(tmp_path, mode="full-auto")
    state = rt.create_session(provider="fake", model="fake-model")

    # Model updates todos, edits app.py, tries to finish WITHOUT running tests or completing todo #2,
    # receives ONE nudge, then runs tests and updates todo #2.
    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    {
                        "id": "t1",
                        "name": "todo_write",
                        "arguments": json.dumps(
                            {
                                "todos": [
                                    {"id": "1", "content": "Fix add", "status": "in_progress"},
                                    {"id": "2", "content": "Run tests", "status": "pending"},
                                ]
                            }
                        ),
                    },
                    {
                        "id": "t2",
                        "name": "edit_file",
                        "arguments": json.dumps(
                            {
                                "path": "app.py",
                                "old_str": "return a - b",
                                "new_str": "return a + b",
                            }
                        ),
                    },
                ]
            ),
            # Model tries to stop without running tests -> triggers verify_before_finish nudge
            ScriptedTurn(text="All fixed!"),
            # After nudge, model runs tests and finishes todo
            ScriptedTurn(
                tool_calls=[
                    {"id": "t3", "name": "run_tests", "arguments": '{"command": "python -m pytest -q"}'},
                    {
                        "id": "t4",
                        "name": "todo_write",
                        "arguments": json.dumps(
                            {
                                "todos": [
                                    {"id": "1", "content": "Fix add", "status": "completed"},
                                    {"id": "2", "content": "Run tests", "status": "completed"},
                                ]
                            }
                        ),
                    },
                ]
            ),
            ScriptedTurn(text="Verified tests pass and all todos completed."),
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
    events = [ev async for ev in loop.run_turn(state, "Fix add() and verify")]

    nudges = [e for e in events if e.event_type == "nudge"]
    assert len(nudges) == 1
    assert "have not run tests" in (nudges[0].message or "")
    assert "pending or in-progress todo" in (nudges[0].message or "")
    assert any(e.event_type == "todo_updated" for e in events)
    assert any(e.event_type == "turn_completed" for e in events)

    # Todos persisted across resume_session
    resumed = rt.resume_session(state.session_id)
    assert len(resumed.todos) == 2
    assert all(t["status"] == "completed" for t in resumed.todos)


@pytest.mark.asyncio
async def test_verify_nudge_fires_at_most_once_and_off_in_plan_mode(tmp_path: Path):
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "test_app.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")

    # 1. Even if model ignores the nudge, verify_before_finish fires AT MOST ONCE per turn
    cfg, app_ctx, _, rt = _make_runtime(tmp_path, mode="full-auto")
    state = rt.create_session(provider="fake", model="fake-model")
    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    {
                        "id": "e1",
                        "name": "edit_file",
                        "arguments": '{"path": "app.py", "old_str": "x = 1", "new_str": "x = 2"}',
                    }
                ]
            ),
            ScriptedTurn(text="Stopping early."),
            ScriptedTurn(text="Still stopping without running tests."),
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
    events = [ev async for ev in loop.run_turn(state, "Change x")]
    assert len([e for e in events if e.event_type == "nudge"]) == 1
    assert any(e.event_type == "turn_completed" for e in events)

    # 2. Plan mode never nudges even with open todos, and saves .relay/plans/<session>.md
    cfg_p, ctx_p, _, rt_p = _make_runtime(tmp_path, mode="plan")
    state_p = rt_p.create_session(provider="fake", model="fake-model")
    fake_p = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    {
                        "id": "p1",
                        "name": "todo_write",
                        "arguments": json.dumps([{"id": "1", "content": "Plan step", "status": "pending"}])
                        if False
                        else json.dumps({"todos": [{"id": "1", "content": "Plan step", "status": "pending"}]}),
                    }
                ]
            ),
            ScriptedTurn(text="1. Inspect app.py\n2. Update x\n3. Run pytest"),
        ]
    )
    loop_p = AgentLoop(
        provider=fake_p,
        tool_registry=rt_p.tool_registry,
        context_builder=rt_p.context_builder,
        session_store=ctx_p.session_store,
        event_store=ctx_p.event_store,
        config=cfg_p,
        base_system_prompt=rt_p.base_system_prompt,
    )
    events_p = [ev async for ev in loop_p.run_turn(state_p, "Create a plan")]
    assert not any(e.event_type == "nudge" for e in events_p)
    saved_events = [e for e in events_p if e.event_type == "plan_saved"]
    assert len(saved_events) == 1
    plan_file = tmp_path / ".relay" / "plans" / f"{state_p.session_id}.md"
    assert plan_file.is_file()
    assert "Inspect app.py" in plan_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_no_progress_loop_detection_and_near_limit_wrap_up(tmp_path: Path):
    cfg, app_ctx, _, rt = _make_runtime(tmp_path, mode="full-auto")
    cfg.agent.no_progress_max_iterations = 3
    cfg.agent.max_iterations = 10

    state = rt.create_session(provider="fake", model="fake-model")
    # Alternate two distinct ask_user calls (not in read_cache) repeatedly with zero file changes
    fake_loop = FakeProvider(
        turns=[
            ScriptedTurn(tool_calls=[{"id": "a1", "name": "ask_user", "arguments": '{"question": "Q1?"}'}]),
            ScriptedTurn(tool_calls=[{"id": "a2", "name": "ask_user", "arguments": '{"question": "Q2?"}'}]),
            ScriptedTurn(tool_calls=[{"id": "a3", "name": "ask_user", "arguments": '{"question": "Q1?"}'}]),
            ScriptedTurn(tool_calls=[{"id": "a4", "name": "ask_user", "arguments": '{"question": "Q2?"}'}]),
            ScriptedTurn(tool_calls=[{"id": "a5", "name": "ask_user", "arguments": '{"question": "Q1?"}'}]),
            ScriptedTurn(text="Should halt before here."),
        ]
    )
    loop = AgentLoop(
        provider=fake_loop,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt=rt.base_system_prompt,
    )
    events = [ev async for ev in loop.run_turn(state, "Looping task")]
    stops = [e for e in events if e.event_type == "stop_condition_met"]
    assert len(stops) == 1
    assert stops[0].metadata["reason"] == "no_progress_loop"
    assert "summary" in stops[0].metadata
    assert f"relay --resume {state.session_id}" in (stops[0].message or "")

    # Near-limit wrap-up nudge fires before hitting max_iterations
    cfg2, ctx2, _, rt2 = _make_runtime(tmp_path, mode="full-auto")
    cfg2.agent.max_iterations = 4
    cfg2.agent.wrap_up_before_limit_iterations = 2
    cfg2.agent.no_progress_max_iterations = 0
    state2 = rt2.create_session(provider="fake", model="fake-model")
    fake_wrap = FakeProvider(
        turns=[
            ScriptedTurn(tool_calls=[{"id": "w1", "name": "get_environment", "arguments": "{}"}]),
            ScriptedTurn(tool_calls=[{"id": "w2", "name": "list_files", "arguments": '{"path": "."}'}]),
            ScriptedTurn(text="Wrapped up cleanly before hitting the limit."),
        ]
    )
    loop2 = AgentLoop(
        provider=fake_wrap,
        tool_registry=rt2.tool_registry,
        context_builder=rt2.context_builder,
        session_store=ctx2.session_store,
        event_store=ctx2.event_store,
        config=cfg2,
        base_system_prompt=rt2.base_system_prompt,
    )
    events2 = [ev async for ev in loop2.run_turn(state2, "Do bounded work")]
    limit_nudges = [
        e for e in events2 if e.event_type == "nudge" and e.metadata.get("reason") == "limit_approaching"
    ]
    assert len(limit_nudges) == 1
    assert any(e.event_type == "turn_completed" for e in events2)


def test_cli_ask_from_plan_records_approval_and_executes(tmp_path: Path):
    plan_file = tmp_path / ".relay" / "plans" / "sample_plan.md"
    plan_file.parent.mkdir(parents=True, exist_ok=True)
    plan_file.write_text("# Plan\n1. Inspect workspace\n2. Finish\n", encoding="utf-8")

    db_file = tmp_path / "cli_plan.db"
    (tmp_path / ".relay" / "config.toml").write_text(
        f'permission_mode = "plan"\n\n[storage]\ndatabase_path = "{db_file.as_posix()}"\n',
        encoding="utf-8",
    )

    fake = FakeProvider(turns=[ScriptedTurn(text="Executed the approved plan.")])
    runner = CliRunner()
    with patch("Relay.agent.runtime.create_provider", return_value=fake):
        res = runner.invoke(
            app,
            ["ask", "--workspace", str(tmp_path), "--from-plan", str(plan_file)],
        )

    assert res.exit_code == 0, res.output
    assert "Executed the approved plan." in res.output

    db = Database(db_file)
    db.run_migrations()
    store = SessionStore(db)
    sessions = store.list_sessions(workspace=tmp_path)
    assert len(sessions) == 1
    approvals = store.get_approvals(sessions[0]["id"])
    assert len(approvals) == 1
    assert approvals[0]["decision"] == "allow"
    assert "execute_plan:" in approvals[0]["action"]
