"""Tests for Harness Phase 6: /undo, /rewind, git safety ref, headless relay ask, and crash-safe resume."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from Relay.agent.loop import ToolExecutionContext
from Relay.agent.messages import deserialize_from_storage, validate_and_repair_history
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.cli.app import app
from Relay.config.schemas import RootConfig
from Relay.providers.base import UsageInfo
from Relay.providers.testing import FakeProvider, ScriptedTurn
from Relay.security.approval import ApprovalHandler
from Relay.security.permissions import PermissionAction, PermissionManager
from Relay.security.snapshots import SnapshotManager
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore
from Relay.tools.filesystem import WriteFileTool
from Relay.tools.patch import EditFileTool


def _make_ctx(tmp_path: Path, cfg: RootConfig | None = None) -> tuple[RootConfig, AppContext, AgentRuntime]:
    config = cfg or RootConfig()
    db = Database(tmp_path / ".relay" / "relay_test.db")
    db.run_migrations()
    config.storage.database_path = str(db.db_path)
    app_ctx = AppContext(
        config=config,
        workspace_root=tmp_path,
        db=db,
        session_store=SessionStore(db),
        event_store=EventStore(db),
    )
    rt = AgentRuntime(
        app_context=app_ctx,
        permission_manager=PermissionManager(mode="full-auto", workspace_root=tmp_path),
    )
    return config, app_ctx, rt


def test_undo_crlf_new_file_deleted_file_and_external_conflict_refusal(tmp_path: Path):
    _, app_ctx, rt = _make_ctx(tmp_path)
    state = rt.create_session(provider="fake", model="fake-model")

    # Seed CRLF file before turn 1
    win_file = tmp_path / "crlf_script.py"
    orig_bytes = b"def greet():\r\n    return 'hi'\r\n"
    win_file.write_bytes(orig_bytes)

    ctx_turn1 = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id=state.session_id,
        session_store=app_ctx.session_store,
        snapshots=SnapshotManager(tmp_path),
        turn_number=1,
    )
    edit_tool = EditFileTool()
    write_tool = WriteFileTool()

    res_edit = edit_tool.run(
        {"path": "crlf_script.py", "old_str": "return 'hi'", "new_str": "return 'hello'"},
        ctx_turn1,
    )
    assert res_edit.success
    assert win_file.read_bytes() == b"def greet():\r\n    return 'hello'\r\n"

    # Newly created file in turn 1
    new_file = tmp_path / "created_in_t1.py"
    res_new = write_tool.run({"path": "created_in_t1.py", "content": "x = 42\n"}, ctx_turn1)
    assert res_new.success
    assert new_file.is_file()

    # External edit blocks undo cleanly unless force=True
    new_file.write_text("x = 999  # user edited externally\n", encoding="utf-8")
    blocked = rt.undo_last_turn(state.session_id, force=False)
    assert blocked.ok is False
    assert any(c["path"] == "created_in_t1.py" for c in blocked.conflicts)
    assert win_file.read_bytes() == b"def greet():\r\n    return 'hello'\r\n"

    # Undo with force=True reverts CRLF byte-for-byte and deletes newly created file
    forced = rt.undo_last_turn(state.session_id, force=True)
    assert forced.ok is True
    assert "crlf_script.py" in forced.reverted_files
    assert "created_in_t1.py" in forced.deleted_files
    assert win_file.read_bytes() == orig_bytes
    assert not new_file.exists()

    # Deleted file restoration: edit in turn 2, file gets removed externally, force=True restores before_hash bytes
    ctx_turn2 = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id=state.session_id,
        session_store=app_ctx.session_store,
        snapshots=SnapshotManager(tmp_path),
        turn_number=2,
    )
    res_edit2 = edit_tool.run(
        {"path": "crlf_script.py", "old_str": "return 'hi'", "new_str": "return 'v2'"},
        ctx_turn2,
    )
    assert res_edit2.success
    win_file.unlink()
    assert not win_file.exists()

    refused_del = rt.undo_last_turn(state.session_id, force=False)
    assert refused_del.ok is False
    restored_del = rt.undo_last_turn(state.session_id, force=True)
    assert restored_del.ok is True
    assert win_file.read_bytes() == orig_bytes


def test_rewind_to_turn_preserves_rewound_rows_and_truncates_active_history(tmp_path: Path):
    _, app_ctx, rt = _make_ctx(tmp_path)
    state = rt.create_session(provider="fake", model="fake-model")
    snap = SnapshotManager(tmp_path)

    target = tmp_path / "mod.py"
    target.write_text("v = 1\n", encoding="utf-8")

    # Turn 1 messages + edit
    app_ctx.session_store.append_message(state.session_id, "user", "Turn 1: set v = 2")
    app_ctx.session_store.append_message(state.session_id, "assistant", "Done turn 1.")
    ctx1 = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id=state.session_id,
        session_store=app_ctx.session_store,
        snapshots=snap,
        turn_number=1,
    )
    EditFileTool().run({"path": "mod.py", "old_str": "v = 1", "new_str": "v = 2"}, ctx1)

    # Turn 2 messages + edit
    app_ctx.session_store.append_message(state.session_id, "user", "Turn 2: set v = 3")
    app_ctx.session_store.append_message(state.session_id, "assistant", "Done turn 2.")
    ctx2 = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id=state.session_id,
        session_store=app_ctx.session_store,
        snapshots=snap,
        turn_number=2,
    )
    EditFileTool().run({"path": "mod.py", "old_str": "v = 2", "new_str": "v = 3"}, ctx2)
    assert target.read_text(encoding="utf-8") == "v = 3\n"

    # Rewind to before turn 2 -> file reverts to v = 2, turn 2 messages flagged rewound=1
    report = rt.rewind_to_turn(state.session_id, target_turn=2, state=state)
    assert report.ok is True
    assert report.rewound_messages == 2
    assert target.read_text(encoding="utf-8") == "v = 2\n"

    active_msgs = app_ctx.session_store.get_messages(state.session_id, include_rewound=False)
    all_msgs = app_ctx.session_store.get_messages(state.session_id, include_rewound=True)
    assert len(active_msgs) == 2
    assert len(all_msgs) == 4
    assert [m["rewound"] for m in all_msgs] == [0, 0, 1, 1]

    resumed = rt.resume_session(state.session_id)
    assert len(resumed.messages) == 2
    assert resumed.turn_count == 1


def test_cli_relay_undo_command(tmp_path: Path):
    _, app_ctx, rt = _make_ctx(tmp_path)
    state = rt.create_session(provider="fake", model="fake-model")
    f = tmp_path / "item.txt"
    f.write_text("before\n", encoding="utf-8")
    ctx1 = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id=state.session_id,
        session_store=app_ctx.session_store,
        snapshots=SnapshotManager(tmp_path),
        turn_number=1,
    )
    WriteFileTool().run({"path": "item.txt", "content": "after\n"}, ctx1)
    assert f.read_text(encoding="utf-8") == "after\n"

    runner = CliRunner()
    with patch("Relay.cli.commands.create_app_context", return_value=app_ctx):
        res = runner.invoke(app, ["undo", "--session", state.session_id, "--workspace", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert f.read_text(encoding="utf-8") == "before\n"


@pytest.mark.asyncio
async def test_git_safety_ref_created_on_clean_repo_first_mutation(tmp_path: Path):
    if shutil.which("git") is None:
        pytest.skip("git not installed")

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True, capture_output=True)
    target = tmp_path / "app.py"
    target.write_text("v = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    cfg = RootConfig()
    cfg.workspace.git_safety_ref = True
    cfg.permission_mode = "full-auto"
    _, app_ctx, rt = _make_ctx(tmp_path, cfg=cfg)
    state = rt.create_session(provider="fake", model="fake-model")

    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "edit_file",
                        "arguments": '{"path": "app.py", "old_str": "v = 1", "new_str": "v = 2"}',
                    }
                ]
            ),
            ScriptedTurn(text="Updated app.py cleanly."),
        ]
    )
    from Relay.agent.loop import AgentLoop

    loop = AgentLoop(
        provider=fake,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt="System.",
    )
    _ = [ev async for ev in loop.run_turn(state, "Bump v to 2")]
    expected_ref = f"refs/relay/{state.session_id}/start"
    assert state.git_safety_ref == expected_ref
    verify = subprocess.run(["git", "rev-parse", expected_ref], cwd=tmp_path, capture_output=True, text=True)
    assert verify.returncode == 0
    assert "git_safety_ref" in rt.summarize_changes(state)


def test_permission_allow_and_deny_rules_structural_matching(tmp_path: Path):
    pm = PermissionManager(
        workspace_root=tmp_path,
        mode="ask",
        allow_rules=["pytest *", "write_file:src/*"],
        deny_rules=["*.env", "run_command:pytest --danger*"],
    )
    # Allowed structurally
    assert pm.evaluate_tool("run_command", "execute", {"command": "pytest -q"})[0] == PermissionAction.ALLOW
    assert pm.evaluate_tool("write_file", "write", {"path": "src/app.py"})[0] == PermissionAction.ALLOW

    # Compound command with dangerous tail MUST NOT match allow rule
    assert (
        pm.evaluate_tool("run_command", "execute", {"command": "pytest -q && rm -rf /tmp/x"})[0]
        == PermissionAction.ASK
    )
    # Deny overrides allow
    assert (
        pm.evaluate_tool("run_command", "execute", {"command": "pytest --danger"})[0]
        == PermissionAction.DENY
    )
    assert pm.evaluate_tool("read_file", "read", {"path": ".env"})[0] == PermissionAction.DENY


def test_approval_handler_auto_denies_without_hanging_on_closed_stdin():
    with ApprovalHandler.headless_mode(enabled=True, suppress_console=True):
        res = ApprovalHandler.request_approval("Run shell command", "rm -rf /tmp/demo")
    assert res.approved is False
    assert res.action == "deny"


def test_headless_relay_ask_json_stream_json_and_exit_codes(tmp_path: Path):
    target = tmp_path / "code.py"
    target.write_text("a = 1\n", encoding="utf-8")
    runner = CliRunner()

    # 1. ask mode with no TTY + no allow rule -> auto-denied, exit code 3, clean JSON payload
    fake_denied = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "edit_file",
                        "arguments": '{"path": "code.py", "old_str": "a = 1", "new_str": "a = 2"}',
                    }
                ]
            ),
            ScriptedTurn(text="Could not edit code.py because approval was denied."),
        ]
    )
    with patch("Relay.agent.runtime.create_provider", return_value=fake_denied):
        res_denied = runner.invoke(
            app,
            [
                "ask",
                "--workspace",
                str(tmp_path),
                "--permission-mode",
                "ask",
                "--output-format",
                "json",
                "Edit code.py",
            ],
        )
    assert res_denied.exit_code == 3, res_denied.output
    data = json.loads(res_denied.output)
    assert len(data["denied_actions"]) == 1
    assert data["files_changed"] == []
    assert target.read_text(encoding="utf-8") == "a = 1\n"

    # 2. --allow "edit_file:*" in ask mode -> allowed after read_file, exit code 0, stream-json emits JSON lines
    fake_allowed = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[{"id": "c2_read", "name": "read_file", "arguments": '{"path": "code.py"}'}],
                usage=UsageInfo(prompt_tokens=90, completion_tokens=15),
            ),
            ScriptedTurn(
                tool_calls=[
                    {
                        "id": "c2",
                        "name": "edit_file",
                        "arguments": '{"path": "code.py", "old_str": "a = 1", "new_str": "a = 2"}',
                    }
                ],
                usage=UsageInfo(prompt_tokens=100, completion_tokens=20),
            ),
            ScriptedTurn(text="Updated a = 2.", usage=UsageInfo(prompt_tokens=110, completion_tokens=10)),
        ]
    )
    with patch("Relay.agent.runtime.create_provider", return_value=fake_allowed):
        res_stream = runner.invoke(
            app,
            [
                "ask",
                "--workspace",
                str(tmp_path),
                "--permission-mode",
                "ask",
                "--allow",
                "edit_file:*",
                "--output-format",
                "stream-json",
                "Edit code.py",
            ],
        )
    assert res_stream.exit_code == 0, res_stream.output
    lines = [json.loads(line) for line in res_stream.output.strip().splitlines() if line.strip()]
    assert any(ev["event_type"] == "file_changed" for ev in lines), ",".join(ev["event_type"] for ev in lines)
    assert any(ev["event_type"] == "turn_completed" for ev in lines)
    assert target.read_text(encoding="utf-8") == "a = 2\n"

    # 3. --max-iterations limit reached -> exit code 2
    fake_limit = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[{"id": "c_lim", "name": "read_file", "arguments": '{"path": "code.py"}'}]
            ),
            ScriptedTurn(text="Never reached"),
        ]
    )
    with patch("Relay.agent.runtime.create_provider", return_value=fake_limit):
        res_limit = runner.invoke(
            app,
            [
                "ask",
                "--workspace",
                str(tmp_path),
                "--permission-mode",
                "full-auto",
                "--max-iterations",
                "1",
                "--output-format",
                "json",
                "Loop forever",
            ],
        )
    assert res_limit.exit_code == 2, res_limit.output
    limit_json = json.loads(res_limit.output)
    assert limit_json["stop_reason"] == "max_iterations"


def test_crash_safe_resume_repairs_dangling_tool_calls(tmp_path: Path):
    _, app_ctx, rt = _make_ctx(tmp_path)
    state = rt.create_session(provider="fake", model="fake-model")

    # Simulate mid-tool crash persisted in SQLite: user + assistant(2 tool_calls) + only 1 tool result
    app_ctx.session_store.append_message(state.session_id, "user", "Fix bug")
    app_ctx.session_store.append_message(
        state.session_id,
        "assistant",
        "Inspecting files...",
        raw_payload={
            "tool_calls": [
                {"id": "call_done", "name": "read_file", "arguments": '{"path": "a.py"}'},
                {"id": "call_crashed", "name": "read_file", "arguments": '{"path": "b.py"}'},
            ]
        },
    )
    app_ctx.session_store.append_message(
        state.session_id,
        "tool",
        "content a",
        raw_payload={"tool_call_id": "call_done"},
    )

    # Strict validator catches the dangling tool_call
    raw = [deserialize_from_storage(m) for m in app_ctx.session_store.get_messages(state.session_id)]
    with pytest.raises(ValueError, match="Dangling tool call"):
        validate_and_repair_history(raw, strict=True)

    # Resume repairs dangling tool_call automatically without failing provider contracts
    resumed = rt.resume_session(state.session_id)
    assert len(resumed.messages) == 4
    repaired_tool = resumed.messages[-1]
    assert repaired_tool.role == "tool"
    assert repaired_tool.tool_call_id == "call_crashed"
    assert "interrupted" in repaired_tool.content.lower()

    # Validate repaired list strictly passes
    validated, count = validate_and_repair_history(resumed.messages, strict=True)
    assert count == 0
    assert len(validated) == 4
