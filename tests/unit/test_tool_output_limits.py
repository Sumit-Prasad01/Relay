"""Unit tests for Token Plan Phase 2: tool output truncation and full SQLite retention."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from Relay.agent.loop import AgentLoop
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.config.loader import load_config
from Relay.config.schemas import ToolLimitsConfig
from Relay.context.ignore import IgnoreRules
from Relay.providers.base import UsageInfo
from Relay.providers.testing import FakeProvider, ScriptedTurn
from Relay.security.permissions import PermissionManager
from Relay.security.sandbox import ExecutionResult
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore
from Relay.tools.base import ToolResult
from Relay.tools.filesystem import ListFilesTool, ReadFileTool
from Relay.tools.git import GitDiffTool, GitLogTool
from Relay.tools.output_limits import (
    cap_line_width,
    looks_like_test_command,
    reduce_test_output,
    truncate_lines,
    truncate_middle,
)
from Relay.tools.search import SearchCodeTool
from Relay.tools.terminal import RunCommandTool
from Relay.tools.tests import RunTestsTool


class MockContext:
    def __init__(self, workspace_root: Path, tool_limits: ToolLimitsConfig | None = None):
        self.workspace_root = workspace_root
        self.tool_limits = tool_limits or ToolLimitsConfig()


def test_output_limits_helpers():
    long_line = "x" * 500
    capped = cap_line_width(long_line, max_width=100)
    assert len(capped) < 150
    assert "[+400 chars]" in capped

    mid = truncate_middle("A" * 2000, max_chars=400)
    assert mid.truncated is True
    assert len(mid.text) <= 450
    assert "omitted" in mid.text

    many_lines = "\n".join(
        [f"line {i}" if i != 50 else "AssertionError: critical bug here" for i in range(120)]
    )
    line_res = truncate_lines(many_lines, max_lines=30, head=10, tail=10, preserve_error_lines=True)
    assert line_res.truncated is True
    assert "AssertionError: critical bug here" in line_res.text
    assert "omitted" in line_res.text


def test_reduce_pytest_output_50_failures_and_generic_fallback():
    blocks = ["============================= test session starts ============================="]
    blocks.append("." * 400)
    blocks.append("================================== FAILURES ===================================")
    for i in range(50):
        blocks.append(f"________________________________ test_case_{i} _________________________________")
        for j in range(80):
            blocks.append(f"    trace line {j} padding")
        blocks.append(f"E   AssertionError: expected {i} != {i + 1}")
    blocks.append("=========================== short test summary info ===========================")
    for i in range(50):
        blocks.append(f"FAILED test_mod.py::test_case_{i} - AssertionError")
    blocks.append("======================== 50 failed, 100 passed in 2.50s =======================")
    pytest_raw = "\n".join(blocks)

    res = reduce_test_output(pytest_raw, max_chars=12_000)
    assert res.truncated is True
    assert len(res.text) <= 12_500
    assert "FAILURES" in res.text
    assert "50 failed, 100 passed" in res.text

    generic_lines = [f"TRACE_{i:04d}: ok" for i in range(2500)]
    generic_lines.append("ERROR: connection refused on port 5432")
    generic_lines.append("final summary line")
    generic_raw = "\n".join(generic_lines)
    gen_res = reduce_test_output(generic_raw, max_chars=8_000)
    assert gen_res.truncated is True
    assert "ERROR: connection refused" in gen_res.text
    assert "final summary line" in gen_res.text
    assert "TRACE_0010" not in gen_res.text
    assert looks_like_test_command("python -m pytest -q") is True
    assert looks_like_test_command("echo hello") is False


def test_read_file_default_limit_minified_and_disable_flag(tmp_path: Path):
    big_file = tmp_path / "big.py"
    big_file.write_text("\n".join(f"line_{i} = {i}" for i in range(400)), encoding="utf-8")

    tool = ReadFileTool()
    ctx = MockContext(tmp_path)
    res = tool.run({"path": "big.py"}, ctx)
    assert res.success is True
    assert "[lines 1-250 of 400; use offset=251 to read more]" in res.content
    assert res.metadata.get("truncated") is True
    assert res.raw_content is not None
    assert "  400 | line_399 = 399" in res.raw_content

    # Disabled limits returns all 400 lines without truncation
    disabled_ctx = MockContext(tmp_path, ToolLimitsConfig(enabled=False))
    res_full = tool.run({"path": "big.py"}, disabled_ctx)
    assert "  400 | line_399 = 399" in res_full.content
    assert not res_full.metadata.get("truncated")

    # Minified detection without explicit offset/limit
    min_file = tmp_path / "bundle.js"
    min_file.write_text("var a=1;" * 400, encoding="utf-8")
    res_min = tool.run({"path": "bundle.js"}, ctx)
    assert res_min.success is True
    assert "minified" in res_min.content.lower()
    assert res_min.metadata.get("reason") == "minified"

    # Explicit range still allows inspecting minified file
    res_min_explicit = tool.run({"path": "bundle.js", "offset": 1, "limit": 1}, ctx)
    assert res_min_explicit.success is True
    assert "var a=1;" in res_min_explicit.content


def test_list_files_and_search_code_caps_and_ignore_rules(tmp_path: Path):
    for i in range(25):
        (tmp_path / f"f_{i:02d}.py").write_text(f"TARGET_TOKEN = {i}\n", encoding="utf-8")
    (tmp_path / "package-lock.json").write_text("TARGET_TOKEN = lock\n", encoding="utf-8")
    (tmp_path / "app.min.js").write_text("TARGET_TOKEN = min\n", encoding="utf-8")

    rules = IgnoreRules(tmp_path)
    assert rules.is_ignored(tmp_path / "package-lock.json") is True
    assert rules.is_ignored(tmp_path / "poetry.lock") is True
    assert rules.is_ignored(tmp_path / "uv.lock") is True
    assert rules.is_ignored(tmp_path / "yarn.lock") is True
    assert rules.is_ignored(tmp_path / "app.min.js") is True

    ctx = MockContext(tmp_path, ToolLimitsConfig(list_files_max_entries=10, search_max_matches=5))
    l_res = ListFilesTool().run({"path": "."}, ctx)
    assert l_res.metadata.get("truncated") is True
    assert "more entries omitted" in l_res.content
    assert "package-lock.json" not in (l_res.raw_content or "")

    s_res = SearchCodeTool().run({"query": "TARGET_TOKEN"}, ctx)
    assert s_res.metadata.get("truncated") is True
    assert "capped at 5 matches" in s_res.content
    assert "package-lock.json" not in (s_res.raw_content or "")
    assert "app.min.js" not in (s_res.raw_content or "")


def test_run_command_run_tests_and_git_truncation(tmp_path: Path):
    ctx = MockContext(tmp_path, ToolLimitsConfig(command_max_lines=20, command_max_chars=1500, test_max_chars=1500))

    big_cmd_out = "\n".join(f"out_{i}" for i in range(100))
    fake_exec = ExecutionResult(stdout=big_cmd_out, stderr="", exit_code=0, duration_ms=12)
    with patch("Relay.security.sandbox.SandboxRunner.run", return_value=fake_exec):
        cmd_res = RunCommandTool().run({"command": "echo many"}, ctx)
    assert cmd_res.metadata.get("truncated") is True
    assert cmd_res.raw_content is not None and "out_50" in cmd_res.raw_content
    assert "omitted" in cmd_res.content

    big_test_out = "\n".join(
        ["=== FAILURES ===", "___ test_one ___", *[f"trace {i}" for i in range(150)], "E   assert 1 == 2", "=== 1 failed in 0.2s ==="]
    )
    fake_test_exec = ExecutionResult(stdout=big_test_out, stderr="", exit_code=1, duration_ms=25)
    with patch("Relay.security.sandbox.SandboxRunner.run", return_value=fake_test_exec):
        t_res = RunTestsTool().run({"command": "pytest -q"}, ctx)
    assert t_res.metadata.get("truncated") is True
    assert "1 failed" in t_res.content
    assert t_res.raw_content == fake_test_exec.output

    # GitDiffTool & GitLogTool caps
    big_diff = "\n".join(f"+added line {i} padding xxxxxxxxxxxxxxxx" for i in range(400))
    git_ctx = MockContext(tmp_path, ToolLimitsConfig(git_diff_max_chars=1000, git_log_max_commits=5))
    with patch(
        "Relay.tools.git._git_run",
        side_effect=[
            ToolResult(content=big_diff, success=True, exit_code=0),
            ToolResult(content=" file.py | 400 +++", success=True, exit_code=0),
        ],
    ):
        d_res = GitDiffTool().run({}, git_ctx)
    assert d_res.metadata.get("truncated") is True
    assert "file.py | 400 +++" in d_res.content
    assert d_res.raw_content == big_diff

    with patch("Relay.tools.git._git_run", return_value=ToolResult(content="abc init", success=True)) as mock_git:
        l_res = GitLogTool().run({"max_count": 50}, git_ctx)
    assert mock_git.call_args.args[0] == ["log", "-n5", "--oneline"]
    assert l_res.metadata.get("truncated") is True


@pytest.mark.asyncio
async def test_agent_loop_stores_full_output_in_sqlite_and_sends_truncated_to_model(tmp_path: Path):
    big_file = tmp_path / "large.py"
    big_file.write_text("\n".join(f"val_{i} = {i}" for i in range(320)), encoding="utf-8")

    cfg = load_config(workspace_root=tmp_path)
    db = Database(tmp_path / "state.db")
    db.run_migrations()
    app_ctx = AppContext(
        config=cfg,
        workspace_root=tmp_path,
        db=db,
        session_store=SessionStore(db),
        event_store=EventStore(db),
    )
    rt = AgentRuntime(app_context=app_ctx, permission_manager=PermissionManager(tmp_path, mode="full-auto"))
    state = rt.create_session(provider="fake", model="fake-model")

    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[{"id": "call_read_big", "name": "read_file", "arguments": '{"path": "large.py"}'}],
                usage=UsageInfo(prompt_tokens=400, completion_tokens=20, total_tokens=420),
            ),
            ScriptedTurn(
                text="Read slice of large.py.",
                usage=UsageInfo(prompt_tokens=900, completion_tokens=15, total_tokens=915),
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
    async for _ in loop.run_turn(state, "Inspect large.py"):
        pass

    # Model-facing message is truncated to 250 lines
    tool_msgs = [m for m in state.messages if m.role == "tool"]
    assert len(tool_msgs) == 1
    assert "[lines 1-250 of 320; use offset=251 to read more]" in tool_msgs[0].content
    assert "val_319" not in tool_msgs[0].content

    # SQLite tool_results stores FULL 320-line output and truncation metadata
    with db.transaction() as conn:
        row = conn.execute(
            "SELECT output, redaction_metadata FROM tool_results WHERE call_id = ?",
            ("call_read_big",),
        ).fetchone()
    assert row is not None
    assert "val_319 = 319" in row["output"]
    meta = json.loads(row["redaction_metadata"])
    assert meta["truncated"] is True
    assert meta["omitted_lines"] == 70
