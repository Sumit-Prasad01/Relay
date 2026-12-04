"""Tests for Harness Phase 8: long-running processes, non-interactive stdin, background processes, and environment fidelity."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from Relay.agent.loop import ToolExecutionContext
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.config.loader import load_config
from Relay.security.permissions import PermissionAction, PermissionManager
from Relay.security.sandbox import BackgroundProcessManager, SandboxRunner
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore
from Relay.tools.diagnostics import GetEnvironmentTool
from Relay.tools.registry import ToolRegistry
from Relay.tools.terminal import (
    ReadProcessOutputTool,
    RunCommandTool,
    StopProcessTool,
    build_command_failure_error,
)
from Relay.tools.tests import RunTestsTool
from Relay.utils.platform import is_windows


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if is_windows():
        proc = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return str(pid) in (proc.stdout or "")
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def test_command_timeout_kills_process_tree_and_returns_partial_output(tmp_path: Path):
    pid_file = tmp_path / "child.pid"
    child_script = tmp_path / "spawn_sleeper.py"
    child_script.write_text(
        "\n".join(
            [
                "import subprocess, sys, time",
                "from pathlib import Path",
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])",
                f"Path({repr(pid_file.as_posix())}).write_text(str(child.pid), encoding='utf-8')",
                "print('PARTIAL_BEFORE_SLEEP', flush=True)",
                "time.sleep(30)",
            ]
        ),
        encoding="utf-8",
    )

    runner = SandboxRunner(tmp_path, timeout_seconds=1, max_timeout_seconds=10)
    cmd = f'"{sys.executable}" "{child_script.as_posix()}"'
    res = runner.run(cmd, timeout=1)

    assert res.timed_out is True
    assert res.exit_code == 124
    assert "PARTIAL_BEFORE_SLEEP" in res.output
    assert "timed out after 1s" in res.output

    if pid_file.is_file():
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        # Allow brief OS reclamation window
        deadline = time.monotonic() + 2.0
        while _pid_alive(child_pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _pid_alive(child_pid), f"Child process {child_pid} survived timeout tree kill"

    # Tool error formatting includes background hint and respects max timeout cap
    err = build_command_failure_error(res, cmd, tmp_path)
    assert err.code == "timeout"
    assert "timed out after 1s" in err.message
    assert "background" in (err.hint or "").lower()
    assert runner._clamp_timeout(9999) == 10


def test_interactive_stdin_and_non_interactive_env_prevent_hangs(tmp_path: Path):
    runner = SandboxRunner(tmp_path, timeout_seconds=5)
    script = tmp_path / "read_stdin.py"
    script.write_text(
        "\n".join(
            [
                "import os, sys",
                "data = sys.stdin.read()",
                "vals = [os.environ.get(k, '') for k in ('CI', 'GIT_TERMINAL_PROMPT', 'PAGER', 'GIT_PAGER', 'PIP_NO_INPUT', 'DEBIAN_FRONTEND')]",
                "print(f'EOF_LEN={len(data)} ENV=' + '|'.join(vals))",
            ]
        ),
        encoding="utf-8",
    )
    res = runner.run(f'"{sys.executable}" "{script.as_posix()}"')
    assert res.timed_out is False
    assert res.exit_code == 0
    assert "EOF_LEN=0" in res.output
    assert "ENV=1|0|cat|cat|1|noninteractive" in res.output


def test_background_process_lifecycle_ring_buffer_permissions_and_cancel_cleanup(tmp_path: Path):
    pm = PermissionManager(tmp_path, mode="ask")
    # Permission class of run_command(background=True) equals the underlying command
    act_rm, _ = pm.evaluate_tool("run_command", "execute", {"command": "rm -rf build", "background": True})
    assert act_rm == PermissionAction.ASK

    pm_plan = PermissionManager(tmp_path, mode="plan")
    act_plan, _ = pm_plan.evaluate_tool("run_command", "execute", {"command": "python -m http.server", "background": True})
    assert act_plan == PermissionAction.DENY

    # Lifecycle with ring buffer cap + incremental offsets + stop_process
    bg_mgr = BackgroundProcessManager(tmp_path, max_buffer_bytes=4096)
    run_tool = RunCommandTool()
    read_tool = ReadProcessOutputTool()
    stop_tool = StopProcessTool()
    reg = ToolRegistry(PermissionManager(tmp_path, mode="full-auto"))
    reg.register(run_tool)
    reg.register(read_tool)
    reg.register(stop_tool)

    worker = tmp_path / "bg_worker.py"
    worker.write_text(
        "\n".join(
            [
                "import time",
                "for i in range(60):",
                "    print(f'LINE_{i:02d}_' + ('X' * 150), flush=True)",
                "    if i < 5:",
                "        time.sleep(0.05)",
                "time.sleep(20)",
            ]
        ),
        encoding="utf-8",
    )

    ctx = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id="s-bg",
        session_store=None,  # type: ignore[arg-type]
        snapshots=None,  # type: ignore[arg-type]
        background_manager=bg_mgr,
    )
    start_res = reg.execute("run_command", {"command": f'"{sys.executable}" "{worker.as_posix()}"', "background": True}, ctx)
    assert start_res.success is True
    proc_id = start_res.metadata["id"]
    bg_pid = int(start_res.metadata["pid"])

    # Wait briefly for lines > 4096 chars to fill ring buffer
    deadline = time.monotonic() + 5.0
    out_res = None
    while time.monotonic() < deadline:
        out_res = reg.execute("read_process_output", {"id": proc_id, "since_offset": 0}, ctx)
        if out_res.metadata["next_offset"] > 5000:
            break
        time.sleep(0.1)

    assert out_res is not None and out_res.success is True
    assert "evicted from ring buffer" in out_res.content
    assert out_res.metadata["running"] is True

    # Stop explicitly
    stop_res = reg.execute("stop_process", {"id": proc_id}, ctx)
    assert stop_res.success is True
    assert not _pid_alive(bg_pid)

    # Cancel cleanup via AgentRuntime.cancel(state) stops active background processes
    cfg = load_config(workspace_root=tmp_path)
    cfg.permission_mode = "full-auto"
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

    ctx_rt = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id=state.session_id,
        session_store=app_ctx.session_store,
        snapshots=rt.snapshots,
        background_manager=rt.background_manager,
    )
    res_bg2 = rt.tool_registry.execute(
        "run_command",
        {"command": f'"{sys.executable}" -c "import time; time.sleep(30)"', "background": True},
        ctx_rt,
    )
    assert res_bg2.success is True
    bg2_pid = int(res_bg2.metadata["pid"])
    assert any(p["id"] == res_bg2.metadata["id"] and p["running"] for p in rt.background_manager.list_processes())

    rt.cancel(state)
    deadline2 = time.monotonic() + 2.0
    while _pid_alive(bg2_pid) and time.monotonic() < deadline2:
        time.sleep(0.05)
    assert state.is_cancelled is True
    assert not _pid_alive(bg2_pid)
    assert all(not p["running"] for p in rt.background_manager.list_processes())


def test_environment_fidelity_venv_priority_get_environment_and_missing_module_hint(tmp_path: Path):
    # Create project manifest declaring httpx + local .venv
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["httpx>=0.27"]\n',
        encoding="utf-8",
    )
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")

    scripts_dir = tmp_path / ".venv" / ("Scripts" if is_windows() else "bin")
    scripts_dir.mkdir(parents=True)
    if is_windows():
        # Small wrapper batch/cmd or copied/shim python + pytest shim in .venv/Scripts
        (scripts_dir / "python.exe").write_bytes(b"")
        (scripts_dir / "pytest.bat").write_text("@echo FROM_LOCAL_VENV_PYTEST\n", encoding="utf-8")
        (scripts_dir / "pytest").write_text("#!/bin/sh\necho FROM_LOCAL_VENV_PYTEST\n", encoding="utf-8")
    else:
        py_bin = scripts_dir / "python"
        py_bin.write_text("#!/bin/sh\necho FROM_LOCAL_VENV_PYTHON\n", encoding="utf-8")
        py_bin.chmod(0o755)
        pt_bin = scripts_dir / "pytest"
        pt_bin.write_text("#!/bin/sh\necho FROM_LOCAL_VENV_PYTEST\n", encoding="utf-8")
        pt_bin.chmod(0o755)

    # 1. SandboxRunner prioritizes workspace .venv on PATH and VIRTUAL_ENV
    runner = SandboxRunner(tmp_path)
    env = runner._build_env()
    assert env["VIRTUAL_ENV"] == str((tmp_path / ".venv").resolve())
    assert env["PATH"].split(os.pathsep)[0] == str(scripts_dir.resolve())

    # 2. run_tests picks workspace .venv pytest shim over global PATH pytest
    tests_tool = RunTestsTool()
    ctx = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id="s-env",
        session_store=None,  # type: ignore[arg-type]
        snapshots=None,  # type: ignore[arg-type]
    )
    test_res = tests_tool.run({"command": "pytest"}, ctx)
    assert test_res.success is True
    assert "FROM_LOCAL_VENV_PYTEST" in test_res.content

    # 3. get_environment reports Active Interpreter, Workspace Venv, and Package Managers
    env_tool = GetEnvironmentTool()
    env_res = env_tool.run({}, ctx)
    assert env_res.success is True
    assert "Active Interpreter:" in env_res.content
    assert ".venv" in env_res.content
    assert "uv" in env_res.content

    # 4. Wrong-interpreter ModuleNotFoundError detection cites manifest & .venv hint
    from Relay.security.sandbox import ExecutionResult

    mod_fail = ExecutionResult(
        stdout="",
        stderr="ModuleNotFoundError: No module named 'httpx'",
        exit_code=1,
        duration_ms=40,
    )
    err = build_command_failure_error(mod_fail, "pytest", tmp_path)
    assert "httpx" in (err.hint or "")
    assert "pyproject.toml" in (err.hint or "")
    assert ".venv" in (err.hint or "")
