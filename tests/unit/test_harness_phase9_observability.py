"""Tests for Harness Phase 9: Observability, trace timeline, decision explanations, log hygiene, and pricing."""

from __future__ import annotations

import json
import logging
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from Relay.agent.loop import AgentLoop, ToolExecutionContext
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.cli.app import app as cli_app
from Relay.cli.trace import build_trace_report, render_permission_explanation, render_trace_timeline
from Relay.config.loader import load_config
from Relay.providers.base import ToolCall, UsageInfo
from Relay.providers.testing import FakeProvider, RecordingProvider, ScriptedTurn
from Relay.security.approval import ApprovalHandler
from Relay.security.permissions import PermissionAction, PermissionManager
from Relay.security.snapshots import SnapshotManager
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore
from Relay.utils.logging import configure_logging


def _make_runtime(tmp_path: Path, mode: str = "ask"):
    cfg = load_config(workspace_root=tmp_path)
    cfg.permission_mode = mode
    db_path = tmp_path / ".relay" / "relay.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = Database(db_path)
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
async def test_trace_events_schema_monotonic_seq_and_subagent_correlation(tmp_path: Path):
    """Verify standardized trace events, monotonic seq, parent_correlation_id linkage, and /trace JSON schema."""
    (tmp_path / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    cfg, app_ctx, runtime = _make_runtime(tmp_path, mode="ask")
    state = runtime.create_session(provider="openai", model="gpt-test", title="Trace check")
    session_id = state.session_id

    # Script: parent delegates to analyst -> child reads file -> child responds -> parent finishes
    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        id="call_del_1",
                        name="delegate",
                        arguments=json.dumps({"role": "analyst", "task": "Inspect app.py"}),
                    )
                ],
                usage=UsageInfo(prompt_tokens=100, completion_tokens=30, cached_tokens=20),
            ),
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        id="call_read_1",
                        name="read_file",
                        arguments=json.dumps({"path": "app.py"}),
                    )
                ],
                usage=UsageInfo(prompt_tokens=40, completion_tokens=15, cached_tokens=10),
            ),
            ScriptedTurn(
                text="app.py defines greet() returning 'hi'.",
                usage=UsageInfo(prompt_tokens=60, completion_tokens=12),
            ),
            ScriptedTurn(
                text="Done inspecting via analyst.",
                usage=UsageInfo(prompt_tokens=120, completion_tokens=15, cached_tokens=30),
            ),
        ]
    )

    loop = AgentLoop(
        provider=fake,
        tool_registry=runtime.tool_registry,
        context_builder=runtime.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt=runtime.base_system_prompt,
    )
    events_emitted = [ev async for ev in loop.run_turn(state, "Check app.py using analyst")]

    turn_done = [e for e in events_emitted if e.event_type == "turn_completed"]
    assert len(turn_done) == 1
    turn_meta = turn_done[0].metadata
    assert "summary" in turn_meta
    assert turn_meta["summary"]["tool_calls"] >= 1
    assert turn_meta["summary"]["iterations"] >= 1
    assert turn_meta["summary"]["total_tokens"] > 0

    parent_events = app_ctx.event_store.list_events_for_session(session_id)
    assert parent_events
    seqs = [e["seq"] for e in parent_events]
    assert seqs == sorted(seqs)
    assert seqs[0] == 1
    assert len(set(seqs)) == len(seqs)

    ev_types = {e["event_type"] for e in parent_events}
    for required in ("model_request", "model_response", "tool_requested", "permission_decision", "tool_executed", "stop", "turn_completed"):
        assert required in ev_types, f"Missing event_type {required} in {ev_types}"

    parent_corr_ids = {e["correlation_id"] for e in parent_events if e["correlation_id"]}
    assert len(parent_corr_ids) == 1
    parent_corr_id = next(iter(parent_corr_ids))

    # Child subagent session should carry parent_correlation_id linking back to parent turn
    children = app_ctx.session_store.list_child_sessions(session_id)
    assert len(children) == 1
    child_events = app_ctx.event_store.list_events_for_session(children[0]["id"])
    assert child_events
    assert all(e["parent_correlation_id"] == parent_corr_id for e in child_events)
    assert [e["seq"] for e in child_events] == list(range(1, len(child_events) + 1))

    sess_row = app_ctx.session_store.get_session(session_id)
    report = build_trace_report(sess_row, parent_events)
    assert set(report.keys()) == {"session_id", "provider", "model", "turns", "timeline", "summary"}
    assert report["session_id"] == session_id
    assert report["summary"]["model_requests"] == 2
    assert report["summary"]["permission_decisions"] >= 1

    # Verify CLI `relay trace <session_id> --json` and rich timeline rendering
    runner = CliRunner()
    with patch("Relay.cli.commands.create_app_context", return_value=app_ctx):
        res_json = runner.invoke(cli_app, ["trace", session_id, "--json", "--workspace", str(tmp_path)])
        assert res_json.exit_code == 0, res_json.output
        cli_payload = json.loads(res_json.output)
        assert cli_payload["session_id"] == session_id
        assert len(cli_payload["timeline"]) == len(parent_events)

        res_rich = runner.invoke(cli_app, ["trace", session_id, "--workspace", str(tmp_path)])
        assert res_rich.exit_code == 0, res_rich.output

    buf = StringIO()
    test_console = Console(file=buf, force_terminal=False, width=120)
    render_trace_timeline(report, target_console=test_console)
    rendered = buf.getvalue()
    assert session_id[:12] in rendered
    assert "model_request" in rendered
    assert "permission_decision" in rendered


def test_permission_explanations_across_all_decision_types(tmp_path: Path):
    """Every permission decision type exposes a structured rule and human-readable explanation for /why."""
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / "src.py").write_text("x = 1\n", encoding="utf-8")

    pm = PermissionManager(tmp_path, mode="ask", deny_rules=["run_command:rm -rf*"])
    pm.add_scoped_rule("edit_file:src.py", scope="session", baseline_risk="medium")

    # 1. Hardcoded / default deny path
    d_env = pm.evaluate_tool_with_details("read_file", "read", {"path": ".env"})
    assert d_env["action"] == PermissionAction.DENY
    assert d_env["rule"].startswith("deny_path:")
    assert "deny rule" in d_env["explanation"]

    # 2. Explicit deny rule
    d_deny_rule = pm.evaluate_tool_with_details("run_command", "exec", {"command": "rm -rf build"})
    assert d_deny_rule["action"] == PermissionAction.DENY
    assert d_deny_rule["rule"] == "deny:run_command:rm -rf*"
    assert "explicit deny rule" in d_deny_rule["explanation"].lower()

    # 3. Scoped allow rule
    d_allow_rule = pm.evaluate_tool_with_details("edit_file", "write", {"path": "src.py"})
    assert d_allow_rule["action"] == PermissionAction.ALLOW
    assert "session rule" in d_allow_rule["explanation"].lower()

    # 4. CommandPolicy network / destructive risk classification
    d_net = pm.evaluate_tool_with_details("run_command", "exec", {"command": "curl https://example.com"})
    assert d_net["action"] == PermissionAction.ASK
    assert d_net["risk"] == "network"
    assert "CommandPolicy" in d_net["explanation"]

    pm_clean = PermissionManager(tmp_path, mode="ask")
    d_dest = pm_clean.evaluate_tool_with_details("run_command", "exec", {"command": "rm -rf /tmp/foo"})
    assert d_dest["action"] == PermissionAction.ASK
    assert d_dest["risk"] == "destructive"

    # 5. Untrusted MCP server gating
    d_mcp = pm.evaluate_tool_with_details("mcp__docs__search", "mcp", {"query": "relay"})
    assert d_mcp["action"] == PermissionAction.ASK
    assert d_mcp["rule"] == "mcp_trust:docs"
    assert "Untrusted MCP server" in d_mcp["explanation"]

    # 6. Taint gating for untrusted web content
    d_taint = pm.evaluate_tool_with_details("write_file", "write", {"path": "out.py"}, tainted=True)
    assert d_taint["action"] == PermissionAction.ASK
    assert d_taint["rule"] == "taint_gating"
    assert "tainted" in d_taint["explanation"].lower()

    # 7. Plan mode read-only restriction
    pm_plan = PermissionManager(tmp_path, mode="plan")
    d_plan = pm_plan.evaluate_tool_with_details("write_file", "write", {"path": "out.py"})
    assert d_plan["action"] == PermissionAction.DENY
    assert d_plan["rule"] == "mode:plan"
    assert "'plan' mode" in d_plan["explanation"]

    # Verify /why panel renders without error for each decision dict and when empty
    for item in (d_env, d_deny_rule, d_allow_rule, d_net, d_dest, d_mcp, d_taint, d_plan):
        buf = StringIO()
        render_permission_explanation(item, target_console=Console(file=buf, force_terminal=False, width=100))
        out = buf.getvalue()
        assert item["explanation"][:25] in out

    empty_buf = StringIO()
    render_permission_explanation(None, target_console=Console(file=empty_buf, force_terminal=False, width=100))
    assert "No permission decision" in empty_buf.getvalue()


@pytest.mark.asyncio
async def test_permission_decision_event_recorded_and_restored(tmp_path: Path):
    """ToolRegistry emits permission_decision event and populates last_permission_decision for /why across resume."""
    cfg, app_ctx, runtime = _make_runtime(tmp_path, mode="ask")
    state = runtime.create_session(provider="openai", model="gpt-test")
    session_id = state.session_id

    ctx = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id=session_id,
        session_store=app_ctx.session_store,
        snapshots=SnapshotManager(tmp_path),
        permission_mode="ask",
        event_store=app_ctx.event_store,
        correlation_id="corr_why_1",
        parent_correlation_id="corr_parent_0",
    )

    with patch.object(ApprovalHandler, "request_approval", return_value=False):
        res = runtime.tool_registry.execute("write_file", {"path": "blocked.txt", "content": "nope"}, ctx)
    assert not res.success
    assert ctx.last_permission_decision is not None
    assert ctx.last_permission_decision["decision"] == "deny"
    assert ctx.last_permission_decision["action"] == "ask"

    evts = [e for e in app_ctx.event_store.list_events_for_session(session_id) if e["event_type"] == "permission_decision"]
    assert len(evts) == 1
    assert evts[0]["correlation_id"] == "corr_why_1"
    assert evts[0]["parent_correlation_id"] == "corr_parent_0"

    resumed = runtime.resume_session(session_id)
    assert resumed.last_permission_decision is not None
    assert resumed.last_permission_decision["tool"] == "write_file"


@pytest.mark.asyncio
async def test_secret_leak_prevention_across_all_persisted_artifacts(tmp_path: Path, caplog):
    """Injected secrets never appear unredacted in logs, events, /export, cassettes, or errors."""
    fake_openai = "sk-liveSecretToken1234567890abcd"
    fake_bearer = "Bearer eyJhbGciOiJIUzI1NiJ9.payload123.sig456"
    fake_header = "x-api-key: ant-secret-key-999999"

    # 1. Debug logging formatter redacts HTTP headers & tokens
    log_stream = StringIO()
    configure_logging(debug=True)
    root_logger = logging.getLogger()
    root_logger.handlers[0].stream = log_stream
    logging.getLogger("httpx").debug(f"Headers Authorization: {fake_bearer} | {fake_header} | {fake_openai}")
    logged = log_stream.getvalue()
    assert fake_openai not in logged
    assert "payload123" not in logged
    assert "ant-secret-key-999999" not in logged

    # 2. RecordingProvider cassette redacts request, events, and errors
    cassette_path = tmp_path / "cassette.jsonl"
    fake = FakeProvider(
        turns=[
            ScriptedTurn(text=f"Response with header {fake_header} and key {fake_openai}"),
            ScriptedTurn(
                error=f"Auth failed for {fake_openai} with {fake_bearer}",
                error_type="auth",
            ),
        ]
    )
    recorder = RecordingProvider(fake, cassette_path)

    cfg, app_ctx, runtime = _make_runtime(tmp_path, mode="ask")
    state = runtime.create_session(provider="openai", model="gpt-test")
    session_id = state.session_id
    loop = AgentLoop(
        provider=recorder,
        tool_registry=runtime.tool_registry,
        context_builder=runtime.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt=runtime.base_system_prompt,
    )

    # Turn 1: text containing secrets
    async for _ in loop.run_turn(state, f"Use key {fake_openai} and {fake_bearer}"):
        pass
    # Turn 2: fatal provider error containing secrets
    err_events = []
    async for ev in loop.run_turn(state, "Trigger provider failure"):
        if ev.event_type == "error":
            err_events.append(ev)

    assert err_events
    err_text = err_events[0].error or err_events[0].message or ""
    assert err_text
    assert fake_openai not in err_text
    assert "payload123" not in err_text

    # Check EventStore payloads
    events_dump = json.dumps(app_ctx.event_store.list_events_for_session(session_id))
    assert fake_openai not in events_dump
    assert "payload123" not in events_dump
    assert "ant-secret-key-999999" not in events_dump

    # Check /export outputs (Markdown & JSON)
    md_export = app_ctx.session_store.export_session(session_id, "markdown")
    json_export = app_ctx.session_store.export_session(session_id, "json")
    for exported in (md_export, json_export):
        assert fake_openai not in exported
        assert "payload123" not in exported
        assert "ant-secret-key-999999" not in exported

    # Check RecordingProvider JSONL cassette
    cassette_text = cassette_path.read_text(encoding="utf-8")
    assert fake_openai not in cassette_text
    assert "payload123" not in cassette_text
    assert "ant-secret-key-999999" not in cassette_text


def test_optional_pricing_config_calculates_cost_and_renders_status(tmp_path: Path):
    """[pricing] estimates USD cost when configured and returns None when unconfigured."""
    cfg_empty = load_config(workspace_root=tmp_path)
    assert cfg_empty.estimate_cost_usd("gpt-4o", 1_000_000, 500_000) is None

    (tmp_path / "relay.toml").write_text(
        '[pricing."gpt-4o"]\n'
        "input_per_million = 2.5\n"
        "output_per_million = 10.0\n"
        "cached_per_million = 1.25\n",
        encoding="utf-8",
    )
    cfg = load_config(workspace_root=tmp_path)
    cost = cfg.estimate_cost_usd(
        model="gpt-4o",
        prompt_tokens=1_000_000,
        completion_tokens=500_000,
        cached_tokens=200_000,
    )
    # non_cached = 800k @ $2.5/M = $2.00; cached = 200k @ $1.25/M = $0.25; out = 500k @ $10/M = $5.00 => $7.25
    assert cost == pytest.approx(7.25, rel=1e-6)

    report = build_trace_report(
        {"id": "sess_cost", "provider": "openai", "model": "gpt-4o"},
        [
            {
                "id": "1",
                "seq": 1,
                "event_type": "model_response",
                "correlation_id": "turn_1",
                "parent_correlation_id": None,
                "created_at": "2026-01-01T00:00:00Z",
                "payload": {
                    "finish_reason": "stop",
                    "prompt_tokens": 1_000_000,
                    "completion_tokens": 500_000,
                    "cached_tokens": 200_000,
                },
            }
        ],
        estimate_cost_fn=cfg.estimate_cost_usd,
    )
    assert report["summary"]["estimated_cost_usd"] == pytest.approx(7.25, rel=1e-6)

    buf = StringIO()
    render_trace_timeline(report, target_console=Console(file=buf, force_terminal=False, width=120))
    assert "$7.25" in buf.getvalue()
