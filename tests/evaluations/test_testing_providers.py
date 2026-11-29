"""Tests for FakeProvider, RecordingProvider, ReplayProvider, and cassette secret safety."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from Relay.agent.loop import AgentLoop
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.config.loader import load_config
from Relay.providers.base import ModelMessage, ModelRequest, UsageInfo
from Relay.providers.testing import FakeProvider, RecordingProvider, ReplayProvider, ScriptedTurn
from Relay.security.permissions import PermissionManager
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore
from Relay.utils.errors import RateLimitError
from Relay.utils.logging import redact_secrets


def _copy_sample_repo(target: Path) -> Path:
    src = Path(__file__).resolve().parent.parent / "fixtures" / "sample_repo"
    ws = target / "workspace"
    shutil.copytree(src, ws)
    return ws


@pytest.mark.asyncio
async def test_fake_provider_injected_errors_and_self_correction(tmp_path: Path):
    ws = _copy_sample_repo(tmp_path)
    cfg = load_config(workspace_root=ws)
    db = Database(tmp_path / "state.db")
    db.run_migrations()
    app_ctx = AppContext(
        config=cfg,
        workspace_root=ws,
        db=db,
        session_store=SessionStore(db),
        event_store=EventStore(db),
    )
    runtime = AgentRuntime(app_context=app_ctx, permission_manager=PermissionManager(ws, mode="full-auto"))
    state = runtime.create_session(provider="fake", model="fake-model")

    fake = FakeProvider(
        turns=[
            ScriptedTurn(error="tool_use_failed bad json", error_type="tool_use_failed"),
            ScriptedTurn(
                text="Trying with valid JSON.",
                tool_calls=[{"id": "c1", "name": "read_file", "arguments": '{"path": "calculator.py"}'}],
                usage=UsageInfo(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            ),
            ScriptedTurn(
                text="Done reading calculator.py.",
                usage=UsageInfo(prompt_tokens=200, completion_tokens=10, total_tokens=210),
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

    events = [ev async for ev in loop.run_turn(state, "Inspect calculator.py")]
    types = [e.event_type for e in events]
    assert "retry_attempt" in types
    assert "tool_call_completed" in types
    assert "turn_completed" in types
    assert state.prompt_tokens_used == 300
    assert state.completion_tokens_used == 30

    # Also verify direct injected rate limit error
    rate_fake = FakeProvider(turns=[ScriptedTurn(error="429 too many requests", error_type="rate_limit")])
    with pytest.raises(RateLimitError):
        await rate_fake.generate(ModelRequest(model="fake", messages=[ModelMessage(role="user", content="hi")]))


@pytest.mark.asyncio
async def test_recording_and_replay_produce_same_workspace_and_redact_secrets(tmp_path: Path):
    ws1 = _copy_sample_repo(tmp_path / "run1")
    (ws1 / "calculator.py").write_text(
        (ws1 / "calculator.py").read_text(encoding="utf-8").replace("return a + b", "return a - b"),
        encoding="utf-8",
    )
    ws2 = _copy_sample_repo(tmp_path / "run2")
    (ws2 / "calculator.py").write_text(
        (ws2 / "calculator.py").read_text(encoding="utf-8").replace("return a + b", "return a - b"),
        encoding="utf-8",
    )

    cassette = tmp_path / "recorded.jsonl"
    fake_secret = "sk-1234567890abcdefghijklmnop"

    scripted = FakeProvider(
        turns=[
            ScriptedTurn(
                text=f"Key {fake_secret} ignored; fixing calculator.",
                tool_calls=[
                    {
                        "id": "rec1",
                        "name": "edit_file",
                        "arguments": '{"path": "calculator.py", "old_str": "def add(a: float, b: float) -> float:\\n    return a - b", "new_str": "def add(a: float, b: float) -> float:\\n    return a + b"}',
                    }
                ],
                usage=UsageInfo(prompt_tokens=150, completion_tokens=30, total_tokens=180),
            ),
            ScriptedTurn(
                text="Fixed add().",
                usage=UsageInfo(prompt_tokens=220, completion_tokens=15, total_tokens=235),
            ),
        ]
    )
    recorder = RecordingProvider(inner=scripted, cassette_path=cassette)

    def _make_runtime(ws: Path, db_file: Path):
        cfg = load_config(workspace_root=ws)
        db = Database(db_file)
        db.run_migrations()
        app_ctx = AppContext(
            config=cfg,
            workspace_root=ws,
            db=db,
            session_store=SessionStore(db),
            event_store=EventStore(db),
        )
        rt = AgentRuntime(app_context=app_ctx, permission_manager=PermissionManager(ws, mode="full-auto"))
        return cfg, app_ctx, rt

    # Run 1: record
    cfg1, ctx1, rt1 = _make_runtime(ws1, tmp_path / "db1.sqlite")
    s1 = rt1.create_session(provider="recording", model="fake-model")
    loop1 = AgentLoop(
        provider=recorder,
        tool_registry=rt1.tool_registry,
        context_builder=rt1.context_builder,
        session_store=ctx1.session_store,
        event_store=ctx1.event_store,
        config=cfg1,
        base_system_prompt=rt1.base_system_prompt,
    )
    async for _ in loop1.run_turn(s1, f"Fix add() with token {fake_secret}"):
        pass

    assert fake_secret not in cassette.read_text(encoding="utf-8")
    assert "***REDACTED***" in cassette.read_text(encoding="utf-8")

    # Run 2: replay
    replayer = ReplayProvider(cassette_path=cassette, warn_on_divergence=True)
    cfg2, ctx2, rt2 = _make_runtime(ws2, tmp_path / "db2.sqlite")
    s2 = rt2.create_session(provider="replay", model="fake-model")
    loop2 = AgentLoop(
        provider=replayer,
        tool_registry=rt2.tool_registry,
        context_builder=rt2.context_builder,
        session_store=ctx2.session_store,
        event_store=ctx2.event_store,
        config=cfg2,
        base_system_prompt=rt2.base_system_prompt,
    )
    async for _ in loop2.run_turn(s2, "Fix add() with a different prompt"):
        pass

    assert (ws1 / "calculator.py").read_text(encoding="utf-8") == (ws2 / "calculator.py").read_text(encoding="utf-8")
    assert "return a + b" in (ws2 / "calculator.py").read_text(encoding="utf-8")
    # Prompt divergence should have emitted a warning without failing replay
    assert len(replayer.warnings) >= 1


@pytest.mark.asyncio
async def test_committed_cassette_replays_cleanly(tmp_path: Path):
    ws = _copy_sample_repo(tmp_path)
    calc = ws / "calculator.py"
    calc.write_text(calc.read_text(encoding="utf-8").replace("return a + b", "return a - b"), encoding="utf-8")

    cassette = Path(__file__).resolve().parent.parent / "cassettes" / "fix_add_bug.jsonl"
    replayer = ReplayProvider(cassette_path=cassette, warn_on_divergence=True)

    cfg = load_config(workspace_root=ws)
    db = Database(tmp_path / "replay.db")
    db.run_migrations()
    app_ctx = AppContext(
        config=cfg,
        workspace_root=ws,
        db=db,
        session_store=SessionStore(db),
        event_store=EventStore(db),
    )
    rt = AgentRuntime(app_context=app_ctx, permission_manager=PermissionManager(ws, mode="full-auto"))
    state = rt.create_session(provider="replay", model="fake-model")
    loop = AgentLoop(
        provider=replayer,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt=rt.base_system_prompt,
    )
    events = [ev async for ev in loop.run_turn(state, "Fix add() in calculator.py")]
    assert any(e.event_type == "turn_completed" for e in events)
    assert "return a + b" in calc.read_text(encoding="utf-8")


def test_cassettes_contain_no_secrets():
    cassettes_dir = Path(__file__).resolve().parent.parent / "cassettes"
    assert cassettes_dir.is_dir()
    files = list(cassettes_dir.glob("*.jsonl"))
    assert len(files) >= 1
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert redact_secrets(text) == text, f"Potential unredacted secret found in {f.name}"
