"""Unit tests for Token Plan Phase 6: two-tier compaction, cheap compactor, folding, min-gap, resume, and overflow fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pytest

from Relay.agent.loop import AgentLoop
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.config.schemas import CompactionConfig, ElisionConfig, RootConfig
from Relay.context.compaction import ContextCompactor
from Relay.providers.base import (
    BaseProvider,
    ModelCapabilities,
    ModelInfo,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ProviderHealth,
    ToolCall,
    UsageInfo,
)
from Relay.providers.testing import FakeProvider, ScriptedTurn
from Relay.security.permissions import PermissionManager
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore


def _make_runtime(
    tmp_path: Path,
    cfg: RootConfig | None = None,
    mode: str = "full-auto",
) -> tuple[RootConfig, Any, AgentRuntime]:
    config = cfg or RootConfig()
    config.permission_mode = mode  # type: ignore[assignment]
    db = Database(tmp_path / "relay_phase6.db")
    db.run_migrations()
    config.storage.database_path = str(db.db_path)
    app_ctx = AppContext(
        config=config,
        workspace_root=tmp_path,
        db=db,
        session_store=SessionStore(db),
        event_store=EventStore(db),
    )
    rt = AgentRuntime(app_context=app_ctx, permission_manager=PermissionManager(mode=mode, workspace_root=tmp_path))
    return config, app_ctx, rt


class _StubCompactorProvider(BaseProvider):
    """Minimal BaseProvider test double capturing requests or raising errors."""

    def __init__(
        self,
        name: str = "stub_compactor",
        response_text: str = "",
        raise_error: Exception | None = None,
    ):
        super().__init__(name=name, base_url="", api_key="k")
        self.response_text = response_text
        self.raise_error = raise_error
        self.captured_requests: List[ModelRequest] = []

    def validate(self) -> List[str]:
        return []

    async def list_models(self) -> List[ModelInfo]:
        return []

    def get_capabilities(self, model_name: str) -> ModelCapabilities:
        return ModelCapabilities()

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.captured_requests.append(request)
        if self.raise_error is not None:
            raise self.raise_error
        return ModelResponse(content=self.response_text)

    async def stream(self, request: ModelRequest):
        if False:
            yield

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(ok=self.raise_error is None, latency_ms=1.0)


def _make_tool_pair(call_id: str, path: str, body: str) -> list[ModelMessage]:
    return [
        ModelMessage(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id=call_id, name="read_file", arguments=f'{{"path": "{path}"}}')],
        ),
        ModelMessage(role="tool", content=body, tool_call_id=call_id),
    ]


def test_two_tier_thresholds_and_min_gap():
    cfg = CompactionConfig(soft_threshold=0.60, hard_threshold=0.75, min_gap_iterations=5)
    msgs = [ModelMessage(role="user", content="x" * 400)]  # ~100 local tokens

    # Provider-reported context_tokens takes precedence over low local estimate
    eff = ContextCompactor.effective_context_tokens(800, msgs)
    assert eff == 800
    assert ContextCompactor.threshold_tier(599, 1000, cfg) == "none"
    assert ContextCompactor.threshold_tier(600, 1000, cfg) == "soft"
    assert ContextCompactor.threshold_tier(749, 1000, cfg) == "soft"
    assert ContextCompactor.threshold_tier(750, 1000, cfg) == "hard"

    # Min gap blocks repeat compactions until 5 iterations have passed unless emergency
    assert ContextCompactor.can_compact(0, None, cfg) is True
    assert ContextCompactor.can_compact(6, 2, cfg) is False
    assert ContextCompactor.can_compact(7, 2, cfg) is True
    assert ContextCompactor.can_compact(3, 2, cfg, emergency=True) is True


def test_compaction_folds_prior_summary_without_nesting_and_preserves_pairing():
    msgs = [
        ModelMessage(role="system", content="System prompt"),
        ModelMessage(role="user", content="Implement billing ledger reconciliation."),
        *_make_tool_pair("c1", "ledger.py", "def reconcile():\n    pass\n" * 15),
        *_make_tool_pair("c2", "models.py", "class Entry:\n    pass\n" * 15),
        *_make_tool_pair("c3", "tests.py", "def test_ledger():\n    assert True\n" * 15),
        *_make_tool_pair("c4", "final.py", "x = 1"),
    ]
    first = ContextCompactor.compact(msgs, keep_recent_messages=2, changed_files=["ledger.py"])
    assert first[0].role == "system"
    assert "<summary>" in first[1].content
    assert "Implement billing ledger reconciliation." in first[1].content
    assert first[1].content.count("<summary>") == 1

    # Add another batch of messages and compact again -> must fold, never stack <summary>
    second_input = first + _make_tool_pair("c5", "extra.py", "y = 2\n" * 20) + _make_tool_pair("c6", "done.py", "z = 3")
    second = ContextCompactor.compact(second_input, keep_recent_messages=2, changed_files=["ledger.py", "extra.py"])
    summary_msg = second[1]
    assert summary_msg.role == "user"
    assert summary_msg.content.count("<summary>") == 1
    assert summary_msg.content.count("</summary>") == 1
    assert "Implement billing ledger reconciliation." in summary_msg.content

    # Tool-call pairing invariant holds across compacted tail
    call_ids = {tc.id for m in second if m.role == "assistant" and m.tool_calls for tc in m.tool_calls}
    result_ids = {m.tool_call_id for m in second if m.role == "tool"}
    assert call_ids == result_ids


@pytest.mark.asyncio
async def test_soft_threshold_runs_aggressive_elision_before_hard_compaction(tmp_path: Path):
    cfg = RootConfig()
    cfg.agent.max_context_tokens = 2000
    cfg.context.elision = ElisionConfig(enabled=True, keep_recent_messages=8, elide_min_chars=600, elide_batch_size=10)
    cfg.context.compaction = CompactionConfig(
        soft_threshold=0.60,
        hard_threshold=0.75,
        soft_keep_recent_messages=2,
        soft_elide_min_chars=100,
    )
    _, _, rt = _make_runtime(tmp_path, cfg=cfg)
    state = rt.create_session(provider="fake", model="fake-model")

    # Pre-seed history with 6 messages (> soft_keep_recent=2, < normal keep_recent=8) and bulky output > 100 chars
    bulky = "LINE\n" * 60  # 300 chars: < default 600, >= soft 100
    state.messages = [
        ModelMessage(role="user", content="Investigate module."),
        *_make_tool_pair("c_old", "a.py", bulky),
        *_make_tool_pair("c_mid", "b.py", "small"),
    ]
    # Provider reported 1250 context tokens (>= 60% of 2000 = 1200, < 75% = 1500) -> soft tier
    state.context_tokens = 1250

    fake = FakeProvider(turns=[ScriptedTurn(text="Checked soft-elided history.")])

    agent_loop = AgentLoop(
        provider=fake,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=rt.app_context.session_store,
        event_store=rt.app_context.event_store,
        config=cfg,
        base_system_prompt="System.",
    )
    events = [ev async for ev in agent_loop.run_turn(state, "Continue task.")]
    assert not any(ev.event_type == "compaction" for ev in events)
    assert len(fake.requests) == 1
    sent_tool_msgs = [m for m in fake.requests[0].messages if m.role == "tool" and m.tool_call_id == "c_old"]
    assert len(sent_tool_msgs) == 1
    assert "elided" in sent_tool_msgs[0].content.lower()


@pytest.mark.asyncio
async def test_compactor_uses_configured_cheap_model_and_bounded_middle_segment(tmp_path: Path):
    compactor = _StubCompactorProvider(
        name="cheap_compactor",
        response_text=(
            "## Goal\nRefactor parser\n\n"
            "## What Happened\nAudited parser helpers.\n\n"
            "## Files Modified\nparser.py\n\n"
            "## Current State\nReady for patch.\n\n"
            "## Next Step\nApply edit."
        ),
    )

    cfg = CompactionConfig(keep_recent_messages=2, max_summary_tokens=1500, provider="groq", model="fast-small")
    msgs = [
        ModelMessage(role="system", content="SECRET_SYSTEM_PROMPT_SHOULD_NOT_BE_SENT"),
        ModelMessage(role="user", content="Refactor parser"),
        *_make_tool_pair("c1", "parser.py", "def parse():\n    return 1\n" * 40),
        ModelMessage(role="user", content="RECENT_TAIL_SHOULD_NOT_BE_SENT"),
        ModelMessage(role="assistant", content="Recent reply"),
    ]
    res = await ContextCompactor.compact_with_model(
        msgs,
        provider=compactor,
        model="fast-small",
        compaction_config=cfg,
        elision_config=ElisionConfig(),
        max_context_tokens=10000,
    )
    assert res.mode == "llm"
    assert len(compactor.captured_requests) == 1
    comp_req = compactor.captured_requests[0]
    assert comp_req.model == "fast-small"
    assert comp_req.max_output_tokens == 1500
    payload_text = "\n".join(m.content for m in comp_req.messages)
    assert "SECRET_SYSTEM_PROMPT_SHOULD_NOT_BE_SENT" not in payload_text
    assert "RECENT_TAIL_SHOULD_NOT_BE_SENT" not in payload_text
    assert "elided" in payload_text.lower()
    assert res.messages[0].role == "system"
    assert "<summary>" in res.messages[1].content
    assert res.messages[-2].content == "RECENT_TAIL_SHOULD_NOT_BE_SENT"


@pytest.mark.asyncio
async def test_compactor_failure_falls_back_cleanly_and_loop_overflow_recovers(tmp_path: Path):
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    cfg = RootConfig()
    cfg.agent.max_context_tokens = 2500
    cfg.context.compaction = CompactionConfig(
        soft_threshold=0.60,
        hard_threshold=0.75,
        min_gap_iterations=5,
        keep_recent_messages=2,
    )
    _, app_ctx, rt = _make_runtime(tmp_path, cfg=cfg)
    state = rt.create_session(provider="fake", model="fake-model")

    # Seed pre-existing messages in SQLite & state so compaction/resume has real sequence numbers
    for i in range(4):
        rt.app_context.session_store.append_message(
            state.session_id,
            "user" if i == 0 else "assistant",
            f"Message {i}: " + ("Z" * 400),
        )
        state.messages.append(
            ModelMessage(
                role="user" if i == 0 else "assistant",
                content=f"Message {i}: " + ("Z" * 400),
            )
        )

    # Scripted provider raises "maximum context length exceeded" on call 1, succeeds on call 2
    fake = FakeProvider(
        turns=[
            ScriptedTurn(error="maximum context length exceeded (400)", error_type="runtime"),
            ScriptedTurn(text="Recovered after emergency truncation!", usage=UsageInfo(prompt_tokens=600, completion_tokens=20)),
        ]
    )

    from Relay.agent.loop import AgentLoop

    agent_loop = AgentLoop(
        provider=fake,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt="System.",
    )
    events = [ev async for ev in agent_loop.run_turn(state, "Finish feature.")]
    assert any(ev.event_type == "compaction" for ev in events)
    assert any(ev.event_type == "retry_attempt" for ev in events)
    assert any(ev.event_type == "turn_completed" for ev in events)

    # Full history remains in SQLite for export, while resumed state uses summary + tail only
    full_rows = app_ctx.session_store.get_messages(state.session_id)
    assert len(full_rows) >= 6

    resumed = rt.resume_session(state.session_id)
    assert len(resumed.messages) < len(full_rows)
    assert "<summary>" in resumed.messages[0].content
    assert any("Recovered after emergency truncation!" in m.content for m in resumed.messages)
    export_md = app_ctx.session_store.export_session(state.session_id, "markdown")
    assert "Message 0:" in export_md


@pytest.mark.asyncio
async def test_compactor_provider_exception_never_crashes_compaction():
    broken = _StubCompactorProvider(
        name="broken",
        raise_error=TimeoutError("Compactor timed out"),
    )

    msgs = [
        ModelMessage(role="system", content="System"),
        ModelMessage(role="user", content="Goal stays intact"),
        *_make_tool_pair("c1", "f1.py", "A" * 2500),
        *_make_tool_pair("c2", "f2.py", "B" * 2500),
        ModelMessage(role="user", content="Last prompt"),
        ModelMessage(role="assistant", content="Last answer"),
    ]
    res = await ContextCompactor.compact_with_model(
        msgs,
        provider=broken,
        model="broken-model",
        compaction_config=CompactionConfig(keep_recent_messages=2, hard_threshold=0.75),
        max_context_tokens=1500,
    )
    assert res.mode == "fallback"
    assert res.error and "timed out" in res.error.lower()
    assert res.messages[0].role == "system"
    call_ids = {tc.id for m in res.messages if m.role == "assistant" and m.tool_calls for tc in m.tool_calls}
    result_ids = {m.tool_call_id for m in res.messages if m.role == "tool"}
    assert call_ids == result_ids


@pytest.mark.asyncio
async def test_loop_hard_threshold_triggers_dedicated_compactor_and_respects_min_gap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    (tmp_path / "m.py").write_text("x = 1\n", encoding="utf-8")
    cfg = RootConfig()
    cfg.agent.max_context_tokens = 2000
    cfg.context.compaction = CompactionConfig(
        soft_threshold=0.60,
        hard_threshold=0.75,
        min_gap_iterations=5,
        keep_recent_messages=2,
        provider="groq",
        model="fast-compactor",
    )
    _, app_ctx, rt = _make_runtime(tmp_path, cfg=cfg)
    state = rt.create_session(provider="fake", model="main-model")

    state.messages = [
        ModelMessage(role="user", content="Original goal: fix m.py"),
        *_make_tool_pair("c1", "m.py", "def a():\n    return 1\n" * 10),
        *_make_tool_pair("c2", "m.py", "def b():\n    return 2\n" * 10),
        *_make_tool_pair("c3", "m.py", "def c():\n    return 3\n"),
    ]
    # Exceeds hard threshold (75% of 2000 = 1500)
    state.context_tokens = 1600

    compactor = _StubCompactorProvider(
        name="groq",
        response_text="<summary>\n## Goal\nOriginal goal: fix m.py\n\n## What Happened\nRead m.py.\n</summary>",
    )

    monkeypatch.setattr("Relay.agent.loop.create_provider", lambda name, config=None: compactor)

    # Turn 1 triggers hard compaction, then tool_call response pushes context_tokens >= 1500 again ->
    # iter 2 MUST NOT re-compact because min_gap_iterations=5 has not elapsed!
    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[{"id": "c4", "name": "read_file", "arguments": '{"path": "m.py"}'}],
                usage=UsageInfo(prompt_tokens=1650, completion_tokens=20),
            ),
            ScriptedTurn(
                text="Finished within min_gap.",
                usage=UsageInfo(prompt_tokens=1680, completion_tokens=15),
            ),
        ]
    )

    agent_loop = AgentLoop(
        provider=fake,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt="System.",
    )
    events = [ev async for ev in agent_loop.run_turn(state, "Proceed.")]
    comp_events = [ev for ev in events if ev.event_type == "compaction"]
    assert len(comp_events) == 1
    assert len(compactor.captured_requests) == 1
    assert compactor.captured_requests[0].model == "fast-compactor"
    assert any(ev.event_type == "turn_completed" for ev in events)

