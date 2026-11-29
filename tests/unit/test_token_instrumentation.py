"""Unit tests for Token Plan Phase 1: usage parsing, breakdown estimation, and budget semantics."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from Relay.agent.loop import AgentLoop
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.config.loader import load_config
from Relay.context.tokenizer import TokenEstimator, estimate_tokens
from Relay.providers.anthropic_adapter import AnthropicProvider
from Relay.providers.base import (
    ModelMessage,
    ModelRequest,
    ToolCall,
    ToolDefinition,
    UsageInfo,
)
from Relay.providers.openai_compatible import OpenAICompatibleProvider
from Relay.providers.testing import FakeProvider, ScriptedTurn
from Relay.security.permissions import PermissionManager
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore


def test_estimate_tokens_and_request_breakdown():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 40) == 10

    req = ModelRequest(
        model="test-model",
        messages=[
            ModelMessage(
                role="system",
                content=(
                    "Static system prompt.\n\n"
                    "<project-instructions path=\"AGENTS.md\">\nFollow rules.\n</project-instructions>\n\n"
                    "<environment>\nworkspace: /tmp\n</environment>"
                ),
            ),
            ModelMessage(role="user", content="Fix calculator.py please."),
            ModelMessage(
                role="assistant",
                content="Reading file.",
                tool_calls=[ToolCall(id="call_1", name="read_file", arguments='{"path": "calculator.py"}')],
            ),
            ModelMessage(role="tool", content="def add(a, b): return a + b\n" * 4, tool_call_id="call_1"),
        ],
        tools=[
            ToolDefinition(name="read_file", description="Read a file", parameters={"type": "object"}),
        ],
    )

    bd = TokenEstimator.estimate_request_breakdown(req, base_system_prompt="Static system prompt.")
    assert bd.estimated is True
    assert bd.system_tokens > 0
    assert bd.injected_context_tokens > 0
    assert bd.tool_schema_tokens > 0
    assert bd.history_user_tokens > 0
    assert bd.history_assistant_text_tokens > 0
    assert bd.history_tool_call_args_tokens > 0
    assert "read_file" in bd.history_tool_result_tokens
    assert bd.history_tool_result_total_tokens == bd.history_tool_result_tokens["read_file"]
    assert bd.total_estimated_prompt_tokens == (
        bd.system_tokens
        + bd.injected_context_tokens
        + bd.tool_schema_tokens
        + bd.history_user_tokens
        + bd.history_assistant_text_tokens
        + bd.history_tool_call_args_tokens
        + bd.history_tool_result_total_tokens
    )


@pytest.mark.asyncio
async def test_openai_compatible_stream_parses_cached_and_reasoning_tokens():
    provider = OpenAICompatibleProvider(name="openai", base_url="https://api.openai.com/v1", api_key="sk-test")

    chunk1 = SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello", tool_calls=None), finish_reason=None)],
    )
    chunk2 = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=120,
            completion_tokens=30,
            total_tokens=150,
            prompt_tokens_details=SimpleNamespace(cached_tokens=80),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=10),
        ),
        choices=[SimpleNamespace(delta=SimpleNamespace(content="!", tool_calls=None), finish_reason="stop")],
    )

    async def fake_stream():
        yield chunk1
        yield chunk2

    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(return_value=fake_stream())

    with patch.object(provider, "_get_client", return_value=mock_client):
        req = ModelRequest(model="gpt-4o", messages=[ModelMessage(role="user", content="Hi")])
        events = [ev async for ev in provider.stream(req)]

    usage_events = [e for e in events if e.event_type == "usage"]
    assert len(usage_events) == 1
    u = usage_events[0].usage
    assert u.prompt_tokens == 120
    assert u.completion_tokens == 30
    assert u.total_tokens == 150
    assert u.cached_tokens == 80
    assert u.reasoning_tokens == 10
    assert u.estimated is False


@pytest.mark.asyncio
async def test_anthropic_generate_and_stream_parse_cache_usage():
    provider = AnthropicProvider(api_key="sk-ant-test")

    # 1. Non-streaming generate
    gen_resp = MagicMock(spec=httpx.Response)
    gen_resp.status_code = 200
    gen_resp.json.return_value = {
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 100,
            "cache_read_input_tokens": 300,
            "cache_creation_input_tokens": 50,
            "output_tokens": 25,
        },
    }
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = None
    mock_client.post.return_value = gen_resp

    with patch("httpx.AsyncClient", return_value=mock_client):
        res = await provider.generate(ModelRequest(model="claude-3-5-sonnet-20241022", messages=[ModelMessage(role="user", content="hi")]))
    assert res.usage.prompt_tokens == 450
    assert res.usage.cached_tokens == 300
    assert res.usage.cache_creation_tokens == 50
    assert res.usage.completion_tokens == 25
    assert res.usage.total_tokens == 475

    # 2. Streaming SSE lines
    sse_lines = [
        'data: {"type": "message_start", "message": {"usage": {"input_tokens": 40, "cache_read_input_tokens": 200, "cache_creation_input_tokens": 10, "output_tokens": 1}}}',
        'data: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}}',
        'data: {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 15}}',
        'data: [DONE]',
    ]

    class FakeStreamResponse:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def aiter_lines(self):
            for ln in sse_lines:
                yield ln

    stream_client = MagicMock()
    stream_client.__aenter__ = AsyncMock(return_value=stream_client)
    stream_client.__aexit__ = AsyncMock(return_value=None)
    stream_client.stream = MagicMock(return_value=FakeStreamResponse())

    with patch("httpx.AsyncClient", return_value=stream_client):
        events = [
            ev
            async for ev in provider.stream(
                ModelRequest(model="claude-3-5-sonnet-20241022", messages=[ModelMessage(role="user", content="hi")])
            )
        ]

    usage_events = [e for e in events if e.event_type == "usage"]
    assert len(usage_events) == 1
    assert usage_events[0].usage.prompt_tokens == 250
    assert usage_events[0].usage.cached_tokens == 200
    assert usage_events[0].usage.cache_creation_tokens == 10
    assert usage_events[0].usage.completion_tokens == 15
    assert usage_events[0].usage.total_tokens == 265


@pytest.mark.asyncio
async def test_agent_loop_logs_token_breakdown_and_estimates_missing_usage(tmp_path: Path, caplog):
    (tmp_path / "hello.py").write_text("x = 1\n", encoding="utf-8")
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

    # Turn 1 omits usage (triggers estimated=True fallback); Turn 2 includes usage with cached_tokens
    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                text="Reading hello.py.",
                tool_calls=[{"id": "c1", "name": "read_file", "arguments": '{"path": "hello.py"}'}],
                usage=None,
            ),
            ScriptedTurn(
                text="Done.",
                usage=UsageInfo(prompt_tokens=900, completion_tokens=20, cached_tokens=400, total_tokens=920),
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

    with caplog.at_level(logging.DEBUG, logger="Relay.agent.loop"):
        events = [ev async for ev in loop.run_turn(state, "Read hello.py")]

    usage_ev = [e for e in events if e.event_type == "usage_update"]
    assert len(usage_ev) == 2
    assert usage_ev[0].usage.estimated is True
    assert usage_ev[0].usage.prompt_tokens > 0
    assert usage_ev[1].usage.estimated is False
    assert usage_ev[1].usage.cached_tokens == 400

    # Latest context size should equal iteration 2 prompt_tokens (900), while turn_spend sums both
    assert state.context_tokens == 900
    assert state.turn_spend_tokens > 920
    assert state.cached_tokens_used == 400

    db_events = [
        ev for ev in app_ctx.event_store.list_events_for_session(state.session_id)
        if ev["event_type"] == "token_breakdown"
    ]
    assert len(db_events) == 2
    assert db_events[1]["payload"]["estimated"]["history_tool_result_tokens"]["read_file"] > 0
    assert "Iteration token breakdown" in caplog.text


@pytest.mark.asyncio
async def test_agent_loop_halts_on_turn_token_budget_not_small_context_window(tmp_path: Path):
    cfg = load_config(workspace_root=tmp_path)
    cfg.agent.max_context_tokens = 2000
    cfg.agent.max_turn_spend_tokens = 1500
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

    # Each iteration prompt_tokens=800 (< max_context_tokens 2000), but after 2 iterations turn_spend >= 1500
    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[{"id": "c1", "name": "list_files", "arguments": '{"path": "."}'}],
                usage=UsageInfo(prompt_tokens=800, completion_tokens=50, total_tokens=850),
            ),
            ScriptedTurn(
                tool_calls=[{"id": "c2", "name": "get_environment", "arguments": "{}"}],
                usage=UsageInfo(prompt_tokens=850, completion_tokens=50, total_tokens=900),
            ),
            ScriptedTurn(text="Should not reach"),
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

    events = [ev async for ev in loop.run_turn(state, "Explore")]
    stop_events = [e for e in events if e.event_type == "stop_condition_met"]
    assert len(stop_events) == 1
    assert stop_events[0].metadata["reason"] == "turn_token_budget"
    assert state.finish_reason == "turn_token_budget"
