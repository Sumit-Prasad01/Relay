"""Tests for Harness Phase 7: capabilities.toml, text tool fallback, JSON repair, cutoff guard, Retry-After, failover, and 6-adapter conversion matrix."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from Relay.agent.loop import AgentLoop
from Relay.agent.retries import RetryPolicy, extract_retry_after_seconds
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.config.schemas import ProviderConfig, RootConfig
from Relay.providers.anthropic_adapter import AnthropicProvider
from Relay.providers.base import ModelCapabilities, ModelEvent, ModelMessage, ModelRequest, ToolCall, ToolDefinition
from Relay.providers.capabilities import CapabilityRegistry
from Relay.providers.factory import create_provider
from Relay.providers.gemini_adapter import GeminiProvider
from Relay.providers.groq_adapter import GroqProvider
from Relay.providers.json_repair import conservative_repair_json_arguments
from Relay.providers.ollama_adapter import OllamaProvider
from Relay.providers.openai_adapter import OpenAIProvider
from Relay.providers.openrouter_adapter import OpenRouterProvider
from Relay.providers.testing import FakeProvider, ScriptedTurn
from Relay.security.permissions import PermissionManager
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore
from Relay.utils.errors import RateLimitError


def _make_runtime(tmp_path: Path, cfg: RootConfig | None = None, mode: str = "full-auto"):
    config = cfg or RootConfig()
    config.permission_mode = mode  # type: ignore[assignment]
    db = Database(tmp_path / "phase7_harness.db")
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


def test_capabilities_toml_and_config_overrides():
    reg = CapabilityRegistry()
    assert reg.get_capabilities("o1").status_of("supports_system_prompt") == "unsupported"
    assert reg.get_capabilities("gemma2").status_of("tool_calling") == "unsupported"
    assert reg.get_capabilities("gemma2").max_context_tokens == 8192
    assert reg.get_capabilities("claude-3-5-sonnet-20241022", provider="anthropic").is_supported("requires_strict_alternation")

    provider = create_provider(
        "groq",
        config=ProviderConfig(model="my-local-weak", text_tool_fallback=True),
        capability_overrides={"my-local-weak": {"tool_calling": False, "max_context_tokens": 4096}},
    )
    caps = provider.get_capabilities("my-local-weak")
    assert caps.is_unsupported("tool_calling")
    assert caps.max_context_tokens == 4096


@pytest.mark.asyncio
async def test_unified_context_window_limit_min_of_budget_and_model(tmp_path: Path):
    cfg, app_ctx, rt = _make_runtime(tmp_path)
    cfg.agent.max_context_tokens = 128000  # High configured budget
    state = rt.create_session(provider="fake", model="small-8k")
    state.context_tokens = 9000  # Exceeds model window 8192 even though < 128k!

    fake = FakeProvider(
        turns=[ScriptedTurn(text="Should halt due to model window.")],
        capabilities=ModelCapabilities(tool_calling=True, max_context_tokens=8192),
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
    events = [ev async for ev in loop.run_turn(state, "Check context limit")]
    assert state.finish_reason == "token_limit"
    assert any(ev.event_type == "stop_condition_met" for ev in events)
    assert len(fake.requests) == 0


@pytest.mark.asyncio
async def test_text_protocol_fallback_passes_scenario1_and_scenario2_with_weak_fake_provider(tmp_path: Path):
    # Scenario 1 & 2 combined flow: weak model without native tool calling emits fenced ```tool_call blocks
    calc = tmp_path / "calc.py"
    calc.write_text("def divide(a, b):\n    return a / b\n", encoding="utf-8")
    test_file = tmp_path / "test_calc.py"
    test_file.write_text(
        "from calc import divide\ndef test_div():\n    assert divide(6, 2) == 3\n",
        encoding="utf-8",
    )

    cfg, app_ctx, rt = _make_runtime(tmp_path)
    state = rt.create_session(provider="fake", model="gemma2")
    weak_caps = ModelCapabilities(tool_calling=False, streaming=True, supports_system_prompt=True)

    # Scenario 1: bug fix via text-protocol tool calls
    fake_s1 = FakeProvider(
        turns=[
            ScriptedTurn(
                text='Reading calc.py:\n```tool_call\n{"name": "read_file", "arguments": {"path": "calc.py"}}\n```'
            ),
            ScriptedTurn(
                text=(
                    'Editing calc.py:\n```tool_call\n'
                    '{"name": "edit_file", "arguments": {"path": "calc.py", "old_str": "return a / b", '
                    '"new_str": "if b == 0:\\n        raise ValueError(\\"zero\\")\\n    return a / b"}}\n```'
                )
            ),
            ScriptedTurn(text="Fixed division by zero."),
        ],
        capabilities=weak_caps,
    )
    loop1 = AgentLoop(
        provider=fake_s1,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt="System.",
    )
    ev1 = [ev async for ev in loop1.run_turn(state, "Fix division by zero in calc.py")]
    assert any(ev.event_type == "turn_completed" for ev in ev1)
    assert "raise ValueError" in calc.read_text(encoding="utf-8")
    assert fake_s1.requests[0].tools is None
    assert "Tool Calling Protocol" in fake_s1.requests[0].messages[0].content

    # Scenario 2: add function + unit test using weak model text-protocol fallback
    state2 = rt.create_session(provider="fake", model="gemma2")
    fake_s2 = FakeProvider(
        turns=[
            ScriptedTurn(
                text=(
                    '```tool_call\n'
                    '{"name": "edit_file", "arguments": {"path": "calc.py", "old_str": "return a / b", '
                    '"new_str": "return a / b\\n\\ndef add(a, b):\\n    return a + b"}}\n```'
                )
            ),
            ScriptedTurn(
                text=(
                    '```tool_call\n'
                    '{"name": "edit_file", "arguments": {"path": "test_calc.py", "old_str": "assert divide(6, 2) == 3", '
                    '"new_str": "assert divide(6, 2) == 3\\n\\nfrom calc import add\\ndef test_add():\\n    assert add(2, 3) == 5"}}\n```'
                )
            ),
            ScriptedTurn(text="Added add() and unit test."),
        ],
        capabilities=weak_caps,
    )
    loop2 = AgentLoop(
        provider=fake_s2,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt="System.",
    )
    ev2 = [ev async for ev in loop2.run_turn(state2, "Add add() and test_add")]
    assert any(ev.event_type == "turn_completed" for ev in ev2)
    assert "def add(a, b):" in calc.read_text(encoding="utf-8")
    assert "def test_add():" in test_file.read_text(encoding="utf-8")


def test_conservative_json_repair_and_refusal_on_unterminated_strings():
    # Repairs code fence, trailing comma, raw newline inside closed string, and missing brace
    raw_ok = '```json\n{"path": "a.py", "content": "line1\nline2",}\n```'
    parsed, steps = conservative_repair_json_arguments(raw_ok)
    assert parsed == {"path": "a.py", "content": "line1\nline2"}
    assert "strip_code_fence" in steps
    assert "escape_raw_newlines" in steps
    assert "remove_trailing_comma" in steps

    parsed_br, steps_br = conservative_repair_json_arguments('{"path": "a.py"')
    assert parsed_br == {"path": "a.py"}
    assert "close_unmatched_brackets" in steps_br

    # Unterminated string value MUST NOT be fabricated/closed
    parsed_trunc, _ = conservative_repair_json_arguments('{"path": "a.py", "content": "cut off mid body')
    assert parsed_trunc is None


@pytest.mark.asyncio
async def test_length_cutoff_truncated_tool_call_never_executes_and_recovers(tmp_path: Path):
    target = tmp_path / "app.py"
    target.write_text("orig = 1\n", encoding="utf-8")

    cfg, app_ctx, rt = _make_runtime(tmp_path)
    cfg.agent.max_output_tokens_bump = 8192
    state = rt.create_session(provider="fake", model="fake-model")

    # Turn 1 hits max_tokens (finish_reason="length") with unterminated tool-call JSON;
    # Turn 2 uses minor trailing-comma JSON repaired once cleanly and completes!
    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    {
                        "id": "trunc_1",
                        "name": "write_file",
                        "arguments": '{"path": "app.py", "content": "corrupt_partial',
                    }
                ],
                finish_reason="length",
            ),
            ScriptedTurn(
                tool_calls=[
                    {
                        "id": "ok_2",
                        "name": "edit_file",
                        "arguments": '{"path": "app.py", "old_str": "orig = 1", "new_str": "orig = 2",}',
                    }
                ],
                finish_reason="tool_calls",
            ),
            ScriptedTurn(text="Completed cleanly after truncation guidance."),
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
    events = [ev async for ev in loop.run_turn(state, "Update app.py")]
    assert any(ev.event_type == "turn_completed" for ev in events)
    assert target.read_text(encoding="utf-8") == "orig = 2\n"

    # Bumped max_output_tokens was applied on retry request
    assert fake.requests[1].max_output_tokens == 8192
    ev_types = [ev["event_type"] for ev in app_ctx.event_store.list_events_for_session(state.session_id)]
    assert "tool_call_truncated" in ev_types
    assert "json_repaired" in ev_types


def test_retry_policy_honors_retry_after_header_and_details():
    policy = RetryPolicy(initial_delay=0.5, backoff_factor=2.0, max_delay=10.0, jitter=False)
    err_details = RateLimitError("429 Too Many Requests", details={"retry_after": 4.25})
    assert extract_retry_after_seconds(err_details) == 4.25
    assert policy.get_delay(0, error=err_details) == 4.25

    resp = httpx.Response(429, headers={"Retry-After": "3"})
    req = httpx.Request("POST", "https://example.invalid")
    http_err = httpx.HTTPStatusError("429", request=req, response=resp)
    assert extract_retry_after_seconds(http_err) == 3.0
    assert policy.get_delay(0, error=http_err) == 3.0


@pytest.mark.asyncio
async def test_stream_drop_discards_partial_tool_call_and_failover_model_recovers(tmp_path: Path):
    target = tmp_path / "f.py"
    target.write_text("x = 1\n", encoding="utf-8")

    cfg, app_ctx, rt = _make_runtime(tmp_path)
    cfg.agent.fallback_provider = "openrouter"
    cfg.agent.fallback_model = "fallback-model"
    state = rt.create_session(provider="fake", model="primary-model")

    calls = 0

    class DroppingPrimaryProvider(FakeProvider):
        async def stream(self, request: ModelRequest):
            nonlocal calls
            calls += 1
            if calls == 1:
                # Emits partial tool call THEN drops mid-stream with transient timeout -> MUST discard partial tool call!
                yield ModelEvent(
                    event_type="tool_call_delta",
                    tool_call=ToolCall(id="bad_partial", name="write_file", arguments='{"path": "f.py", "content": "BAD'),
                )
                raise RuntimeError("429 rate limit exceeded")
            raise RuntimeError("503 service unavailable")

    primary = DroppingPrimaryProvider(turns=[])
    fallback_fake = FakeProvider(turns=[ScriptedTurn(text="Recovered on fallback provider.")])

    loop = AgentLoop(
        provider=primary,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt="System.",
        retry_policy=RetryPolicy(max_retries=1, initial_delay=0.0, jitter=False),
    )

    with patch("Relay.agent.loop.create_provider", return_value=fallback_fake) as mock_fb:
        events = [ev async for ev in loop.run_turn(state, "Run task safely")]

    assert target.read_text(encoding="utf-8") == "x = 1\n"
    assert not any(ev.event_type == "tool_call_delta" for ev in events)
    mock_fb.assert_called_once()
    assert state.provider_name == "openrouter"
    assert state.model_name == "fallback-model"
    assert any(ev.event_type == "turn_completed" for ev in events)
    assert any(
        ev["event_type"] == "provider_failover"
        for ev in app_ctx.event_store.list_events_for_session(state.session_id)
    )


def test_message_conversion_matrix_and_golden_payloads_across_all_six_adapters():
    long_tool_out = "L" * 12000
    matrix_messages = [
        ModelMessage(role="system", content="System prompt: café ☕"),
        ModelMessage(role="user", content="First user msg 日本語"),
        ModelMessage(role="user", content="Consecutive user msg"),
        ModelMessage(
            role="assistant",
            content="",  # Empty text with multiple tool calls
            tool_calls=[
                ToolCall(id="call_1", name="read_file", arguments='{"path": "a.py"}'),
                ToolCall(id="call_2", name="search_code", arguments='{"query": "café"}'),
            ],
        ),
        ModelMessage(role="tool", content=long_tool_out, tool_call_id="call_1"),
        ModelMessage(role="tool", content="match line 1", tool_call_id="call_2"),
    ]
    tools = [
        ToolDefinition(
            name="read_file",
            description="Read a file",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        )
    ]

    # 1. Five OpenAI-compatible adapters
    openai_adapters = [
        ("openai", OpenAIProvider(api_key="k"), "gpt-4o"),
        ("openrouter", OpenRouterProvider(api_key="k"), "anthropic/claude-3.5-sonnet"),
        ("groq", GroqProvider(api_key="k"), "llama-3.3-70b-versatile"),
        ("gemini", GeminiProvider(api_key="k"), "gemini-2.0-flash"),
        ("ollama", OllamaProvider(), "qwen2.5-coder"),
    ]
    for pname, adapter, model_id in openai_adapters:
        req = ModelRequest(
            model=model_id,
            messages=matrix_messages,
            tools=tools,
            provider_options={"session_id": "sess-123"},
        )
        kwargs = adapter._build_chat_kwargs(req, stream=True)
        assert kwargs["model"] == model_id, pname
        assert kwargs["stream"] is True
        assert kwargs["stream_options"] == {"include_usage": True}
        assert len(kwargs["tools"]) == 1
        assert kwargs["tools"][0]["function"]["name"] == "read_file"
        msgs = kwargs["messages"]
        assert msgs[0]["role"] == "system"
        assert "café ☕" in json.dumps(msgs[0], ensure_ascii=False)
        assert msgs[3]["role"] == "assistant"
        assert msgs[3]["content"] == ""
        assert len(msgs[3]["tool_calls"]) == 2
        assert msgs[4]["role"] == "tool" and msgs[4]["tool_call_id"] == "call_1"
        assert len(msgs[4]["content"]) == 12000

    # OpenRouter adds sticky session_id in extra_body and cache_control on Anthropic route
    or_kwargs = openai_adapters[1][1]._build_chat_kwargs(
        ModelRequest(
            model="anthropic/claude-3.5-sonnet",
            messages=matrix_messages,
            tools=tools,
            provider_options={"session_id": "sess-123"},
        ),
        stream=True,
    )
    assert or_kwargs["extra_body"]["session_id"] == "sess-123"
    assert isinstance(or_kwargs["messages"][0]["content"], list)

    # supports_system_prompt=False (e.g. o1) folds system prompt into first user message cleanly
    o1_kwargs = openai_adapters[0][1]._build_chat_kwargs(
        ModelRequest(model="o1", messages=matrix_messages, tools=tools),
        stream=False,
    )
    assert all(m["role"] != "system" for m in o1_kwargs["messages"])
    assert "System prompt: café ☕" in o1_kwargs["messages"][0]["content"]

    # 2. Anthropic adapter: top-level system block, strict user/assistant alternation (merged consecutive user msgs & merged multi-tool results)
    anth = AnthropicProvider(api_key="k")
    anth_req = ModelRequest(model="claude-3-5-sonnet-20241022", messages=matrix_messages, tools=tools)
    anth_payload = anth._convert_request(anth_req)
    assert isinstance(anth_payload["system"], list)
    assert "café ☕" in anth_payload["system"][0]["text"]
    assert anth_payload["tools"][0]["cache_control"] == {"type": "ephemeral"}
    anth_msgs = anth_payload["messages"]
    # Strict role alternation: user -> assistant(tool_use x2) -> user(tool_result x2)
    assert [m["role"] for m in anth_msgs] == ["user", "assistant", "user"]
    assert len(anth_msgs[0]["content"]) == 2  # Merged consecutive user messages
    assert len(anth_msgs[1]["content"]) == 2  # Empty text omitted, 2 tool_use blocks kept
    assert [b["type"] for b in anth_msgs[2]["content"]] == ["tool_result", "tool_result"]
