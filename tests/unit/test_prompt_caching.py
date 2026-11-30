"""Unit tests for Token Plan Phase 4: prompt prefix stability and provider caching."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from Relay.agent.loop import AgentLoop
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.config.loader import load_config
from Relay.config.schemas import ProviderConfig
from Relay.context.builder import ContextBuilder
from Relay.providers.anthropic_adapter import AnthropicProvider
from Relay.providers.base import (
    ModelCapabilities,
    ModelMessage,
    ModelRequest,
    ToolCall,
    ToolDefinition,
    UsageInfo,
)
from Relay.providers.factory import create_provider
from Relay.providers.openai_compatible import OpenAICompatibleProvider
from Relay.providers.testing import FakeProvider, ScriptedTurn
from Relay.security.permissions import PermissionManager
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore
from Relay.tools.base import BaseTool, ToolResult
from Relay.tools.registry import ToolRegistry


def _count_cache_control(obj) -> int:
    if isinstance(obj, dict):
        count = 1 if "cache_control" in obj else 0
        return count + sum(_count_cache_control(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_cache_control(v) for v in obj)
    return 0


def test_prefix_stability_across_timestamps_and_dirty_git_state(tmp_path: Path):
    (tmp_path / "AGENTS.md").write_text("Keep code clean.", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")

    builder = ContextBuilder(workspace_root=tmp_path)
    base_prompt = "Static system instructions."

    t1 = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 2, 15, 22, 30, tzinfo=timezone.utc)

    with patch("Relay.context.builder.datetime") as mock_dt:
        mock_dt.now.return_value = t1
        sys1 = builder.build_system_prompt(base_prompt)
        vol1 = builder.build_volatile_context(changed_files=[])

    # Modify a file on disk to simulate git dirty state change and advance clock
    (tmp_path / "dirty.py").write_text("x = 1\n", encoding="utf-8")
    with patch("Relay.context.builder.datetime") as mock_dt:
        mock_dt.now.return_value = t2
        sys2 = builder.build_system_prompt(base_prompt)
        vol2 = builder.build_volatile_context(changed_files=["dirty.py"])

    assert sys1.encode("utf-8") == sys2.encode("utf-8")
    assert "time:" not in sys1
    assert "2026-01-01 10:00 UTC" in vol1
    assert "2026-02-15 22:30 UTC" in vol2
    assert "modified_files: dirty.py" in vol2

    # Volatile block attaches to trailing user message without mutating stored history
    msgs = [ModelMessage(role="user", content="Fix bug")]
    fit = builder.fit_messages(sys1, msgs, volatile_context=vol2)
    assert fit[0].content == sys1
    assert "<runtime-context>" in fit[-1].content
    assert "<runtime-context>" not in msgs[0].content


def test_tool_schemas_sorted_deterministically():
    class DummyTool(BaseTool):
        category = "read"
        description = "dummy"
        parameters = {"type": "object", "properties": {"z": {"type": "string"}, "a": {"type": "string"}}}

        def __init__(self, tool_name: str):
            self.name = tool_name

        def run(self, arguments, context):
            return ToolResult(content="ok")

    reg1 = ToolRegistry()
    for name in ("mcp__srv__zeta", "read_file", "mcp__srv__alpha", "edit_file"):
        reg1.register(DummyTool(name))

    reg2 = ToolRegistry()
    for name in ("edit_file", "mcp__srv__alpha", "read_file", "mcp__srv__zeta"):
        reg2.register(DummyTool(name))

    s1 = [t.model_dump() for t in reg1.get_schemas()]
    s2 = [t.model_dump() for t in reg2.get_schemas()]
    assert [t["name"] for t in s1] == ["edit_file", "mcp__srv__alpha", "mcp__srv__zeta", "read_file"]
    assert s1 == s2


def test_anthropic_explicit_cache_control_and_other_providers_clean():
    tools = [
        ToolDefinition(name="write_file", description="Write", parameters={"z": 1, "a": 2}),
        ToolDefinition(name="read_file", description="Read", parameters={"type": "object"}),
    ]
    messages = [
        ModelMessage(role="system", content="Static system"),
        ModelMessage(role="user", content="Read foo.py"),
        ModelMessage(
            role="assistant",
            content="Reading",
            tool_calls=[
                ToolCall(id="c1", name="read_file", arguments='{"path": "foo.py"}'),
                ToolCall(id="c2", name="read_file", arguments='{"path": "bar.py"}'),
            ],
        ),
        ModelMessage(role="tool", content="foo content", tool_call_id="c1"),
        ModelMessage(role="tool", content="bar content", tool_call_id="c2"),
        ModelMessage(role="user", content="Continue"),
    ]
    req = ModelRequest(model="claude-3-5-sonnet-20241022", messages=messages, tools=tools)

    anth = AnthropicProvider(api_key="sk-ant-test", prompt_caching=True)
    payload = anth._convert_request(req)

    # 3 breakpoints: system[-1], tools[-1], messages[-2] (never exceeds 4)
    total_bp = _count_cache_control(payload)
    assert total_bp == 3
    assert payload["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert [t["name"] for t in payload["tools"]] == ["read_file", "write_file"]
    assert payload["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    # Parallel tool_results coalesced into one user message with cache_control on last block
    assert payload["messages"][-2]["role"] == "user"
    assert len(payload["messages"][-2]["content"]) == 2
    assert payload["messages"][-2]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    # Parameter keys serialized deterministically
    assert list(payload["tools"][1]["input_schema"].keys()) == ["a", "z"]

    # Config switch disables explicit caching
    cfg = ProviderConfig(prompt_caching=False)
    anth_off = create_provider("anthropic", config=cfg, api_key="sk-ant-test")
    off_payload = anth_off._convert_request(req)
    assert _count_cache_control(off_payload) == 0
    assert isinstance(off_payload["system"], str)

    # OpenAI-compatible payloads NEVER contain Anthropic cache_control fields
    oai = OpenAICompatibleProvider(name="openai", base_url="https://api.openai.com/v1", api_key="sk-test")
    oai_tools = oai._convert_tools(tools)
    oai_msgs = oai._convert_messages(messages)
    assert _count_cache_control({"tools": oai_tools, "messages": oai_msgs}) == 0
    assert [t["function"]["name"] for t in oai_tools] == ["read_file", "write_file"]
    assert json.dumps(oai_tools[1]["function"]["parameters"]) == '{"a": 2, "z": 1}'


def test_openrouter_explicit_cache_control_only_for_anthropic_routes_and_sticky_session():
    from Relay.providers.openrouter_adapter import OpenRouterProvider

    tools = [ToolDefinition(name="read_file", description="Read", parameters={"type": "object"})]
    messages = [
        ModelMessage(role="system", content="Static system"),
        ModelMessage(role="user", content="First turn"),
        ModelMessage(role="assistant", content="Working on it"),
        ModelMessage(role="user", content="Follow up"),
    ]

    or_provider = OpenRouterProvider(api_key="sk-or-test", prompt_caching=True)

    # 1. Anthropic route via OpenRouter gets explicit cache_control + sticky session_id
    req_claude = ModelRequest(
        model="anthropic/claude-sonnet-4-5",
        messages=messages,
        tools=tools,
        provider_options={"session_id": "sess_abc"},
    )
    kw_claude = or_provider._build_chat_kwargs(req_claude, stream=True)
    assert kw_claude["extra_body"] == {"session_id": "sess_abc"}
    assert _count_cache_control(kw_claude) == 2
    assert kw_claude["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert kw_claude["messages"][-2]["content"][0]["cache_control"] == {"type": "ephemeral"}

    # 2. Implicit-caching routes (OpenAI / Gemini) via OpenRouter stay clean without cache_control
    for model_id in ("openai/gpt-4o", "google/gemini-2.5-pro"):
        req_other = ModelRequest(
            model=model_id,
            messages=messages,
            tools=tools,
            provider_options={"session_id": "sess_abc"},
        )
        kw_other = or_provider._build_chat_kwargs(req_other, stream=True)
        assert _count_cache_control(kw_other) == 0
        assert kw_other["extra_body"] == {"session_id": "sess_abc"}

    # 3. prompt_caching=False via config disables cache_control on OpenRouter too
    or_off = create_provider("openrouter", config=ProviderConfig(prompt_caching=False), api_key="sk-or-test")
    kw_off = or_off._build_chat_kwargs(req_claude, stream=False)
    assert _count_cache_control(kw_off) == 0


@pytest.mark.asyncio
async def test_consecutive_zero_cache_ratio_logs_debug_warning(tmp_path: Path, caplog):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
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
    state = rt.create_session(provider="fake", model="claude-3-5-sonnet-20241022")

    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[{"id": "c1", "name": "list_files", "arguments": '{"path": "."}'}],
                usage=UsageInfo(prompt_tokens=500, completion_tokens=20, cached_tokens=0, total_tokens=520),
            ),
            ScriptedTurn(
                tool_calls=[{"id": "c2", "name": "read_file", "arguments": '{"path": "a.py"}'}],
                usage=UsageInfo(prompt_tokens=600, completion_tokens=20, cached_tokens=0, total_tokens=620),
            ),
            ScriptedTurn(
                tool_calls=[{"id": "c3", "name": "get_environment", "arguments": "{}"}],
                usage=UsageInfo(prompt_tokens=700, completion_tokens=20, cached_tokens=0, total_tokens=720),
            ),
            ScriptedTurn(
                text="Done.",
                usage=UsageInfo(prompt_tokens=800, completion_tokens=10, cached_tokens=500, total_tokens=810),
            ),
        ],
        capabilities=ModelCapabilities(
            tool_calling=True,
            streaming=True,
            supports_prompt_caching=True,
        ),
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
    with caplog.at_level(logging.WARNING, logger="Relay.agent.loop"):
        async for _ in loop.run_turn(state, "Check files"):
            pass

    assert "Prompt cache hit ratio was 0%" in caplog.text
    assert state.cached_tokens_used == 500
