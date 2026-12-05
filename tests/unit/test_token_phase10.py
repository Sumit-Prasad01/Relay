"""Tests for Token Plan Phase 10: output token discipline, reasoning stripping, and read_cache invalidation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from Relay.agent.loop import AgentLoop
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.config.loader import load_config
from Relay.providers.anthropic_adapter import AnthropicProvider
from Relay.providers.base import (
    ModelMessage,
    ModelRequest,
    ToolCall,
    ToolDefinition,
    UsageInfo,
    strip_reasoning_blocks,
)
from Relay.providers.openai_compatible import OpenAICompatibleProvider
from Relay.providers.testing import FakeProvider, ScriptedTurn
from Relay.security.permissions import PermissionManager
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore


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
    rt = AgentRuntime(app_context=app_ctx, permission_manager=PermissionManager(tmp_path, mode=mode))
    return cfg, app_ctx, rt


def test_strip_reasoning_blocks_and_adapter_history_hygiene():
    """Adapters strip <think>/<thinking> blocks from prior assistant messages without dropping tool calls."""
    raw = "<think>\nstep 1\nstep 2\n</think>\nFinal answer here."
    assert strip_reasoning_blocks(raw) == "Final answer here."
    assert strip_reasoning_blocks("<thinking>internal</thinking>") == ""
    assert strip_reasoning_blocks("Regular message < 3") == "Regular message < 3"

    msgs = [
        ModelMessage(role="system", content="Sys"),
        ModelMessage(role="user", content="Hi <think>user literal kept</think>"),
        ModelMessage(
            role="assistant",
            content="<think>secret reasoning</think>Calling tool",
            tool_calls=[ToolCall(id="tc1", name="read_file", arguments='{"path": "a.py"}')],
        ),
        ModelMessage(role="tool", tool_call_id="tc1", content="file body"),
        ModelMessage(role="assistant", content="<thinking>more thoughts</thinking>Done."),
    ]
    req = ModelRequest(
        model="claude-3-5-sonnet-20241022",
        messages=msgs,
        tools=[ToolDefinition(name="read_file", description="Read", parameters={"type": "object"})],
    )

    oai = OpenAICompatibleProvider(name="openai", base_url="https://example.invalid/v1", api_key="k")
    oai_msgs = oai._convert_messages(msgs)
    assert "user literal kept" in oai_msgs[1]["content"]
    assert "secret reasoning" not in oai_msgs[2]["content"]
    assert oai_msgs[2]["content"] == "Calling tool"
    assert len(oai_msgs[2]["tool_calls"]) == 1
    assert oai_msgs[4]["content"] == "Done."

    ant = AnthropicProvider(api_key="k")
    ant_payload = ant._convert_request(req)
    ant_msgs = ant_payload["messages"]
    assert "user literal kept" in str(ant_msgs[0]["content"])
    ast_tool_turn = ant_msgs[1]["content"]
    assert any(isinstance(b, dict) and b.get("type") == "tool_use" for b in ast_tool_turn)
    assert "secret reasoning" not in json.dumps(ast_tool_turn)
    assert "more thoughts" not in json.dumps(ant_msgs[3]["content"])


@pytest.mark.asyncio
async def test_max_output_tokens_tool_turn_cap_and_length_bump(tmp_path: Path):
    """Tool turns respect agent.tool_turn_max_output_tokens + 15% reserve ceiling, and bump overrides cleanly."""
    cfg, app_ctx, rt = _make_runtime(tmp_path, mode="full-auto")
    cfg.agent.tool_turn_max_output_tokens = 2048
    cfg.agent.max_output_tokens_bump = 8192
    state = rt.create_session(provider="openai", model="gpt-4o")

    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[ToolCall(id="c1", name="read_file", arguments='{"path": "trunc')],
                finish_reason="length",
                usage=UsageInfo(prompt_tokens=100, completion_tokens=50),
            ),
            ScriptedTurn(
                text="Done after output token bump.",
                usage=UsageInfo(prompt_tokens=120, completion_tokens=20),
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
    async for _ in loop.run_turn(state, "List workspace files"):
        pass

    assert len(fake.requests) == 2
    assert fake.requests[0].max_output_tokens == 2048
    assert fake.requests[1].max_output_tokens == 8192


@pytest.mark.asyncio
async def test_targeted_read_cache_invalidation_and_command_risk_rules(tmp_path: Path):
    """Editing a.py invalidates a.py + aggregates while preserving b.py cache; non-read-only commands clear all."""
    (tmp_path / "a.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("OTHER = 2\n", encoding="utf-8")
    cfg, app_ctx, rt = _make_runtime(tmp_path, mode="full-auto")
    state = rt.create_session(provider="openai", model="gpt-4o")

    # Sequence within a single turn:
    # 1. Read a.py and b.py (both cached)
    # 2. Run read-only command (`ls`) -> must NOT clear cache
    # 3. Edit a.py (`edit_file`) -> invalidates a.py ONLY, keeps b.py cached
    # 4. Re-read b.py (hits read_cache -> "Already executed") + re-read a.py (fresh read shows VALUE = 99)
    # 5. Run mutating command (`python -c "..."`) -> clears ALL read_cache
    # 6. Re-read b.py (fresh read, NOT cache hit)
    # 7. Final response
    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    ToolCall(id="r_a1", name="read_file", arguments='{"path": "a.py"}'),
                    ToolCall(id="r_b1", name="read_file", arguments='{"path": "b.py"}'),
                ]
            ),
            ScriptedTurn(
                tool_calls=[ToolCall(id="cmd_ro", name="run_command", arguments='{"command": "ls"}')]
            ),
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        id="ed_a",
                        name="edit_file",
                        arguments=json.dumps({"path": "a.py", "old_str": "VALUE = 1", "new_str": "VALUE = 99"}),
                    )
                ]
            ),
            ScriptedTurn(
                tool_calls=[
                    ToolCall(id="r_b2", name="read_file", arguments='{"path": "b.py"}'),
                    ToolCall(id="r_a2", name="read_file", arguments='{"path": "a.py"}'),
                ]
            ),
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        id="cmd_mut",
                        name="run_command",
                        arguments=json.dumps({"command": 'python -c "print(123)"'}),
                    )
                ]
            ),
            ScriptedTurn(
                tool_calls=[ToolCall(id="r_b3", name="read_file", arguments='{"path": "b.py"}')]
            ),
            ScriptedTurn(text="All read cache checks finished."),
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
    async for _ in loop.run_turn(state, "Exercise read_cache invalidation rules"):
        pass

    by_call = {m.tool_call_id: m.content for m in state.messages if m.role == "tool" and m.tool_call_id}
    assert "Already executed 'read_file'" in by_call["r_b2"]
    assert "VALUE = 99" in by_call["r_a2"]
    assert "Already executed 'read_file'" not in by_call["r_a2"]
    assert "OTHER = 2" in by_call["r_b3"]
    assert "Already executed 'read_file'" not in by_call["r_b3"]
