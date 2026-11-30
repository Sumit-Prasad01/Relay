"""Unit, property, cache-stability, and replay tests for Token Plan Phase 3 elision."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from Relay.agent.loop import AgentLoop
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.config.loader import load_config
from Relay.config.schemas import ElisionConfig
from Relay.context.elision import build_model_view, build_model_view_with_stats
from Relay.context.tokenizer import TokenEstimator
from Relay.providers.anthropic_adapter import AnthropicProvider
from Relay.providers.base import ModelMessage, ModelRequest, ToolCall, UsageInfo
from Relay.providers.testing import FakeProvider, ScriptedTurn
from Relay.security.permissions import PermissionManager
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore


def _assert_pairing_and_roles(messages: list[ModelMessage]) -> None:
    expected_ids: list[str] = []
    seen_ids: set[str] = set()
    for i, m in enumerate(messages):
        if m.role == "system":
            assert i == 0
        elif m.role == "assistant" and m.tool_calls:
            assert not expected_ids, "Unclosed tool_calls before next assistant message"
            for tc in m.tool_calls:
                assert tc.id
                expected_ids.append(tc.id)
        elif m.role == "tool":
            assert m.tool_call_id in expected_ids, f"Orphaned tool message {m.tool_call_id}"
            expected_ids.remove(m.tool_call_id)
            seen_ids.add(m.tool_call_id)
        else:
            assert not expected_ids, f"Expected tool results {expected_ids} before {m.role}"
    assert not expected_ids, f"Dangling tool_calls without tool results: {expected_ids}"

    # Verify Anthropic adapter converts without error
    adapter = AnthropicProvider(api_key="sk-ant-test")
    payload = adapter._convert_request(ModelRequest(model="claude-3-5-sonnet-20241022", messages=messages))
    assert isinstance(payload["messages"], list)


def _sample_rich_conversation() -> list[ModelMessage]:
    big_file = "\n".join(f"line_{i} = {i}" for i in range(60))
    big_search = "\n".join(f"src/mod_{i}.py:{i}: match_symbol()" for i in range(40))
    return [
        ModelMessage(role="user", content="Original user goal: refactor calculator and verify."),
        # 1. Executed write_file (Rule 1)
        ModelMessage(
            role="assistant",
            content="Creating scratch.py",
            tool_calls=[
                ToolCall(
                    id="c_write",
                    name="write_file",
                    arguments=json.dumps({"path": "scratch.py", "content": big_file}),
                )
            ],
        ),
        ModelMessage(role="tool", content="Successfully wrote 600 characters to scratch.py.", tool_call_id="c_write"),
        # 2. Failed invalid_arguments self-correction (Rule 5)
        ModelMessage(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="c_bad", name="edit_file", arguments="{bad json")],
        ),
        ModelMessage(
            role="tool",
            content="Invalid tool arguments for 'edit_file': Malformed JSON arguments",
            tool_call_id="c_bad",
        ),
        # 3. Read file that gets superseded by later edit (Rule 2)
        ModelMessage(
            role="assistant",
            content="Reading app.py",
            tool_calls=[ToolCall(id="c_read_1", name="read_file", arguments='{"path": "app.py"}')],
        ),
        ModelMessage(role="tool", content="def run():\n    return 1\n" * 40, tool_call_id="c_read_1"),
        # 4. Duplicate read of helper.py (Rule 3) & bulky search_code (Rule 4)
        ModelMessage(
            role="assistant",
            content="Searching and reading helper.py",
            tool_calls=[
                ToolCall(id="c_read_dup", name="read_file", arguments='{"path": "helper.py"}'),
                ToolCall(id="c_search", name="search_code", arguments='{"query": "match_symbol"}'),
            ],
        ),
        ModelMessage(role="tool", content="helper v1\n" * 80, tool_call_id="c_read_dup"),
        ModelMessage(role="tool", content=big_search, tool_call_id="c_search"),
        # 5. User guidance redirect (Rule 6 - must stay verbatim!) + denied call
        ModelMessage(
            role="assistant",
            content="Trying command",
            tool_calls=[
                ToolCall(id="c_instruct", name="run_command", arguments='{"command": "rm -rf tmp"}'),
                ToolCall(id="c_denied", name="run_command", arguments='{"command": "curl https://x.com"}'),
            ],
        ),
        ModelMessage(
            role="tool",
            content="User declined 'run_command' and gave explicit instructions to follow instead: Use pytest instead of rm.",
            tool_call_id="c_instruct",
        ),
        ModelMessage(
            role="tool",
            content="User rejected this tool execution." + (" extra detail" * 80),
            tool_call_id="c_denied",
        ),
        # Recent window (never elided when keep_recent_messages=8)
        ModelMessage(
            role="assistant",
            content="Editing app.py and re-reading helper.py",
            tool_calls=[
                ToolCall(id="c_edit", name="edit_file", arguments='{"path": "app.py", "old_str": "1", "new_str": "2"}'),
                ToolCall(id="c_read_latest", name="read_file", arguments='{"path": "helper.py"}'),
            ],
        ),
        ModelMessage(role="tool", content="Successfully updated 'app.py'.", tool_call_id="c_edit"),
        ModelMessage(role="tool", content="helper v1\n" * 80, tool_call_id="c_read_latest"),
        ModelMessage(role="user", content="Now wrap up."),
        ModelMessage(role="assistant", content="All done!"),
    ]


def test_elision_rules_and_disable_flag():
    msgs = _sample_rich_conversation()
    original_snapshot = copy.deepcopy(msgs)
    cfg = ElisionConfig(enabled=True, keep_recent_messages=5, elide_min_chars=600, elide_batch_size=1)

    res = build_model_view_with_stats(msgs, cfg=cfg)
    assert res.elided_count > 0
    # Original messages untouched
    assert msgs == original_snapshot

    elided = res.messages
    _assert_pairing_and_roles(elided)

    # Rule 1: write_file body elided with valid JSON & sha256
    write_asst = next(m for m in elided if m.tool_calls and m.tool_calls[0].id == "c_write")
    parsed_write = json.loads(write_asst.tool_calls[0].arguments)
    assert parsed_write["path"] == "scratch.py"
    assert parsed_write["content"].startswith("[file body elided: 60 lines, sha256=")

    # Rule 5: invalid_arguments pair dropped atomically
    assert not any(m.tool_call_id == "c_bad" for m in elided)
    assert not any(m.tool_calls and any(tc.id == "c_bad" for tc in m.tool_calls) for m in elided)

    # Rule 2: superseded read of app.py
    read1 = next(m for m in elided if m.tool_call_id == "c_read_1")
    assert read1.content == "[stale: app.py was modified after this read. Re-read if needed.]"

    # Rule 3: duplicate read of helper.py
    read_dup = next(m for m in elided if m.tool_call_id == "c_read_dup")
    assert read_dup.content == "[superseded by later identical read]"
    read_latest = next(m for m in elided if m.tool_call_id == "c_read_latest")
    assert read_latest.content.startswith("helper v1")

    # Rule 4: bulky search_code result elided
    search_msg = next(m for m in elided if m.tool_call_id == "c_search")
    assert "chars elided" in search_msg.content and "search_code" in search_msg.content

    # Rule 6: user_instructed kept verbatim, bulky user_denied compressed
    instruct_msg = next(m for m in elided if m.tool_call_id == "c_instruct")
    assert "Use pytest instead of rm." in instruct_msg.content
    denied_msg = next(m for m in elided if m.tool_call_id == "c_denied")
    assert denied_msg.content.startswith("[denied: run_command rejected")

    # User messages kept verbatim
    assert elided[0].content == "Original user goal: refactor calculator and verify."
    assert elided[-2].content == "Now wrap up."

    # Disabled config makes zero changes
    disabled_res = build_model_view_with_stats(msgs, cfg=ElisionConfig(enabled=False))
    assert disabled_res.elided_count == 0
    assert disabled_res.messages == msgs


@pytest.mark.parametrize("keep_recent", [0, 4, 8])
@pytest.mark.parametrize("batch_size", [1, 3, 6])
def test_elision_property_invariants_idempotent_and_pairing(keep_recent: int, batch_size: int):
    msgs = _sample_rich_conversation()
    cfg = ElisionConfig(
        enabled=True,
        keep_recent_messages=keep_recent,
        elide_min_chars=200,
        elide_batch_size=batch_size,
    )
    once = build_model_view(msgs, cfg=cfg)
    twice = build_model_view(once, cfg=cfg)

    # Determinism and idempotency
    assert once == build_model_view(msgs, cfg=cfg)
    assert twice == once

    # Pairing & role order
    _assert_pairing_and_roles(once)

    # User text preserved verbatim
    orig_user_texts = [m.content for m in msgs if m.role == "user"]
    out_user_texts = [m.content for m in once if m.role == "user"]
    assert out_user_texts == orig_user_texts

    # Token estimate strictly <= original
    assert TokenEstimator.estimate_messages(once) <= TokenEstimator.estimate_messages(msgs)


def test_elision_batch_prefix_cache_stability():
    cfg = ElisionConfig(enabled=True, keep_recent_messages=8, elide_min_chars=200, elide_batch_size=6)
    # Build a 20-message history (without invalid pairs) so older_len grows 6 -> 12 across 14..20
    msgs: list[ModelMessage] = [ModelMessage(role="user", content="Goal")]
    for i in range(9):
        cid = f"c_{i}"
        msgs.append(
            ModelMessage(
                role="assistant",
                content=f"Step {i}",
                tool_calls=[ToolCall(id=cid, name="search_code", arguments=json.dumps({"query": f"sym_{i}"}))],
            )
        )
        msgs.append(ModelMessage(role="tool", content=("match line\n" * 40), tool_call_id=cid))
    msgs.append(ModelMessage(role="assistant", content="Final"))

    # At N=14 (older_len=6), cutoff=6 (messages 0..5); prefix msgs[:5] is elided once
    out_14 = build_model_view(msgs[:14], cfg=cfg)
    prefix_len = 5  # aligned cutoff before assistant at index 5

    # Grow by 1..5 messages (< elide_batch_size=6): elided prefix stays byte-identical
    for k in (15, 16, 17, 18, 19):
        out_k = build_model_view(msgs[:k], cfg=cfg)
        assert out_k[:prefix_len] == out_14[:prefix_len]

    # At N=20 (older_len=12), next batch advances cutoff while earlier prefix remains byte-identical
    out_20 = build_model_view(msgs[:20], cfg=cfg)
    assert out_20[:prefix_len] == out_14[:prefix_len]
    assert "chars elided" in out_20[6].content


@pytest.mark.asyncio
async def test_replay_completes_after_elision_and_sqlite_retains_full_history(tmp_path: Path):
    (tmp_path / "app.py").write_text("def val():\n    return 1\n", encoding="utf-8")
    (tmp_path / "test_app.py").write_text("from app import val\n\ndef test_val():\n    assert val() == 2\n", encoding="utf-8")

    cfg = load_config(workspace_root=tmp_path)
    cfg.context.elision = ElisionConfig(enabled=True, keep_recent_messages=4, elide_min_chars=150, elide_batch_size=2)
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

    big_notes = "\n".join(f"note_line_{i}: architectural context padding" for i in range(40))

    # Multi-step scripted provider: writes notes.txt, reads app.py, runs failing tests, edits app.py,
    # sees stale/elided stub on earlier read/write, re-reads app.py, and finishes green!
    def step_6_verify_stub_and_reread(req, _idx):
        serialized = "\n".join(
            [m.content for m in req.messages]
            + [tc.arguments for m in req.messages if m.tool_calls for tc in m.tool_calls]
        )
        assert "[file body elided:" in serialized
        return ScriptedTurn(
            text="Re-reading app.py after elision and running tests.",
            tool_calls=[
                {"id": "c_reread", "name": "read_file", "arguments": '{"path": "app.py"}'},
                {"id": "c_test2", "name": "run_tests", "arguments": '{"command": "pytest -q"}'},
            ],
            usage=UsageInfo(prompt_tokens=600, completion_tokens=30, total_tokens=630),
        )

    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[{"id": "c1", "name": "write_file", "arguments": json.dumps({"path": "notes.txt", "content": big_notes})}],
                usage=UsageInfo(prompt_tokens=400, completion_tokens=80, total_tokens=480),
            ),
            ScriptedTurn(
                tool_calls=[{"id": "c2", "name": "read_file", "arguments": '{"path": "app.py"}'}],
                usage=UsageInfo(prompt_tokens=500, completion_tokens=20, total_tokens=520),
            ),
            ScriptedTurn(
                tool_calls=[{"id": "c3", "name": "run_command", "arguments": '{"command": "echo ' + ("x" * 250) + '"}'}],
                usage=UsageInfo(prompt_tokens=600, completion_tokens=20, total_tokens=620),
            ),
            ScriptedTurn(
                tool_calls=[{"id": "c4", "name": "edit_file", "arguments": '{"path": "app.py", "old_str": "return 1", "new_str": "return 2"}'}],
                usage=UsageInfo(prompt_tokens=700, completion_tokens=30, total_tokens=730),
            ),
            step_6_verify_stub_and_reread,
            ScriptedTurn(
                text="Completed fix and verified tests pass.",
                usage=UsageInfo(prompt_tokens=650, completion_tokens=20, total_tokens=670),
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
    events = [ev async for ev in loop.run_turn(state, "Fix app.py so tests pass")]
    assert any(e.event_type == "turn_completed" for e in events)
    assert "return 2" in (tmp_path / "app.py").read_text(encoding="utf-8")

    # SQLite stored history MUST retain full un-elided write_file arguments & command output
    stored_msgs = app_ctx.session_store.get_messages(state.session_id)
    assert any("note_line_39" in (m.get("raw_payload") or "") for m in stored_msgs)
    assert any("x" * 200 in m["content"] for m in stored_msgs)
