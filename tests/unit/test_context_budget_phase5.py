"""Unit tests for Token Plan Phase 5: discovery/retrieval budget caps, quality gates, and first-iteration retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from Relay.agent.loop import AgentLoop
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.cli.app import app
from Relay.config.loader import load_config
from Relay.config.schemas import ContextConfig, ElisionConfig
from Relay.context.builder import ContextBuilder
from Relay.context.elision import build_model_view_with_stats
from Relay.context.instructions import InstructionLoader
from Relay.context.ranking import RelevanceRanker, merge_overlapping_ranges
from Relay.context.tokenizer import TokenBudget, TokenEstimator
from Relay.providers.base import ModelMessage
from Relay.providers.testing import FakeProvider, ScriptedTurn
from Relay.security.permissions import PermissionManager
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore


def test_budget_caps_and_agents_md_truncation(tmp_path: Path):
    # Effective caps pick min(pct * window, abs_max)
    b128 = TokenBudget(max_context_tokens=128_000)
    assert b128.discovery_cap_tokens == 4_000
    assert b128.retrieval_cap_tokens == 8_000

    b16 = TokenBudget(max_context_tokens=16_000)
    assert b16.discovery_cap_tokens == 640
    assert b16.retrieval_cap_tokens == 1_280

    # Oversized AGENTS.md is truncated cleanly within discovery cap
    huge_agents = "\n".join(f"Rule {i}: always validate inputs and keep modules concise." for i in range(600))
    (tmp_path / "AGENTS.md").write_text(huge_agents, encoding="utf-8")

    builder = ContextBuilder(
        tmp_path,
        budget=TokenBudget(max_context_tokens=128_000),
        context_config=ContextConfig(discovery_max_pct=0.04, discovery_max_tokens=400),
    )
    sys_prompt = builder.build_system_prompt("Static base.")
    assert "truncated to" in sys_prompt
    # Discovery + AGENTS.md stays within 400 tokens (+ small rounding slack)
    rest = sys_prompt[len("Static base.") :].strip()
    assert TokenEstimator.estimate_text(rest) <= 420

    # Direct InstructionLoader cap check
    loaded = InstructionLoader(tmp_path).load_instructions(max_tokens=150)
    assert loaded is not None
    assert TokenEstimator.estimate_text(loaded) <= 155


def test_relay_init_template_recommends_brevity(tmp_path: Path):
    runner = CliRunner()
    res = runner.invoke(app, ["init", "--workspace", str(tmp_path)])
    assert res.exit_code == 0, res.output
    agents_text = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    assert "Keep this file concise" in agents_text


def test_retrieval_quality_gates_dedup_and_ast_summary(tmp_path: Path):
    # 1. Range deduplication
    assert merge_overlapping_ranges([(10, 15), (1, 5), (4, 11), (20, 22)]) == [(1, 15), (20, 22)]

    # 2. Low-relevance file below min_score is dropped rather than stuffing budget
    (tmp_path / "unrelated.py").write_text("def misc():\n    return 1\n", encoding="utf-8")
    (tmp_path / "payment_gateway.py").write_text(
        "\n".join(
            [
                "def charge_card(amount: int) -> bool:",
                "    return amount > 0",
                "",
                "def refund_card(tx_id: str) -> bool:",
                "    return bool(tx_id)",
            ]
        ),
        encoding="utf-8",
    )
    # Large matching Python file (> max_snippet_lines) triggers AST symbol summary
    big_lines = ["class InvoiceService:"]
    for i in range(60):
        big_lines.append(f"    def step_{i}(self):")
        big_lines.append(f"        # invoice processing {i}")
        big_lines.append(f"        return {i}")
    (tmp_path / "invoice_service.py").write_text("\n".join(big_lines), encoding="utf-8")

    ranker = RelevanceRanker(tmp_path)
    # Single keyword "payment" in filename gives score=2.0 -> dropped when min_score=2.5;
    # explicit filename mention gives >=10.0 -> included
    low_snips = ranker.retrieve_snippets("payment", min_score=2.5, max_tokens=8000)
    assert low_snips == []

    snips = ranker.retrieve_snippets(
        "Inspect payment_gateway.py and invoice_service.py for invoice",
        min_score=2.5,
        max_snippet_lines=20,
        max_tokens=8000,
    )
    paths = [s.path for s in snips]
    assert "payment_gateway.py" in paths
    assert "invoice_service.py" in paths
    assert "unrelated.py" not in paths
    inv = next(s for s in snips if s.path == "invoice_service.py")
    assert inv.summarized is True
    assert "[AST symbol summary]" in inv.content


@pytest.mark.asyncio
async def test_auto_retrieval_runs_only_on_first_iteration_and_can_be_disabled(tmp_path: Path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    cfg = load_config(workspace_root=tmp_path)
    cfg.context.auto_retrieval = "first_iteration"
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
            ScriptedTurn(tool_calls=[{"id": "c1", "name": "read_file", "arguments": '{"path": "calc.py"}'}]),
            ScriptedTurn(text="Read calc.py and verified."),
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
    async for _ in loop.run_turn(state, "Inspect calc.py please"):
        pass

    assert len(fake.requests) == 2
    req1_user = next(m for m in fake.requests[0].messages if m.role == "user")
    req2_user = next(m for m in fake.requests[1].messages if m.role == "user")
    assert "<retrieved-context>" in req1_user.content
    assert "<retrieved-context>" not in req2_user.content

    # auto_retrieval = "off" disables retrieval injection even on iteration 1
    cfg.context.auto_retrieval = "off"
    fake_off = FakeProvider(turns=[ScriptedTurn(text="Done.")])
    state_off = rt.create_session(provider="fake", model="fake-model")
    loop_off = AgentLoop(
        provider=fake_off,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt=rt.base_system_prompt,
    )
    async for _ in loop_off.run_turn(state_off, "Inspect calc.py please"):
        pass
    req_off_user = next(m for m in fake_off.requests[0].messages if m.role == "user")
    assert "<retrieved-context>" not in req_off_user.content


def test_elision_stubs_stale_retrieved_context_block():
    msgs = [
        ModelMessage(
            role="user",
            content="Fix calc.py\n\n<retrieved-context>\n### calc.py\n" + ("line = 1\n" * 40) + "</retrieved-context>",
        ),
        ModelMessage(role="assistant", content="Done."),
        ModelMessage(role="user", content="Next question"),
        ModelMessage(role="assistant", content="Answering."),
    ]
    res = build_model_view_with_stats(
        msgs,
        cfg=ElisionConfig(enabled=True, keep_recent_messages=2, elide_min_chars=100, elide_batch_size=1),
    )
    assert res.elided_count >= 1
    assert "<retrieved-context>" not in res.messages[0].content
    assert "retrieved-context ->" in res.messages[0].content
