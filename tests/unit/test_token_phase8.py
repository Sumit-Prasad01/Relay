"""Tests for Token Optimization Plan Phase 8: tool schema, MCP, and skills footprint."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from Relay.agent.loop import AgentLoop, ToolExecutionContext
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.cli import commands as cli_commands
from Relay.config.loader import load_config
from Relay.context.builder import ContextBuilder
from Relay.context.tokenizer import estimate_tokens
from Relay.integrations.skills import SkillManager
from Relay.providers.testing import FakeProvider, ScriptedTurn
from Relay.security.permissions import PermissionManager
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore
from Relay.tools.mcp.manager import MCPManager, MCPToolWrapper
from Relay.tools.registry import create_default_registry
from Relay.workflows.subagents import SpecialistSubagent


def test_tool_schema_token_snapshot_and_guidance(tmp_path: Path):
    reg = create_default_registry(PermissionManager(tmp_path, mode="ask"))
    schemas = reg.get_schemas()
    per_tool = {s.name: estimate_tokens(json.dumps(s.model_dump())) for s in schemas}
    total_tokens = sum(per_tool.values())

    # Baseline before Phase 8 was 1,975 tokens across 20 tools; Phase 8 keeps 24 tools under 1,960 tokens.
    assert len(schemas) == 24
    assert total_tokens <= 1960, f"Tool schema regression: total_tokens={total_tokens} breakdown={per_tool}"
    assert per_tool["search_code"] <= 200
    assert per_tool["edit_file"] <= 130

    by_name = {s.name: s for s in schemas}
    assert "line" in by_name["apply_patch"].description.lower()
    assert "uniquely" in by_name["edit_file"].description.lower()
    assert "load_skill" in by_name
    assert "delegate" in by_name
    assert "read_process_output" in by_name
    assert "stop_process" in by_name


@pytest.mark.asyncio
async def test_plan_mode_and_subagent_expose_only_permitted_schemas(tmp_path: Path):
    reg_plan = create_default_registry(PermissionManager(tmp_path, mode="plan"))
    plan_schemas = reg_plan.get_schemas()
    plan_names = {s.name for s in plan_schemas}

    for mutating in ("write_file", "edit_file", "multi_edit", "apply_patch", "run_command", "run_tests", "git_branch", "git_commit"):
        assert mutating not in plan_names
    for readonly in ("read_file", "search_code", "list_files", "find_files", "git_status", "load_skill"):
        assert readonly in plan_names

    # Plan mode AgentLoop forwards only read-only tool schemas in ModelRequest
    cfg = load_config(workspace_root=tmp_path)
    cfg.permission_mode = "plan"
    db = Database(tmp_path / "state.db")
    db.run_migrations()
    app_ctx = AppContext(
        config=cfg,
        workspace_root=tmp_path,
        db=db,
        session_store=SessionStore(db),
        event_store=EventStore(db),
    )
    rt = AgentRuntime(app_context=app_ctx, permission_manager=PermissionManager(tmp_path, mode="plan"))
    state = rt.create_session(provider="fake", model="fake-model")

    fake = FakeProvider(turns=[ScriptedTurn(text="Read-only plan complete.")])
    loop = AgentLoop(
        provider=fake,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt=rt.base_system_prompt,
    )
    async for _ in loop.run_turn(state, "Propose a refactoring plan."):
        pass

    assert len(fake.requests) == 1
    sent_names = {t.name for t in (fake.requests[0].tools or [])}
    assert sent_names == plan_names

    # Subagent receives only tools in its allowed_tools (and further filtered in plan mode)
    full_reg = create_default_registry(PermissionManager(tmp_path, mode="ask"))
    sub_ask = SpecialistSubagent(
        name="coder",
        role="Implementer",
        system_prompt="Edit code.",
        allowed_tools=["read_file", "edit_file"],
        provider=fake,
        base_registry=full_reg,
        permission_manager=PermissionManager(tmp_path, mode="ask"),
    )
    assert [s.name for s in sub_ask.scoped_registry.get_schemas()] == ["edit_file", "read_file"]

    sub_plan = SpecialistSubagent(
        name="coder_plan",
        role="Planner",
        system_prompt="Read only.",
        allowed_tools=["read_file", "edit_file"],
        provider=fake,
        base_registry=full_reg,
        permission_manager=PermissionManager(tmp_path, mode="plan"),
    )
    assert [s.name for s in sub_plan.scoped_registry.get_schemas()] == ["read_file"]


def test_mcp_config_threshold_warning_and_slash_mcp_toggle(tmp_path: Path, caplog):
    relay_dir = tmp_path / ".relay"
    relay_dir.mkdir()
    (relay_dir / "config.toml").write_text(
        "\n".join(
            [
                "[mcp]",
                "schema_warn_threshold_tokens = 100",
                "",
                "[mcp.servers.github]",
                'command = "npx"',
                'args = ["-y", "@modelcontextprotocol/server-github"]',
                "enabled = true",
                "trusted = true",
                "",
                "[mcp.servers.slack]",
                'command = "npx"',
                "enabled = false",
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_config(workspace_root=tmp_path)
    assert cfg.mcp.servers["github"].enabled is True
    assert cfg.mcp.servers["github"].trusted is True
    assert cfg.mcp.servers["slack"].enabled is False

    fake_client = MagicMock()
    fake_client.list_tools.return_value = [
        {
            "name": "list_issues",
            "description": "List repository issues with filters, pagination, labels, assignees, milestones, and sorting options.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "Owner/repo name"},
                    "state": {"type": "string", "enum": ["open", "closed", "all"], "description": "Issue state"},
                    "labels": {"type": "array", "items": {"type": "string"}, "description": "Filter labels"},
                },
            },
        },
        {
            "name": "create_issue",
            "description": "Open a new repository issue with title, body, labels, and optional assignee list.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "Owner/repo name"},
                    "title": {"type": "string", "description": "Issue title"},
                    "body": {"type": "string", "description": "Markdown issue body"},
                },
            },
        },
    ]

    reg = create_default_registry(PermissionManager(tmp_path, mode="ask"))
    mgr = MCPManager(tmp_path)
    with patch("Relay.tools.mcp.manager.MCPStdioClient", return_value=fake_client), caplog.at_level(
        logging.DEBUG, logger="Relay"
    ):
        attached = mgr.attach_from_config(reg, cfg.mcp)

    assert attached == 2
    assert any(s.name == "mcp__github__list_issues" for s in reg.get_schemas())
    assert mgr.last_schema_warning is not None
    assert "exceeds 100" in mgr.last_schema_warning
    assert any("MCP tool schemas consume" in rec.message for rec in caplog.records)

    # Disabling MCP server removes schemas and blocks execution
    reg.disable_mcp_server("github")
    assert all(not s.name.startswith("mcp__github__") for s in reg.get_schemas())
    ctx = ToolExecutionContext(workspace_root=tmp_path, session_id="s-mcp", session_store=None, snapshots=None)
    blocked = reg.execute("mcp__github__list_issues", {"repo": "a/b"}, ctx)
    assert blocked.success is False
    assert "disabled" in blocked.content.lower()

    # Interactive /mcp list, disable, enable via slash commands
    (relay_dir / "config.toml").write_text("", encoding="utf-8")
    mock_repl = MagicMock()
    mock_repl.prompt.side_effect = [
        "/mcp list",
        "/mcp disable github",
        "/mcp list",
        "/mcp enable github",
        "/quit",
    ]
    printed: list[str] = []

    mcp_wrapper = MCPToolWrapper(
        server_name="github",
        original_name="list_issues",
        description="List issues",
        parameters={"type": "object", "properties": {}},
        category="read",
        client=fake_client,
    )
    orig_rt_init = AgentRuntime.__init__

    def _patched_rt_init(self, *args, **kwargs):
        orig_rt_init(self, *args, **kwargs)
        self.tool_registry.register(mcp_wrapper)

    with patch.object(AgentRuntime, "__init__", _patched_rt_init), patch(
        "Relay.cli.commands.prompt_credentials_interactive",
        return_value=("groq", "llama-3.3-70b-versatile", "gsk-test"),
    ), patch("Relay.cli.commands.save_provider_credential"), patch(
        "Relay.cli.commands.print_session_card"
    ), patch("prompt_toolkit.PromptSession", return_value=mock_repl), patch(
        "Relay.cli.commands.console.print",
        side_effect=lambda *a, **k: printed.append(" ".join(str(x) for x in a)),
    ):
        cli_commands.interactive_session(workspace=tmp_path)

    joined = "\n".join(printed)
    assert "github" in joined
    assert "Disabled MCP server 'github'" in joined
    assert "Enabled MCP server 'github'" in joined


@pytest.mark.asyncio
async def test_skills_metadata_only_prompt_cap_load_skill_tool_and_explicit_mention(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RELAY_CONFIG_DIR", str(tmp_path / "_relay_user_cfg"))
    skills_root = tmp_path / ".agents" / "skills"
    for idx in range(6):
        sdir = skills_root / f"skill-{idx:02d}"
        sdir.mkdir(parents=True)
        (sdir / "SKILL.md").write_text(
            "---\n"
            f"name: skill-{idx:02d}\n"
            f"description: Short summary for skill {idx:02d} handling specialized workflow tasks cleanly.\n"
            "---\n"
            f"SECRET_SKILL_BODY_{idx:02d}: Detailed multi-step procedure that must NOT be in system prompt.\n",
            encoding="utf-8",
        )

    mgr = SkillManager(tmp_path)
    full_meta = mgr.format_skills_for_prompt()
    assert "<skills>" in full_meta
    assert "skill-00" in full_meta
    assert "SECRET_SKILL_BODY_00" not in full_meta

    # Cap strictly bounds the formatted <skills> block
    capped = mgr.format_skills_for_prompt(max_tokens=45)
    assert estimate_tokens(capped) <= 45
    assert "omitted" in capped

    # ContextBuilder uses max_skills_tokens cap and excludes full bodies
    cfg = load_config(workspace_root=tmp_path)
    cfg.context.max_skills_tokens = 60
    cb = ContextBuilder(tmp_path, context_config=cfg.context)
    sys_prompt = cb.build_system_prompt("Base system prompt.")
    assert "<skills>" in sys_prompt
    assert "SECRET_SKILL_BODY_00" not in sys_prompt

    # load_skill tool loads full body on demand (once workspace skills are trusted) & handles unknown skills cleanly
    reg = create_default_registry(PermissionManager(tmp_path, mode="plan"))
    ctx = ToolExecutionContext(workspace_root=tmp_path, session_id="s-skill", session_store=None, snapshots=None)
    from Relay.security.approval import ApprovalHandler

    with patch.object(ApprovalHandler, "request_approval", return_value=True):
        loaded = reg.execute("load_skill", {"name": "skill-02"}, ctx)
        assert loaded.success is True
        assert "SECRET_SKILL_BODY_02" in loaded.content

        missing = reg.execute("load_skill", {"name": "no-such-skill"}, ctx)
        assert missing.success is False
        assert "skill-00" in missing.content

    # Explicit user mention @skill-01 injects full body in volatile turn message without bloating system prompt
    db = Database(tmp_path / "skills.db")
    db.run_migrations()
    app_ctx = AppContext(
        config=cfg,
        workspace_root=tmp_path,
        db=db,
        session_store=SessionStore(db),
        event_store=EventStore(db),
    )
    rt = AgentRuntime(app_context=app_ctx, permission_manager=PermissionManager(tmp_path, mode="ask"))
    state = rt.create_session(provider="fake", model="fake-model")

    fake = FakeProvider(turns=[ScriptedTurn(text="Applied @skill-01 guidance.")])
    loop = AgentLoop(
        provider=fake,
        tool_registry=rt.tool_registry,
        context_builder=rt.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=cfg,
        base_system_prompt=rt.base_system_prompt,
    )
    async for _ in loop.run_turn(state, "Please follow @skill-01 to proceed."):
        pass

    assert len(fake.requests) == 1
    sys_msg = fake.requests[0].messages[0].content
    last_msg = fake.requests[0].messages[-1].content
    assert "SECRET_SKILL_BODY_01" not in sys_msg
    assert '<skill name="skill-01">' in last_msg
    assert "SECRET_SKILL_BODY_01" in last_msg
