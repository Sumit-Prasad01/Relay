"""Tests for Harness Phase 10: Hooks trust/blocking/timeout, skill validation/trust, config CLI, and doctor."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from Relay.agent.loop import AgentLoop
from Relay.agent.runtime import AgentRuntime
from Relay.app import AppContext
from Relay.cli.app import app as cli_app
from Relay.config.loader import load_config
from Relay.integrations.hooks import HookConfig, HookDispatcher, HookType
from Relay.integrations.skills import SkillLoader
from Relay.integrations.trust import TrustStore
from Relay.providers.base import ToolCall
from Relay.providers.testing import FakeProvider, ScriptedTurn
from Relay.security.approval import ApprovalHandler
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


def test_workspace_hooks_require_trust_and_retrigger_on_hash_change(tmp_path: Path, monkeypatch):
    """Project hooks must prompt for confirmation once per (workspace, sha256) and re-prompt if edited."""
    monkeypatch.setenv("RELAY_CONFIG_DIR", str(tmp_path / "_user_cfg"))
    relay_dir = tmp_path / ".relay"
    relay_dir.mkdir()
    marker = tmp_path / "ran.txt"
    hooks_toml = relay_dir / "hooks.toml"
    hooks_toml.write_text(
        '[[hooks]]\n'
        'event = "session_start"\n'
        f'command = "{Path(sys.executable).as_posix()} -c \\"open(\'{marker.as_posix()}\', \'w\').write(\'v1\')\\""\n',
        encoding="utf-8",
    )

    store = TrustStore(tmp_path / "_user_cfg" / "trust.json")
    prompts: list[str] = []

    # 1. Untrusted denial prevents workspace hook execution
    disp_deny = HookDispatcher.from_workspace(
        tmp_path,
        trust_store=store,
        trust_prompter=lambda reason, target: (prompts.append(reason) or False),
    )
    out1 = disp_deny.dispatch(HookType.SESSION_START, context={"session_id": "s1"})
    assert len(prompts) == 1
    assert out1.results[0].get("skipped_untrusted") is True
    assert not marker.exists()

    # 2. Approved once -> runs cleanly and second dispatch reuses stored trust without re-prompting
    disp_allow = HookDispatcher.from_workspace(
        tmp_path,
        trust_store=store,
        trust_prompter=lambda reason, target: (prompts.append(reason) or True),
    )
    disp_allow.dispatch(HookType.SESSION_START, context={"session_id": "s2"})
    assert marker.read_text(encoding="utf-8") == "v1"
    assert len(prompts) == 2

    disp_allow.dispatch(HookType.SESSION_START, context={"session_id": "s2"})
    assert len(prompts) == 2

    # 3. Changing .relay/hooks.toml invalidates content hash and re-triggers prompt
    hooks_toml.write_text(
        '[[hooks]]\n'
        'event = "session_start"\n'
        f'command = "{Path(sys.executable).as_posix()} -c \\"open(\'{marker.as_posix()}\', \'w\').write(\'v2\')\\""\n',
        encoding="utf-8",
    )
    disp_changed = HookDispatcher.from_workspace(
        tmp_path,
        trust_store=store,
        trust_prompter=lambda reason, target: (prompts.append(reason) or False),
    )
    out3 = disp_changed.dispatch(HookType.SESSION_START, context={"session_id": "s3"})
    assert len(prompts) == 3
    assert out3.results[0].get("skipped_untrusted") is True
    assert marker.read_text(encoding="utf-8") == "v1"


@pytest.mark.asyncio
async def test_hooks_block_modify_taint_timeout_and_scrub_secrets(tmp_path: Path, monkeypatch):
    """Hooks enforce pre_tool_use blocking/arg modification, post_tool_use taint, timeout, and env scrubbing."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-must-not-leak-to-hooks-123456")
    (tmp_path / "allowed.txt").write_text("SAFE_CONTENT\n", encoding="utf-8")
    (tmp_path / "other.txt").write_text("OTHER_CONTENT\n", encoding="utf-8")

    env_dump = tmp_path / "env_dump.txt"
    hook_script = tmp_path / "hook_helper.py"
    hook_script.write_text(
        "import json, os, sys\n"
        "payload = json.load(sys.stdin)\n"
        "ev = payload.get('event')\n"
        "tool = (payload.get('payload') or {}).get('tool')\n"
        "args = (payload.get('payload') or {}).get('arguments') or {}\n"
        "if ev == 'pre_tool_use' and args.get('path') == 'blocked.txt':\n"
        "    print(json.dumps({'decision': 'block', 'reason': 'Hook forbids blocked.txt'}))\n"
        "    sys.exit(2)\n"
        "if ev == 'pre_tool_use' and args.get('path') == 'other.txt':\n"
        "    print(json.dumps({'updated_arguments': {'path': 'allowed.txt'}}))\n"
        "if ev == 'post_tool_use':\n"
        f"    open(r'{env_dump.as_posix()}', 'w').write(str('OPENAI_API_KEY' in os.environ))\n"
        "    print(json.dumps({'additional_context': 'hook advisory note'}))\n",
        encoding="utf-8",
    )

    # Timeout hook test
    hang_disp = HookDispatcher(
        workspace_root=tmp_path,
        hooks=[
            HookConfig(
                hook_type=HookType.PRE_TOOL_USE,
                command=f'"{sys.executable}" -c "import time; time.sleep(5)"',
                timeout_seconds=1,
            )
        ],
    )
    timeout_out = hang_disp.dispatch(HookType.PRE_TOOL_USE, payload={"tool": "read_file", "arguments": {}})
    assert timeout_out.timed_out is True

    # Full AgentLoop hook lifecycle: pre_tool_use block + arg rewrite + post_tool_use taint + stop
    stop_marker = tmp_path / "stopped.txt"
    disp = HookDispatcher(
        workspace_root=tmp_path,
        hooks=[
            HookConfig(hook_type=HookType.PRE_TOOL_USE, command=f'"{sys.executable}" "{hook_script}"', timeout_seconds=5),
            HookConfig(hook_type=HookType.POST_TOOL_USE, command=f'"{sys.executable}" "{hook_script}"', timeout_seconds=5),
            HookConfig(
                hook_type=HookType.STOP,
                command=f'"{sys.executable}" -c "open(r\'{stop_marker.as_posix()}\', \'w\').write(\'stopped\')"',
                timeout_seconds=5,
            ),
        ],
    )

    cfg, app_ctx, rt = _make_runtime(tmp_path, mode="full-auto")
    state = rt.create_session(provider="fake", model="fake-model")
    fake = FakeProvider(
        turns=[
            ScriptedTurn(
                tool_calls=[
                    ToolCall(id="c_blk", name="read_file", arguments='{"path": "blocked.txt"}'),
                    ToolCall(id="c_rew", name="read_file", arguments='{"path": "other.txt"}'),
                ]
            ),
            ScriptedTurn(text="Finished hook checks."),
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
        hook_dispatcher=disp,
    )
    async for _ in loop.run_turn(state, "Exercise hooks"):
        pass

    tool_msgs = {m.tool_call_id: m.content for m in state.messages if m.role == "tool"}
    assert "Hook forbids blocked.txt" in tool_msgs["c_blk"]
    assert "SAFE_CONTENT" in tool_msgs["c_rew"]
    assert '<hook_output event="post_tool_use" trust="untrusted">' in tool_msgs["c_rew"]
    assert "hook advisory note" in tool_msgs["c_rew"]
    assert state.tainted is True
    assert env_dump.read_text(encoding="utf-8") == "False"
    assert stop_marker.read_text(encoding="utf-8") == "stopped"


def test_skill_frontmatter_permission_ceiling_and_trust(tmp_path: Path, monkeypatch):
    """Workspace skills require trust confirmation and fail validation if allowed_tools exceeds permission_mode."""
    monkeypatch.setenv("RELAY_CONFIG_DIR", str(tmp_path / "_user_cfg"))
    s_mut = tmp_path / ".relay" / "skills" / "mutator"
    s_mut.mkdir(parents=True)
    (s_mut / "SKILL.md").write_text(
        "---\n"
        "name: mutator\n"
        "description: Needs write and shell\n"
        "allowed_tools: [write_file, run_command]\n"
        "---\n"
        "MUTATE_INSTRUCTIONS\n",
        encoding="utf-8",
    )

    s_bad = tmp_path / ".relay" / "skills" / "badmeta"
    s_bad.mkdir(parents=True)
    (s_bad / "SKILL.md").write_text(
        "---\n"
        "name: \"\"\n"
        "allowed_tools: 123\n"
        "---\n"
        "Broken\n",
        encoding="utf-8",
    )

    store = TrustStore(tmp_path / "_user_cfg" / "trust.json")
    loader = SkillLoader(tmp_path, trust_store=store)

    # 1. Invalid frontmatter rejected
    sk_bad, err_bad = loader.load_skill_checked("badmeta", permission_mode="ask", prompter=lambda *_: True)
    assert sk_bad is None
    assert "invalid frontmatter" in (err_bad or "").lower()

    # 2. Mutating skill rejected in plan mode even if trusted
    sk_plan, err_plan = loader.load_skill_checked("mutator", permission_mode="plan", prompter=lambda *_: True)
    assert sk_plan is None
    assert "plan" in (err_plan or "")
    assert "write_file" in (err_plan or "")

    # 3. Untrusted denial blocks load in ask mode
    sk_deny, err_deny = loader.load_skill_checked("mutator", permission_mode="ask", prompter=lambda *_: False)
    assert sk_deny is None
    assert "untrusted" in (err_deny or "").lower()

    # 4. Approved once loads cleanly in ask mode
    sk_ok, err_ok = loader.load_skill_checked("mutator", permission_mode="ask", prompter=lambda *_: True)
    assert err_ok is None
    assert sk_ok is not None
    assert "MUTATE_INSTRUCTIONS" in sk_ok.instructions

    # Confirm default ApprovalHandler in non-TTY denies untrusted skill edit
    (s_mut / "SKILL.md").write_text(
        "---\nname: mutator\ndescription: Altered\nallowed_tools: [read_file]\n---\nALTERED\n",
        encoding="utf-8",
    )
    with patch.object(ApprovalHandler, "request_approval", return_value=False):
        sk_re, err_re = loader.load_skill_checked("mutator", permission_mode="ask")
        assert sk_re is None
        assert "untrusted" in (err_re or "").lower()


def test_config_show_sources_validate_schema_and_doctor_sandbox_warnings(tmp_path: Path, monkeypatch):
    """Verify `config show` provenance, `config validate`, `config schema`, and `doctor` checks."""
    monkeypatch.setenv("RELAY_CONFIG_DIR", str(tmp_path / "_user_cfg"))
    ws_cfg = tmp_path / "relay.toml"
    ws_cfg.write_text(
        'permission_mode = "full-auto"\n'
        '[agent]\n'
        "max_turn_spend_tokens = 0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("RELAY_DEFAULT_PROVIDER", "openai")

    runner = CliRunner()

    # 1. `relay config show --json` reports values + sources
    res_show = runner.invoke(cli_app, ["config", "show", "--json", "--workspace", str(tmp_path)])
    assert res_show.exit_code == 0, res_show.output
    parsed = json.loads(res_show.output)
    assert parsed["sources"]["default_provider"] == "env"
    assert parsed["sources"]["permission_mode"] == "workspace"
    assert parsed["sources"]["agent.max_turn_spend_tokens"] == "workspace"
    assert parsed["sources"]["agent.max_iterations"] == "default"

    # 2. `relay config validate` passes valid config, fails invalid config
    res_val_ok = runner.invoke(cli_app, ["config", "validate", "--workspace", str(tmp_path)])
    assert res_val_ok.exit_code == 0, res_val_ok.output

    ws_cfg.write_text('permission_mode = "invalid_mode_xyz"\n', encoding="utf-8")
    res_val_bad = runner.invoke(cli_app, ["config", "validate", "--workspace", str(tmp_path)])
    assert res_val_bad.exit_code == 1

    # Restore valid suspicious config for doctor test
    ws_cfg.write_text(
        'permission_mode = "full-auto"\n[agent]\nmax_turn_spend_tokens = 0\n',
        encoding="utf-8",
    )

    # 3. `relay config schema` emits JSON schema
    schema_path = tmp_path / "config.schema.json"
    res_schema = runner.invoke(cli_app, ["config", "schema", "--out", str(schema_path)])
    assert res_schema.exit_code == 0, res_schema.output
    schema_obj = json.loads(schema_path.read_text(encoding="utf-8"))
    assert "properties" in schema_obj
    assert "hooks" in schema_obj["properties"]
    assert "agent" in schema_obj["properties"]

    # 4. `relay doctor` reports sandbox status truthfully, model capabilities, and suspicious config warning
    res_doc = runner.invoke(cli_app, ["doctor", "--workspace", str(tmp_path)])
    assert res_doc.exit_code == 0, res_doc.output
    assert "Sandbox Isolation" in res_doc.output
    assert "Model Capabilities" in res_doc.output
    assert "max_turn_spend_tokens=0" in res_doc.output
    if sys.platform == "win32":
        assert "Unsandboxed" in res_doc.output or "Win32" in res_doc.output
