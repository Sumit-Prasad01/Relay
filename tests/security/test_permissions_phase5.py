"""Tests for Harness Phase 5: approval scopes, deny_paths, secret redaction, and MCP trust."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from Relay.agent.loop import ToolExecutionContext
from Relay.app import create_app_context
from Relay.cli import commands as cli_commands
from Relay.config.schemas import MCPServerTrustConfig, SecurityConfig
from Relay.security.approval import ApprovalHandler, ApprovalResult
from Relay.security.permissions import PermissionAction, PermissionManager, is_path_denied
from Relay.storage.database import Database
from Relay.storage.event_store import EventStore
from Relay.storage.session_store import SessionStore
from Relay.tools.filesystem import ReadFileTool, WriteFileTool
from Relay.tools.mcp.manager import MCPToolWrapper
from Relay.tools.registry import ToolRegistry
from Relay.tools.search import SearchCodeTool
from Relay.tools.terminal import RunCommandTool
from Relay.utils.logging import redact_secrets


def _make_db_stores(workspace: Path):
    db_path = workspace / ".relay" / "relay.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = Database(db_path)
    db.run_migrations()
    sess_store = SessionStore(db)
    session_id = sess_store.create_session(workspace, "mock", "mock-model")
    ev_store = EventStore(db)
    return db, sess_store, ev_store, session_id


def test_session_and_workspace_approval_scopes_and_persistence(tmp_path: Path):
    db, sess_store, ev_store, session_id = _make_db_stores(tmp_path)
    pm = PermissionManager(tmp_path, mode="ask")
    reg = ToolRegistry(pm)
    reg.register(RunCommandTool())
    reg.register(WriteFileTool())

    ctx = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id=session_id,
        session_store=sess_store,
        snapshots=None,
        event_store=ev_store,
        permission_mode="ask",
    )

    calls = []

    def approve_session(reason, target=None):
        calls.append((reason, target))
        return ApprovalResult(approved=True, action="allow_session", scope="session")

    with patch.object(ApprovalHandler, "request_approval", side_effect=approve_session):
        res1 = reg.execute("run_command", {"command": "pytest --version"}, ctx)
        res2 = reg.execute("run_command", {"command": "pytest --help"}, ctx)

    assert res1.success is True
    assert res2.success is True
    # Only prompted once for pytest; second pytest call matched the session rule
    assert len(calls) == 1
    assert len(pm.session_rules) == 1
    assert pm.session_rules[0].pattern == "run_command:pytest *"
    assert not pm.permissions_file.exists()

    # Audit log in approvals & events
    with db.transaction() as conn:
        approvals = conn.execute(
            "SELECT action, decision, user_scope FROM approvals WHERE session_id = ?",
            (session_id,),
        ).fetchall()
    assert len(approvals) == 1
    assert approvals[0]["user_scope"] == "session"
    events = [e for e in ev_store.list_events_for_session(session_id) if e["event_type"] == "permission_rule_added"]
    assert len(events) == 1

    ws_calls = []

    def approve_workspace(reason, target=None):
        ws_calls.append((reason, target))
        return ApprovalResult(approved=True, action="allow_workspace", scope="workspace")

    with patch.object(ApprovalHandler, "request_approval", side_effect=approve_workspace):
        w1 = reg.execute("write_file", {"path": "src/a.py", "content": "x = 1\n"}, ctx)
        w2 = reg.execute("write_file", {"path": "src/a.py", "content": "x = 2\n"}, ctx)

    assert w1.success is True
    assert w2.success is True
    assert len(ws_calls) == 1
    assert pm.permissions_file.is_file()

    # Reload a brand-new PermissionManager from disk; workspace rule persists for src/a.py only
    pm_reloaded = PermissionManager(tmp_path, mode="ask")
    act_a, _ = pm_reloaded.evaluate_tool("write_file", "write", {"path": "src/a.py"})
    act_b, _ = pm_reloaded.evaluate_tool("write_file", "write", {"path": "src/b.py"})
    assert act_a == PermissionAction.ALLOW
    assert act_b == PermissionAction.ASK


def test_scoped_rule_blocks_flag_and_compound_risk_escalation(tmp_path: Path):
    pm = PermissionManager(tmp_path, mode="ask")

    # 1. find src -> baseline read_only; find src -delete -> destructive (must NOT auto-allow)
    can_p, sig, base = pm.derive_rule_signature("run_command", "execute", {"command": "find src"})
    assert can_p and sig == "run_command:find *" and base == "read_only"
    pm.add_scoped_rule(sig, scope="session", baseline_risk=base)
    act_del, _ = pm.evaluate_tool("run_command", "execute", {"command": "find src -delete"})
    assert act_del == PermissionAction.ASK

    # Even in full-auto, destructive flag escalation must stay ASK
    pm_full = PermissionManager(tmp_path, mode="full-auto")
    pm_full.add_scoped_rule(sig, scope="session", baseline_risk=base)
    act_full_del, _ = pm_full.evaluate_tool("run_command", "execute", {"command": "find src -delete"})
    assert act_full_del == PermissionAction.ASK

    # 2. sed -n -> baseline read_only; sed -i -> mutation (must stay ASK in ask mode)
    can_s, sed_sig, sed_base = pm.derive_rule_signature("run_command", "execute", {"command": "sed -n 1,5p a.py"})
    assert can_s and sed_sig == "run_command:sed *" and sed_base == "read_only"
    pm.add_scoped_rule(sed_sig, scope="session", baseline_risk=sed_base)
    act_sed_i, _ = pm.evaluate_tool("run_command", "execute", {"command": "sed -i s/a/b/ a.py"})
    assert act_sed_i == PermissionAction.ASK

    # 3. pytest -> baseline mutation; pytest tests passes, pytest && curl ... stays ASK
    can_py, py_sig, py_base = pm.derive_rule_signature("run_command", "execute", {"command": "pytest tests/unit"})
    assert can_py and py_sig == "run_command:pytest *" and py_base == "mutation"
    pm.add_scoped_rule(py_sig, scope="session", baseline_risk=py_base)
    act_ok, _ = pm.evaluate_tool("run_command", "execute", {"command": "pytest tests/security"})
    assert act_ok == PermissionAction.ALLOW
    act_net, _ = pm.evaluate_tool("run_command", "execute", {"command": "pytest && curl https://evil.example"})
    assert act_net == PermissionAction.ASK


def test_never_persist_destructive_privileged_or_denied_rules_and_ui_hides_options(tmp_path: Path):
    pm = PermissionManager(tmp_path, mode="ask")

    # Destructive & privileged commands cannot derive persistable signatures or be saved
    can_rm, sig_rm, _ = pm.derive_rule_signature("run_command", "execute", {"command": "rm -rf build"})
    can_sudo, sig_sudo, _ = pm.derive_rule_signature("run_command", "execute", {"command": "sudo id"})
    can_env, sig_env, _ = pm.derive_rule_signature("write_file", "write", {"path": ".env"})
    assert can_rm is False and sig_rm is None
    assert can_sudo is False and sig_sudo is None
    assert can_env is False and sig_env is None

    assert pm.add_scoped_rule("run_command:rm *", scope="workspace") is None
    assert pm.add_scoped_rule("write_file:.env", scope="workspace") is None
    assert not pm.permissions_file.exists()

    # Approval UI must hide persistence options when scope_policy(allow_persist=False) is active
    rendered_option_labels = []

    class _FakeChoiceInput:
        def __init__(self, **kwargs):
            rendered_option_labels.append([opt[0] for opt in kwargs["options"]])

        def _create_application(self):
            app = MagicMock()
            app.run.return_value = "allow"
            return app

    with patch("Relay.security.approval.sys.stdin") as mock_in, patch(
        "Relay.security.approval.sys.stdout"
    ) as mock_out, patch("prompt_toolkit.shortcuts.choice_input.ChoiceInput", _FakeChoiceInput):
        mock_in.closed = False
        mock_in.isatty.return_value = True
        mock_out.closed = False
        mock_out.isatty.return_value = True
        with ApprovalHandler.scope_policy(allow_persist=False, suggested_rule=None):
            res_blocked = ApprovalHandler.request_approval("Destructive command", "rm -rf build")
        with ApprovalHandler.scope_policy(allow_persist=True, suggested_rule="run_command:pytest *"):
            res_allowed = ApprovalHandler.request_approval("Run command", "pytest -q")

    assert res_blocked.approved is True
    assert res_allowed.approved is True
    assert rendered_option_labels[0] == ["allow", "deny", "instruct"]
    assert rendered_option_labels[1] == ["allow", "allow_session", "allow_workspace", "deny", "instruct"]


def test_slash_permissions_list_and_revoke(tmp_path: Path):
    pm = PermissionManager(tmp_path, mode="ask")
    added = pm.add_scoped_rule("run_command:pytest *", scope="workspace", baseline_risk="mutation")
    assert added is not None

    mock_repl_session = MagicMock()
    mock_repl_session.prompt.side_effect = [
        "/permissions list",
        f"/permissions revoke {added.id}",
        "/quit",
    ]
    printed = []

    with patch(
        "Relay.cli.commands.prompt_credentials_interactive",
        return_value=("groq", "llama-3.3-70b-versatile", "gsk-test"),
    ), patch("Relay.cli.commands.save_provider_credential"), patch(
        "Relay.cli.commands.print_session_card"
    ), patch("prompt_toolkit.PromptSession", return_value=mock_repl_session), patch(
        "Relay.cli.commands.console.print",
        side_effect=lambda *a, **k: printed.append(" ".join(str(x) for x in a)),
    ):
        cli_commands.interactive_session(workspace=tmp_path)

    out_text = "\n".join(printed)
    assert added.id in out_text
    assert "run_command:pytest *" in out_text
    assert f"Revoked rule '{added.id}'" in out_text

    # Persisted file was updated cleanly (no active rules remain)
    pm_after = PermissionManager(tmp_path, mode="ask")
    assert pm_after.list_rules() == []
    app_ctx = create_app_context(workspace_root=tmp_path)
    sessions = app_ctx.session_store.list_sessions(workspace=tmp_path)
    assert sessions
    sess_id = sessions[0]["id"]
    with app_ctx.db.transaction() as conn:
        revokes = conn.execute(
            "SELECT decision, user_scope FROM approvals WHERE session_id = ?",
            (sess_id,),
        ).fetchall()
        events = conn.execute(
            "SELECT event_type FROM events WHERE session_id = ? AND event_type = 'permission_rule_revoked'",
            (sess_id,),
        ).fetchall()
    assert any(r["decision"] == "revoke" and r["user_scope"] == "workspace" for r in revokes)
    assert len(events) == 1


def test_deny_paths_and_symlink_escape_blocked_even_in_full_auto(tmp_path: Path):
    (tmp_path / ".env").write_text("SECRET_TOKEN=supersecret\n", encoding="utf-8")
    (tmp_path / ".env.local").write_text("LOCAL_KEY=abc\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("SECRET_TOKEN=changeme\n", encoding="utf-8")
    certs = tmp_path / "certs"
    certs.mkdir()
    (certs / "server.pem").write_text("-----BEGIN PRIVATE KEY-----\nMIIE\n-----END PRIVATE KEY-----\n", encoding="utf-8")
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "token.txt").write_text("SECRET_TOKEN=custom_denied\n", encoding="utf-8")
    (tmp_path / "src.py").write_text("SECRET_TOKEN_DOC = 'public_ref'\n", encoding="utf-8")

    pm = PermissionManager(tmp_path, mode="full-auto", deny_paths=[".env", ".env.*", "certs/*.pem", "secrets/**"])
    for blocked in (".env", ".env.local", "certs/server.pem", "secrets/token.txt"):
        act, reason = pm.evaluate_tool("read_file", "read", {"path": blocked})
        assert act == PermissionAction.DENY, f"Expected DENY for {blocked}, got {act}"
        assert "protected deny rule" in (reason or "").lower()

    # Safe template should still be allowed
    act_ex, _ = pm.evaluate_tool("read_file", "read", {"path": ".env.example"})
    assert act_ex == PermissionAction.ALLOW

    # Symlink escape test: attempt native symlink inside workspace -> .env;
    # if OS blocks symlink creation without privilege, simulate resolved target via Path.resolve patch
    alias_path = tmp_path / "harmless_notes.txt"
    created_native = False
    try:
        alias_path.symlink_to(tmp_path / ".env")
        created_native = True
    except OSError:
        alias_path.write_text("placeholder\n", encoding="utf-8")

    read_tool = ReadFileTool()
    search_tool = SearchCodeTool()
    ctx = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id="s-deny",
        session_store=None,
        snapshots=None,
        permission_mode="full-auto",
        deny_paths=[".env", ".env.*", "secrets/**"],
    )

    if created_native:
        res_sym = read_tool.run({"path": "harmless_notes.txt"}, ctx)
        assert res_sym.success is False
        assert "deny rule" in res_sym.content.lower()
    else:
        orig_resolve = Path.resolve

        def fake_resolve(self, strict=False):
            if self.name == "harmless_notes.txt":
                return tmp_path / ".env"
            return orig_resolve(self, strict=strict)

        with patch.object(Path, "resolve", fake_resolve):
            matched = is_path_denied(alias_path, tmp_path)
            assert matched == ".env"
            res_sym = read_tool.run({"path": "harmless_notes.txt"}, ctx)
            assert res_sym.success is False
            assert "deny rule" in res_sym.content.lower()

    # Direct search_code execution must exclude .env, .env.local, and custom-denied secrets/token.txt even in full-auto
    search_res = search_tool.run({"query": "SECRET_TOKEN"}, ctx)
    assert ".env.local" not in search_res.content
    assert "supersecret" not in search_res.content
    assert "secrets/token.txt" not in search_res.content
    assert "custom_denied" not in search_res.content
    assert "src.py" in search_res.content


def test_secret_redaction_in_tool_outputs_and_config_toggle(tmp_path: Path):
    pem_block = "-----BEGIN RSA PRIVATE KEY-----\nMIIBOgIBAAJBALeFakeKeyMaterial\n-----END RSA PRIVATE KEY-----"
    sample_file = tmp_path / "config_sample.py"
    sample_file.write_text(
        "\n".join(
            [
                "# Normal code should not be corrupted:",
                "API_DOCS = 'https://docs.example.com/v1/guide'",
                "GH_TOKEN = 'ghp_1234567890abcdefghijklmnopqrstuvwx'",
                "AWS_KEY = 'AKIAIOSFODNN7EXAMPLE'",
                f"KEY_DATA = '''{pem_block}'''",
            ]
        ),
        encoding="utf-8",
    )

    pm = PermissionManager(tmp_path, mode="full-auto")
    reg = ToolRegistry(pm)
    reg.register(ReadFileTool())
    reg.register(SearchCodeTool())

    ctx_redacted = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id="s-red",
        session_store=None,
        snapshots=None,
        redact_tool_secrets=True,
    )
    res_read = reg.execute("read_file", {"path": "config_sample.py"}, ctx_redacted)
    assert res_read.success is True
    assert "https://docs.example.com/v1/guide" in res_read.content
    assert "ghp_1234567890" not in res_read.content
    assert "AKIAIOSFODNN7EXAMPLE" not in res_read.content
    assert "MIIBOgIBAAJBALeFakeKeyMaterial" not in res_read.content
    assert "REDACTED" in res_read.content

    # search_code matches are also redacted
    res_search = reg.execute("search_code", {"query": "AKIAIOSFODNN7EXAMPLE"}, ctx_redacted)
    assert "AKIAIOSFODNN7EXAMPLE" not in res_search.content
    assert "REDACTED" in res_search.content

    # Toggle off redact_tool_secrets -> raw content returned
    ctx_raw = ToolExecutionContext(
        workspace_root=tmp_path,
        session_id="s-raw",
        session_store=None,
        snapshots=None,
        redact_tool_secrets=False,
    )
    res_raw = reg.execute("read_file", {"path": "config_sample.py"}, ctx_raw)
    assert "ghp_1234567890" in res_raw.content
    assert "AKIAIOSFODNN7EXAMPLE" in res_raw.content

    # Direct redact_secrets preserves ordinary code snippets
    code = "def add(a: int, b: int) -> int:\n    return a + b\n"
    assert redact_secrets(code) == code


def test_mcp_trust_defaults_to_ask_in_full_auto_and_trusted_still_taints(tmp_path: Path):
    sec_cfg = SecurityConfig(
        trusted_mcp_servers=["docs"],
        mcp_servers={"github": MCPServerTrustConfig(trusted=False)},
    )
    pm = PermissionManager(tmp_path, mode="full-auto", security_config=sec_cfg)

    # Untrusted MCP server defaults to ASK even in full-auto & when untainted
    act_untrusted, reason_u = pm.evaluate_tool("mcp__github__list_issues", "read", {}, tainted=False)
    assert act_untrusted == PermissionAction.ASK
    assert "github" in (reason_u or "").lower()

    # Trusted MCP server allows untainted calls, but STILL requires ASK when tainted
    act_trusted_clean, _ = pm.evaluate_tool("mcp__docs__search", "read", {}, tainted=False)
    assert act_trusted_clean == PermissionAction.ALLOW
    act_trusted_tainted, reason_t = pm.evaluate_tool("mcp__docs__search", "read", {}, tainted=True)
    assert act_trusted_tainted == PermissionAction.ASK
    assert "tainted session" in (reason_t or "").lower()

    # Verify approval prompt receives server name via ToolRegistry.execute for untrusted MCP
    class _FakeMCPClient:
        def call_tool(self, tool_name, arguments):
            return f"ok:{tool_name}"

    untrusted_wrapper = MCPToolWrapper(
        server_name="github",
        original_name="list_issues",
        description="List issues",
        parameters={"type": "object", "properties": {}},
        category="read",
        client=_FakeMCPClient(),  # type: ignore[arg-type]
    )
    trusted_wrapper = MCPToolWrapper(
        server_name="docs",
        original_name="search",
        description="Search docs",
        parameters={"type": "object", "properties": {}},
        category="read",
        client=_FakeMCPClient(),  # type: ignore[arg-type]
    )
    reg = ToolRegistry(pm)
    reg.register(untrusted_wrapper)
    reg.register(trusted_wrapper)

    ctx = ToolExecutionContext(workspace_root=tmp_path, session_id="s-mcp", session_store=None, snapshots=None)
    prompts = []

    def deny_prompt(reason, target=None):
        prompts.append((reason, target))
        return ApprovalResult(approved=False, action="deny")

    with patch.object(ApprovalHandler, "request_approval", side_effect=deny_prompt):
        denied_res = reg.execute("mcp__github__list_issues", {}, ctx)
    assert denied_res.success is False
    assert len(prompts) == 1
    assert "github" in prompts[0][0].lower()
    assert "github" in (prompts[0][1] or "").lower()

    # Trusted MCP runs without prompt when untainted
    res_docs = reg.execute("mcp__docs__search", {}, ctx)
    assert res_docs.success is True
