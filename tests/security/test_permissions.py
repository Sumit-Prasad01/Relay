import pytest
from Relay.security.permissions import PermissionAction, PermissionManager


def test_plan_mode_blocks_mutations(tmp_path):
    mgr = PermissionManager(tmp_path, mode="plan")

    # Read allowed
    act, _ = mgr.evaluate_tool("read_file", "read", {"path": "main.py"})
    assert act == PermissionAction.ALLOW

    # Write denied
    act, reason = mgr.evaluate_tool("write_file", "write", {"path": "main.py", "content": "..."})
    assert act == PermissionAction.DENY
    assert "plan" in reason

    # Execution denied
    act, reason = mgr.evaluate_tool("run_command", "execute", {"command": "ls"})
    assert act == PermissionAction.DENY


def test_path_traversal_blocked(tmp_path):
    mgr = PermissionManager(tmp_path, mode="auto-edit")

    # Path escaping workspace root
    escaped_path = "../../etc/passwd"
    act, reason = mgr.evaluate_tool("read_file", "read", {"path": escaped_path})
    assert act == PermissionAction.DENY
    assert "traversal blocked" in reason.lower()


def test_modes_evaluation(tmp_path):
    # Ask mode: prompts for writes and commands
    ask_mgr = PermissionManager(tmp_path, mode="ask")
    act, _ = ask_mgr.evaluate_tool("write_file", "write", {"path": "test.txt"})
    assert act == PermissionAction.ASK

    # Auto-edit mode: allows writes inside workspace
    edit_mgr = PermissionManager(tmp_path, mode="auto-edit")
    act, _ = edit_mgr.evaluate_tool("write_file", "write", {"path": "test.txt"})
    assert act == PermissionAction.ALLOW

    # Full-auto mode: still blocks privileged sudo
    full_mgr = PermissionManager(tmp_path, mode="full-auto")
    act, reason = full_mgr.evaluate_tool("run_command", "execute", {"command": "sudo rm -rf /"})
    assert act == PermissionAction.DENY


def test_approval_handler_dropdown_decisions(tmp_path):
    from unittest.mock import patch
    from Relay.security.approval import ApprovalHandler, ApprovalResult
    from Relay.tools.registry import create_default_registry

    class Ctx:
        def __init__(self, ws):
            self.workspace_root = ws

    perm_mgr = PermissionManager(tmp_path, mode="ask")
    registry = create_default_registry(permission_manager=perm_mgr)
    ctx = Ctx(tmp_path)

    # 1. User selects Don't Allow -> blocks execution
    with patch.object(ApprovalHandler, "request_approval", return_value=ApprovalResult(approved=False, action="deny")):
        res = registry.execute("write_file", {"path": "blocked.py", "content": "x = 1"}, ctx)
        assert res.success is False
        assert res.error == "user_denied"
        assert not (tmp_path / "blocked.py").exists()

    # 2. User selects "Tell agent explicitly" -> rejects current tool call and attaches instruction
    with patch.object(
        ApprovalHandler,
        "request_approval",
        return_value=ApprovalResult(approved=False, action="instruct", instruction="Use async def instead"),
    ):
        res_inst = registry.execute("write_file", {"path": "guided.py", "content": "def f(): pass"}, ctx)
        assert res_inst.success is False
        assert res_inst.error == "user_instructed"
        assert "Use async def instead" in res_inst.content
        assert not (tmp_path / "guided.py").exists()

    # 3. User selects Allow -> executes normally with exact original payload
    with patch.object(ApprovalHandler, "request_approval", return_value=ApprovalResult(approved=True, action="allow")):
        res_ok = registry.execute("write_file", {"path": "allowed.py", "content": "x = 42"}, ctx)
        assert res_ok.success is True
        assert (tmp_path / "allowed.py").read_text(encoding="utf-8") == "x = 42"


@pytest.mark.asyncio
async def test_tell_agent_explicitly_continues_chat_with_instruction(tmp_path):
    import json
    from unittest.mock import MagicMock, patch
    from Relay.agent.loop import AgentLoop
    from Relay.app import create_app_context
    from Relay.providers.base import ModelEvent, ToolCall
    from Relay.security.approval import ApprovalHandler, ApprovalResult

    app_ctx = create_app_context(workspace_root=tmp_path)
    perm_mgr = PermissionManager(mode="ask", workspace_root=tmp_path)
    from Relay.agent.runtime import AgentRuntime

    runtime = AgentRuntime(app_context=app_ctx, permission_manager=perm_mgr)
    state = runtime.create_session(provider="groq", model="test-model")

    seen_messages = []
    call_idx = 0

    async def fake_stream(request):
        nonlocal call_idx
        call_idx += 1
        seen_messages.append(list(request.messages))
        if call_idx == 1:
            yield ModelEvent(
                event_type="tool_call_delta",
                tool_call=ToolCall(
                    id="c1",
                    name="write_file",
                    arguments=json.dumps({"path": "calc.py", "content": "def add(a, b): return a + b"}),
                ),
            )
        else:
            yield ModelEvent(event_type="text_delta", text_delta="Understood, updating approach as instructed.")

    mock_provider = MagicMock()
    mock_provider.stream = fake_stream

    loop = AgentLoop(
        provider=mock_provider,
        tool_registry=runtime.tool_registry,
        context_builder=runtime.context_builder,
        session_store=app_ctx.session_store,
        event_store=app_ctx.event_store,
        config=app_ctx.config,
        base_system_prompt=runtime.base_system_prompt,
    )

    with patch.object(
        ApprovalHandler,
        "request_approval",
        return_value=ApprovalResult(approved=False, action="instruct", instruction="Put it in math_utils.py instead"),
    ):
        events = [ev async for ev in loop.run_turn(state, "Create add function")]

    assert any(e.event_type == "tool_call_failed" and e.tool_result.error == "user_instructed" for e in events)
    assert any(e.event_type == "turn_completed" for e in events)
    # Second LLM call receives the user's explicit guidance in tool output
    assert len(seen_messages) == 2
    assert any("Put it in math_utils.py instead" in m.content for m in seen_messages[1] if m.role == "tool")


@pytest.mark.parametrize(
    "bad_path",
    [
        "../../etc/passwd",
        "subdir/../../../secret.txt",
        r"..\..\Windows\System32\drivers\etc\hosts",
        "/etc/passwd",
        r"\\server\share\secret.txt",
        "//server/share/secret.txt",
        r"\\?\UNC\server\share\secret.txt",
        r"\\.\C:\Windows\System32\cmd.exe",
        r"\\?\Volume{00000000-0000-0000-0000-000000000000}\secret.txt",
        r"\\?\C:\Windows\System32\drivers\etc\hosts",
        "C:relative.txt",
        "notes.txt\x00.py",
    ],
)
def test_path_hardening_blocks_escapes_and_special_paths(tmp_path, bad_path):
    from Relay.security.permissions import resolve_workspace_path

    ws = tmp_path / "workspace"
    ws.mkdir()
    mgr = PermissionManager(ws, mode="full-auto")

    ok, _, reason = resolve_workspace_path(ws, bad_path)
    assert ok is False, f"Expected path {bad_path!r} to be blocked"
    assert reason

    for tool_name, category, extra in [
        ("read_file", "read", {}),
        ("write_file", "write", {"content": "x"}),
        ("edit_file", "write", {"old_str": "a", "new_str": "b"}),
        ("apply_patch", "write", {"patch": "@@\n-a\n+b\n"}),
        ("list_files", "read", {}),
    ]:
        act, _ = mgr.evaluate_tool(tool_name, category, {"path": bad_path, **extra})
        assert act == PermissionAction.DENY


def test_path_hardening_prefix_collision_and_case_tricks(tmp_path):
    from Relay.security.permissions import resolve_workspace_path

    ws = tmp_path / "Repo"
    sibling = tmp_path / "Repo_Other"
    ws.mkdir()
    sibling.mkdir()
    (sibling / "secret.txt").write_text("secret", encoding="utf-8")

    # Sibling directory with matching string prefix must be rejected
    ok, _, _ = resolve_workspace_path(ws, str(sibling / "secret.txt"))
    assert ok is False

    ok_rel, _, _ = resolve_workspace_path(ws, "../Repo_Other/secret.txt")
    assert ok_rel is False

    # Extended-length \\?\ path inside workspace is allowed on Windows, blocked outside
    inside = ws / "inside.txt"
    inside.write_text("ok", encoding="utf-8")
    import os
    if os.name == "nt":
        ok_long_in, _, _ = resolve_workspace_path(ws, f"\\\\?\\{inside.resolve()}")
        assert ok_long_in is True
        ok_ads, _, _ = resolve_workspace_path(ws, "inside.txt:hidden_stream")
        assert ok_ads is False
        # Mixed-case drive/folder on Windows inside workspace stays allowed, escape blocked
        swapped = str(ws).upper()
        ok_case_in, _, _ = resolve_workspace_path(ws, f"{swapped}\\inside.txt")
        assert ok_case_in is True
        ok_case_out, _, _ = resolve_workspace_path(ws, f"{swapped}\\..\\Repo_Other\\secret.txt")
        assert ok_case_out is False


def test_symlink_escape_blocked_across_tools(tmp_path):
    from Relay.tools.filesystem import ListFilesTool, ReadFileTool, WriteFileTool
    from Relay.tools.git import GitDiffTool
    from Relay.tools.patch import ApplyPatchTool, EditFileTool
    from Relay.tools.search import SearchCodeTool

    ws = tmp_path / "workspace"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("TOP_SECRET_TOKEN=12345\n", encoding="utf-8")

    link_file = ws / "leak.txt"
    link_dir = ws / "ext_dir"
    try:
        link_file.symlink_to(secret)
        link_dir.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host")

    class Ctx:
        def __init__(self, root):
            self.workspace_root = root

    ctx = Ctx(ws)
    mgr = PermissionManager(ws, mode="full-auto")

    # PermissionManager & file tools block symlink file and symlink dir
    for target in ("leak.txt", "ext_dir/secret.txt"):
        assert mgr.evaluate_tool("read_file", "read", {"path": target})[0] == PermissionAction.DENY
        assert ReadFileTool().run({"path": target}, ctx).success is False
        assert WriteFileTool().run({"path": target, "content": "x"}, ctx).success is False
        assert EditFileTool().run({"path": target, "old_str": "TOP", "new_str": "NO"}, ctx).success is False
        assert ApplyPatchTool().run({"path": target, "patch": "@@\n-TOP\n+NO\n"}, ctx).success is False

    # list_files omits external symlinks
    listed = ListFilesTool().run({"path": "."}, ctx)
    assert "leak.txt" not in listed.content
    assert "ext_dir" not in listed.content

    # search_code does not leak content from symlinked external files
    search_res = SearchCodeTool().run({"query": "TOP_SECRET_TOKEN"}, ctx)
    assert "TOP_SECRET_TOKEN" not in search_res.content

    # search_code unsafe file_glob blocked
    assert mgr.evaluate_tool("search_code", "read", {"query": "x", "file_glob": "../*.py"})[0] == PermissionAction.DENY
    assert SearchCodeTool().run({"query": "x", "file_glob": "/etc/*"}, ctx).success is False

    # git_diff blocks traversal and option injection
    assert GitDiffTool().run({"path": "../outside/secret.txt"}, ctx).success is False
    GitDiffTool().run({"path": "--output=evil.txt"}, ctx)
    assert not (ws / "evil.txt").exists()


def test_simulated_symlink_escape_and_unsafe_globs_cross_platform(tmp_path, monkeypatch):
    from pathlib import Path

    from Relay.security.permissions import resolve_workspace_path
    from Relay.tools.git import GitDiffTool
    from Relay.tools.search import SearchCodeTool

    ws = tmp_path / "workspace"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("TOP_SECRET", encoding="utf-8")
    trap_link = ws / "trap_link.txt"
    trap_link.write_text("placeholder", encoding="utf-8")

    orig_resolve = Path.resolve

    def fake_resolve(self, *args, **kwargs):
        if self.name == "trap_link.txt":
            return orig_resolve(secret)
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    ok, _, reason = resolve_workspace_path(ws, "trap_link.txt")
    assert ok is False
    assert "escapes workspace root" in (reason or "").lower()

    mgr = PermissionManager(ws, mode="full-auto")
    assert mgr.evaluate_tool("read_file", "read", {"path": "trap_link.txt"})[0] == PermissionAction.DENY
    assert mgr.evaluate_tool("search_code", "read", {"query": "x", "file_glob": "../*.py"})[0] == PermissionAction.DENY

    class Ctx:
        def __init__(self, root):
            self.workspace_root = root

    ctx = Ctx(ws)
    assert SearchCodeTool().run({"query": "x", "file_glob": "/etc/*"}, ctx).success is False
    assert GitDiffTool().run({"path": "../outside/secret.txt"}, ctx).success is False
    GitDiffTool().run({"path": "--output=evil.txt"}, ctx)
    assert not (ws / "evil.txt").exists()
