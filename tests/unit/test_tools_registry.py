from pathlib import Path
from typing import ClassVar

from Relay.security.permissions import PermissionManager
from Relay.tools.registry import create_default_registry


class MockContext:
    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root


def test_default_registry_and_permissions(tmp_path):
    perm_mgr = PermissionManager(tmp_path, mode="plan")
    registry = create_default_registry(permission_manager=perm_mgr)
    ctx = MockContext(tmp_path)

    # Verify initial catalog tools registered
    tool_names = {t.name for t in registry.list_tools()}
    expected = {
        "list_files",
        "read_file",
        "write_file",
        "edit_file",
        "apply_patch",
        "search_code",
        "run_command",
        "run_tests",
        "git_status",
        "git_diff",
        "git_log",
        "git_branch",
        "git_commit",
        "diagnose_project",
        "get_environment",
    }
    assert expected.issubset(tool_names)

    # Plan mode blocks write_file execution
    res = registry.execute("write_file", {"path": "test.txt", "content": "data"}, ctx)
    assert res.success is False
    assert "plan" in res.content
    assert res.error == "permission_denied"

    # Plan mode allows read_file
    test_file = tmp_path / "hello.txt"
    test_file.write_text("hello", encoding="utf-8")
    res_read = registry.execute("read_file", {"path": "hello.txt"}, ctx)
    assert res_read.success is True
    assert "hello" in res_read.content


def test_tool_error_and_strict_argument_validation(tmp_path):
    from Relay.tools.base import BaseTool

    class CrashingTool(BaseTool):
        name = "crash_tool"
        description = "Crash test tool"
        category = "read"
        parameters: ClassVar[dict] = {
            "type": "object",
            "properties": {
                "count": {"type": "integer"},
                "mode": {"type": "string", "enum": ["fast", "full"]},
            },
            "required": ["count"],
        }

        def run(self, arguments, context):
            raise RuntimeError("boom")

    class Ctx:
        def __init__(self, ws, strict=True):
            self.workspace_root = ws
            self.strict_argument_validation = strict

    registry = create_default_registry(permission_manager=PermissionManager(tmp_path, mode="full-auto"))
    registry.register(CrashingTool())
    ctx = Ctx(tmp_path, strict=True)

    # Missing required arg -> structured ToolError
    res_missing = registry.execute("crash_tool", {}, ctx)
    assert res_missing.success is False
    assert res_missing.error == "invalid_arguments"
    assert res_missing.tool_error is not None
    assert res_missing.tool_error.code == "invalid_arguments"
    assert res_missing.tool_error.hint

    # Wrong type (bool is not accepted as integer!)
    res_bool = registry.execute("crash_tool", {"count": True}, ctx)
    assert res_bool.success is False
    assert res_bool.error == "invalid_arguments"

    # Invalid enum
    res_enum = registry.execute("crash_tool", {"count": 1, "mode": "bad"}, ctx)
    assert res_enum.success is False
    assert res_enum.error == "invalid_arguments"

    # Extra unexpected argument rejected
    res_extra = registry.execute("crash_tool", {"count": 1, "extra": 123}, ctx)
    assert res_extra.success is False
    assert res_extra.error == "invalid_arguments"
    assert "Unexpected argument" in res_extra.content

    # No-parameter tool rejects unexpected args
    res_status_extra = registry.execute("git_status", {"foo": "bar"}, ctx)
    assert res_status_extra.success is False
    assert res_status_extra.error == "invalid_arguments"

    # Unknown tool returns structured error
    res_unknown = registry.execute("nonexistent_tool", {}, ctx)
    assert res_unknown.success is False
    assert res_unknown.error == "tool_not_found"
    assert res_unknown.tool_error is not None

    # Config flag disables validation when False -> reaches tool.run and wraps exception
    ctx_off = Ctx(tmp_path, strict=False)
    res_crash = registry.execute("crash_tool", {}, ctx_off)
    assert res_crash.success is False
    assert res_crash.error == "execution_error"
    assert res_crash.tool_error is not None
    assert "RuntimeError: boom" in res_crash.content
    assert res_crash.to_dict()["tool_error"]["code"] == "execution_error"
