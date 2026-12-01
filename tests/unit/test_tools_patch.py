from pathlib import Path
from Relay.tools.patch import ApplyPatchTool, EditFileTool


class MockContext:
    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root


def test_edit_file_tool(tmp_path):
    ctx = MockContext(tmp_path)
    file_path = tmp_path / "app.py"
    file_path.write_text("def run():\n    print('old')\n", encoding="utf-8")

    editor = EditFileTool()

    # Successful targeted edit
    res = editor.run({"path": "app.py", "old_str": "print('old')", "new_str": "print('new')"}, ctx)
    assert res.success is True
    assert "Diff:" in res.content
    assert "print('new')" in file_path.read_text(encoding="utf-8")

    # Target not found
    res_fail = editor.run({"path": "app.py", "old_str": "missing_string", "new_str": "x"}, ctx)
    assert res_fail.success is False
    assert "not found" in res_fail.content


def test_edit_file_multiple_matches(tmp_path):
    ctx = MockContext(tmp_path)
    file_path = tmp_path / "app.py"
    file_path.write_text("val = 1\nval = 1\n", encoding="utf-8")

    editor = EditFileTool()

    # Fails when multiple matches without allow_multi_edit
    res = editor.run({"path": "app.py", "old_str": "val = 1", "new_str": "val = 2"}, ctx)
    assert res.success is False
    assert "matches 2 locations" in res.content

    # Succeeds with allow_multi_edit
    res_multi = editor.run({"path": "app.py", "old_str": "val = 1", "new_str": "val = 2", "allow_multi_edit": True}, ctx)
    assert res_multi.success is True
    assert file_path.read_text(encoding="utf-8") == "val = 2\nval = 2\n"


def test_apply_patch_tool_modifies_file_and_rejects_bad_hunks(tmp_path):
    ctx = MockContext(tmp_path)
    target = tmp_path / "users.csv"
    target.write_text("name,role\nAlice,Dev\nBob,PM\n", encoding="utf-8")

    patcher = ApplyPatchTool()
    good_patch = "--- a/users.csv\n+++ b/users.csv\n@@ -1,3 +1,3 @@\n name,role\n-Alice,Dev\n+Alice,Staff Dev\n Bob,PM\n"
    res = patcher.run({"path": "users.csv", "patch": good_patch}, ctx)
    assert res.success is True
    assert "Successfully applied patch" in res.content
    assert target.read_text(encoding="utf-8") == "name,role\nAlice,Staff Dev\nBob,PM\n"

    # Line-number prefix from read_file is rejected clearly instead of silently returning success
    bad_prefix_patch = "@@\n-   2 | Alice,Staff Dev\n+   2 | Alice,VP\n"
    res_prefix = patcher.run({"path": "users.csv", "patch": bad_prefix_patch}, ctx)
    assert res_prefix.success is False
    assert "line-number prefixes" in res_prefix.content
    assert target.read_text(encoding="utf-8") == "name,role\nAlice,Staff Dev\nBob,PM\n"

    # Non-matching context fails explicitly
    res_miss = patcher.run({"path": "users.csv", "patch": "@@\n-NotHere\n+Updated\n"}, ctx)
    assert res_miss.success is False
    assert "did not match" in res_miss.content


def test_edit_file_fuzzy_tabs_vs_spaces_and_multi_match_line_numbers(tmp_path):
    ctx = MockContext(tmp_path)
    target = tmp_path / "tabbed.py"
    target.write_bytes(b"def f():\n\treturn 1\n\nval = 10\nval = 10\n")

    editor = EditFileTool()

    # Near-miss spaces vs tabs returns closest match with line numbers and tab/space note
    res_ws = editor.run(
        {"path": "tabbed.py", "old_str": "def f():\n    return 1", "new_str": "def f():\n    return 2"},
        ctx,
    )
    assert res_ws.success is False
    assert res_ws.error == "no_match"
    assert "Closest match at lines 1 to 2" in res_ws.content
    assert "tabs vs spaces" in res_ws.content

    # Multiple match reports exact 1-indexed line numbers
    res_multi = editor.run({"path": "tabbed.py", "old_str": "val = 10", "new_str": "val = 20"}, ctx)
    assert res_multi.success is False
    assert res_multi.error == "multi_match"
    assert "lines 4, 5" in res_multi.content

    # Rejects read_file line-number prefix
    res_prefix = editor.run({"path": "tabbed.py", "old_str": "    1 | def f():", "new_str": "    1 | def g():"}, ctx)
    assert res_prefix.success is False
    assert res_prefix.error == "line_prefix_error"


def test_crlf_preserved_byte_for_byte_across_edit_patch_and_multi_edit(tmp_path):
    from Relay.tools.patch import MultiEditTool

    ctx = MockContext(tmp_path)
    original_bytes = b"line_one = 1\r\nline_two = 2\r\nline_three = 3\r\n"

    # 1. EditFileTool preserves CRLF
    f1 = tmp_path / "win1.py"
    f1.write_bytes(original_bytes)
    res1 = EditFileTool().run({"path": "win1.py", "old_str": "line_two = 2", "new_str": "line_two = 22"}, ctx)
    assert res1.success is True
    assert f1.read_bytes() == b"line_one = 1\r\nline_two = 22\r\nline_three = 3\r\n"

    # 2. ApplyPatchTool preserves CRLF
    f2 = tmp_path / "win2.py"
    f2.write_bytes(original_bytes)
    patch = "@@ -1,3 +1,3 @@\n line_one = 1\n-line_two = 2\n+line_two = 22\n line_three = 3\n"
    res2 = ApplyPatchTool().run({"path": "win2.py", "patch": patch}, ctx)
    assert res2.success is True
    assert f2.read_bytes() == b"line_one = 1\r\nline_two = 22\r\nline_three = 3\r\n"

    # 3. MultiEditTool preserves CRLF and applies atomically
    f3 = tmp_path / "win3.py"
    f3.write_bytes(original_bytes)
    res3 = MultiEditTool().run(
        {
            "path": "win3.py",
            "edits": [
                {"old_str": "line_one = 1", "new_str": "line_one = 11"},
                {"old_str": "line_three = 3", "new_str": "line_three = 33"},
            ],
        },
        ctx,
    )
    assert res3.success is True
    assert f3.read_bytes() == b"line_one = 11\r\nline_two = 2\r\nline_three = 33\r\n"

    # 4. Atomic rollback on MultiEditTool when second edit fails
    res_fail = MultiEditTool().run(
        {
            "path": "win3.py",
            "edits": [
                {"old_str": "line_one = 11", "new_str": "line_one = 999"},
                {"old_str": "does_not_exist", "new_str": "nope"},
            ],
        },
        ctx,
    )
    assert res_fail.success is False
    assert "Edit #2 failed" in res_fail.content
    assert f3.read_bytes() == b"line_one = 11\r\nline_two = 2\r\nline_three = 33\r\n"

    # 5. LF file remains strictly LF even on Windows
    f_lf = tmp_path / "unix.py"
    f_lf.write_bytes(b"a = 1\nb = 2\n")
    res_lf = EditFileTool().run({"path": "unix.py", "old_str": "b = 2", "new_str": "b = 3"}, ctx)
    assert res_lf.success is True
    assert f_lf.read_bytes() == b"a = 1\nb = 3\n"


def test_read_before_edit_guard_and_post_edit_syntax_warning(tmp_path):
    from Relay.tools.filesystem import ReadFileTool

    class GuardedCtx:
        def __init__(self, ws, guard="auto", mode="ask", syntax=True):
            self.workspace_root = ws
            self.read_file_hashes = {}
            self.read_before_edit_guard = guard
            self.permission_mode = mode
            self.post_edit_syntax_check = syntax

    f = tmp_path / "mod.py"
    f.write_text("x = 1\ny = 2\n", encoding="utf-8")

    # Strict guard (auto + ask) blocks edit before read_file
    strict_ctx = GuardedCtx(tmp_path, guard="auto", mode="ask")
    res_blocked = EditFileTool().run({"path": "mod.py", "old_str": "x = 1", "new_str": "x = 10"}, strict_ctx)
    assert res_blocked.success is False
    assert res_blocked.error == "stale_or_unread_file"

    # After read_file, edit succeeds
    ReadFileTool().run({"path": "mod.py"}, strict_ctx)
    res_ok = EditFileTool().run({"path": "mod.py", "old_str": "x = 1", "new_str": "x = 10"}, strict_ctx)
    assert res_ok.success is True

    # External disk change invalidates read hash -> blocked until re-read
    f.write_text("x = 10\ny = 99\n", encoding="utf-8")
    res_stale = EditFileTool().run({"path": "mod.py", "old_str": "y = 99", "new_str": "y = 100"}, strict_ctx)
    assert res_stale.success is False
    assert res_stale.error == "stale_or_unread_file"

    # Soft guard (auto + full-auto) allows exact unique match with note & warns on Python syntax error without reverting
    soft_ctx = GuardedCtx(tmp_path, guard="auto", mode="full-auto")
    res_soft = EditFileTool().run({"path": "mod.py", "old_str": "y = 99", "new_str": "def broken(:\n"}, soft_ctx)
    assert res_soft.success is True
    assert "read_guard_note" in res_soft.metadata
    assert "Syntax error at line" in res_soft.content
    assert "def broken(:" in f.read_text(encoding="utf-8")
