from pathlib import Path
import pytest
from Relay.context.search import CodeSearchEngine


def test_python_code_search(tmp_path):
    # Setup source files
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    code_file = src_dir / "calc.py"
    code_file.write_text(
        "def add(a, b):\n"
        "    # Add two numbers\n"
        "    return a + b\n\n"
        "def multiply(a, b):\n"
        "    return a * b\n",
        encoding="utf-8",
    )

    searcher = CodeSearchEngine(tmp_path)

    # Literal search
    matches = searcher.search("def add", is_regex=False)
    assert len(matches) == 1
    assert matches[0].path == "src/calc.py"
    assert matches[0].line_number == 1
    assert "def add(a, b):" in matches[0].line_text

    # Regex search
    regex_matches = searcher.search(r"def\s+\w+\(a,\s*b\):", is_regex=True)
    assert len(regex_matches) == 2


def test_search_code_output_modes_context_and_case_sensitivity(tmp_path):
    from Relay.tools.search import SearchCodeTool

    (tmp_path / "a.py").write_text("header = 1\nTargetToken = 10\nfooter = 2\nTargetToken = 20\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("targettoken = 99\n", encoding="utf-8")

    class Ctx:
        def __init__(self, ws):
            self.workspace_root = ws

    ctx = Ctx(tmp_path)
    tool = SearchCodeTool()

    # output_mode="files" returns unique file paths
    res_files = tool.run({"query": "TargetToken", "output_mode": "files"}, ctx)
    assert res_files.success is True
    assert set(res_files.content.splitlines()) == {"a.py", "b.py"}

    # output_mode="count" returns per-file counts
    res_count = tool.run({"query": "TargetToken", "output_mode": "count"}, ctx)
    assert res_count.success is True
    assert "a.py: 2" in res_count.content
    assert "b.py: 1" in res_count.content

    # case_sensitive=True excludes lowercase b.py
    res_cs = tool.run({"query": "TargetToken", "output_mode": "files", "case_sensitive": True}, ctx)
    assert res_cs.success is True
    assert res_cs.content.splitlines() == ["a.py"]

    # context_lines includes surrounding lines
    res_ctx = tool.run({"query": "TargetToken", "context_lines": 1, "case_sensitive": True}, ctx)
    assert res_ctx.success is True
    assert "header = 1" in res_ctx.content
    assert "footer = 2" in res_ctx.content
