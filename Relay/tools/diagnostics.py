"""Project, runtime environment, and syntax/lint diagnostic tools (Section 8.1 & Harness Phase 2)."""

from __future__ import annotations

import ast
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from Relay.context.ignore import IgnoreRules
from Relay.context.project import ProjectDiscovery
from Relay.security.permissions import resolve_workspace_path
from Relay.tools.base import BaseTool, ToolResult
from Relay.tools.patch import suggest_near_miss_files


class DiagnoseProjectTool(BaseTool):
    name = "diagnose_project"
    description = "Detect repository languages, manifests, test commands, and instruction files."
    category = "read"
    parameters = {"type": "object", "properties": {}}

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        discovery = ProjectDiscovery(workspace_root)
        info = discovery.discover()

        lines = [
            f"Workspace: {info.workspace_root}",
            f"Git: {'Yes (' + str(info.git_branch) + ')' if info.is_git else 'No'}",
            f"Languages: {', '.join(info.languages) or 'Unknown'}",
            f"Manifests: {', '.join(info.manifests) or 'None'}",
            f"Test Commands: {', '.join(info.test_commands) or 'None'}",
            f"Lint Commands: {', '.join(info.lint_commands) or 'None'}",
            f"Instruction Files: {', '.join(info.instruction_files) or 'None'}",
        ]
        return ToolResult(content="\n".join(lines), success=True)


class GetEnvironmentTool(BaseTool):
    name = "get_environment"
    description = "Return runtime details: OS, Python version, interpreter path, and architecture."
    category = "read"
    parameters = {"type": "object", "properties": {}}

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        lines = [
            f"OS: {platform.system()} {platform.release()}",
            f"Platform: {sys.platform}",
            f"Python: {sys.version.split()[0]}",
            f"Executable: {sys.executable}",
            f"Architecture: {platform.machine()}",
        ]
        return ToolResult(content="\n".join(lines), success=True)


class GetDiagnosticsTool(BaseTool):
    name = "get_diagnostics"
    description = "Check Python syntax (ast.parse) and optional ruff lint diagnostics for a file or workspace."
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Optional relative file or directory path (default: '.')"},
        },
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        rel = arguments.get("path") or "."
        ok, target, err = resolve_workspace_path(workspace_root, str(rel))
        if not ok or target is None:
            return ToolResult.failure(
                code="permission_denied",
                message=err or f"Path '{rel}' is outside workspace boundaries.",
                hint="Pass a relative file or directory inside the workspace.",
                content=f"Blocked by policy: {err}",
            )

        if not target.exists():
            near_msg, near_hint = suggest_near_miss_files(target, workspace_root)
            return ToolResult.failure(
                code="not_found",
                message=f"Target '{rel}' does not exist.{near_msg}",
                hint=near_hint,
            )

        ignore_rules = IgnoreRules(workspace_root)
        py_files: list[Path] = []
        if target.is_file():
            if target.suffix.lower() == ".py":
                py_files.append(target)
        else:
            for p in sorted(target.rglob("*.py")):
                try:
                    if not p.resolve().is_relative_to(workspace_root):
                        continue
                except OSError:
                    continue
                if not ignore_rules.is_ignored(p):
                    py_files.append(p)
                if len(py_files) >= 200:
                    break

        issues: list[str] = []
        for py_file in py_files:
            rel_name = py_file.relative_to(workspace_root).as_posix()
            try:
                src = py_file.read_text(encoding="utf-8", errors="replace")
                ast.parse(src, filename=rel_name)
            except SyntaxError as exc:
                issues.append(f"{rel_name}:{exc.lineno or 1}: SyntaxError: {exc.msg}")
            except OSError as exc:
                issues.append(f"{rel_name}: ReadError: {exc}")

        ruff_bin = shutil.which("ruff")
        if ruff_bin and py_files:
            try:
                proc = subprocess.run(
                    [ruff_bin, "check", "--no-cache", "--output-format=concise", str(target)],
                    cwd=workspace_root,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=10,
                )
                for line in proc.stdout.splitlines():
                    s = line.strip()
                    if s and not s.startswith("Found ") and s not in issues:
                        issues.append(s)
                        if len(issues) >= 50:
                            break
            except Exception:
                pass

        if not py_files:
            return ToolResult(content=f"No Python files found under '{rel}'.", success=True)
        if not issues:
            return ToolResult(content=f"No diagnostics found across {len(py_files)} Python file(s).", success=True)

        return ToolResult(
            content="\n".join(issues[:50]),
            success=True,
            metadata={"diagnostic_count": len(issues), "files_checked": len(py_files)},
        )
