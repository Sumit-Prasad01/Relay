"""Git inspection and mutation tools (Section 8.1)."""

import subprocess
from pathlib import Path
from typing import Any, Dict
from Relay.security.permissions import resolve_workspace_path
from Relay.tools.base import BaseTool, ToolResult
from Relay.tools.output_limits import get_tool_limits, truncate_middle


def _git_run(cmd: list[str], cwd: Path) -> ToolResult:
    try:
        proc = subprocess.run(
            ["git"] + cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        combined = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
        if proc.returncode == 0:
            return ToolResult(
                content=combined or "(clean/no output)",
                success=True,
                exit_code=0,
            )
        return ToolResult.failure(
            code="git_error",
            message=combined or f"git {cmd[0]} failed with exit code {proc.returncode}.",
            hint="Inspect git status/branch state or verify arguments.",
            exit_code=proc.returncode,
            content=combined or f"Error: git {cmd[0]} failed (exit_code={proc.returncode}).",
        )
    except Exception as e:
        return ToolResult.failure(
            code="git_error",
            message=f"Git error: {e}",
            hint="Verify git is installed and the workspace is a valid git repository.",
        )


class GitStatusTool(BaseTool):
    name = "git_status"
    description = "Show the working tree status."
    category = "read"
    parameters = {"type": "object", "properties": {}}

    def run(self, arguments: Dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        return _git_run(["status", "--short"], workspace_root)


class GitDiffTool(BaseTool):
    name = "git_diff"
    description = "Show changes between commits, commit and working tree, etc."
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Optional specific file path to diff"},
        },
    }

    def run(self, arguments: Dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        limits = get_tool_limits(context)
        cmd = ["diff"]
        raw_path = arguments.get("path")
        safe_rel: str | None = None
        if raw_path:
            ok, resolved, err = resolve_workspace_path(workspace_root, str(raw_path))
            if not ok or resolved is None:
                return ToolResult(content=f"Blocked by policy: {err}", success=False, error="permission_denied")
            safe_rel = resolved.relative_to(workspace_root).as_posix()
            cmd.extend(["--", safe_rel])
        res = _git_run(cmd, workspace_root)
        if not res.success or not limits.enabled or len(res.content) <= limits.git_diff_max_chars:
            return res

        stat_cmd = ["diff", "--stat"]
        if safe_rel:
            stat_cmd.extend(["--", safe_rel])
        stat_res = _git_run(stat_cmd, workspace_root)
        stat_header = f"{stat_res.content}\n\n" if stat_res.success and stat_res.content else ""
        budget = max(500, limits.git_diff_max_chars - len(stat_header))
        mid = truncate_middle(res.content, max_chars=budget, head_ratio=0.8)
        return ToolResult(
            content=f"{stat_header}{mid.text}",
            success=res.success,
            exit_code=res.exit_code,
            raw_content=res.content,
            metadata={
                "truncated": True,
                "omitted_lines": mid.omitted_lines,
                "omitted_chars": mid.omitted_chars,
            },
        )


class GitLogTool(BaseTool):
    name = "git_log"
    description = "Show commit logs."
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "max_count": {"type": "integer", "description": "Number of commits to return", "default": 30},
        },
    }

    def run(self, arguments: Dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        limits = get_tool_limits(context)
        requested = int(arguments.get("max_count", limits.git_log_max_commits))
        n = min(max(1, requested), limits.git_log_max_commits) if limits.enabled else max(1, requested)
        res = _git_run(["log", f"-n{n}", "--oneline"], workspace_root)
        if limits.enabled and requested > limits.git_log_max_commits and res.success:
            res.content += f"\n... [git_log capped at {limits.git_log_max_commits} commits] ..."
            res.metadata = {"truncated": True, "capped_at": limits.git_log_max_commits}
        return res


class GitBranchTool(BaseTool):
    name = "git_branch"
    description = "Create or switch git branches."
    category = "git"
    parameters = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Branch name"},
            "create": {"type": "boolean", "description": "Create new branch", "default": False},
        },
        "required": ["name"],
    }

    def run(self, arguments: Dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        branch = str(arguments["name"]).strip()
        if not branch or branch.startswith("-"):
            return ToolResult.failure(
                code="invalid_arguments",
                message=f"Invalid branch name '{arguments['name']}'.",
                hint="Provide a non-empty git branch name not starting with '-'.",
            )
        cmd = ["checkout", "-b", branch] if arguments.get("create") else ["checkout", branch]
        return _git_run(cmd, workspace_root)


class GitCommitTool(BaseTool):
    name = "git_commit"
    description = "Record changes to the repository."
    category = "git"
    parameters = {
        "type": "object",
        "properties": {
            "message": {"type": "string", "description": "Commit message"},
            "all": {"type": "boolean", "description": "Stage all modified files (-a)", "default": True},
        },
        "required": ["message"],
    }

    def run(self, arguments: Dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        msg = str(arguments["message"]).strip()
        if not msg:
            return ToolResult.failure(
                code="invalid_arguments",
                message="Commit message must be non-empty.",
                hint="Provide a concise commit message.",
            )
        cmd = ["commit", "-m", msg]
        if arguments.get("all", True):
            cmd.append("-a")
        return _git_run(cmd, workspace_root)
