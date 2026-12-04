"""Terminal execution tool with actionable failure diagnostics (Section 8.5 & Harness Phase 2)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from Relay.security.sandbox import BackgroundProcessManager, ExecutionResult, SandboxRunner
from Relay.tools.base import BaseTool, ToolError, ToolResult
from Relay.tools.output_limits import (
    cap_line_width,
    get_tool_limits,
    looks_like_test_command,
    reduce_test_output,
    truncate_lines,
    truncate_middle,
)

_CMD_NOT_FOUND_RE = re.compile(
    r"(?:command not found|is not recognized as an internal or external command|not recognized as the name of a cmdlet)",
    re.IGNORECASE,
)
_MOD_NOT_FOUND_RE = re.compile(r"(?:ModuleNotFoundError|ImportError): No module named ['\"]?([^'\"\s]+)", re.IGNORECASE)
_PERM_DENIED_RE = re.compile(r"(?:permission denied|access is denied|operation not permitted)", re.IGNORECASE)


def _find_dependency_manifest(workspace_root: Path, mod_name: str) -> Optional[str]:
    """Return manifest filename if mod_name looks declared as a dependency in workspace."""
    root_pkg = mod_name.split(".")[0].strip().lower().replace("_", "-")
    if not root_pkg:
        return None
    for fname in ("pyproject.toml", "requirements.txt", "requirements-dev.txt", "setup.cfg"):
        cand = workspace_root / fname
        if not cand.is_file():
            continue
        try:
            text = cand.read_text(encoding="utf-8", errors="replace").lower().replace("_", "-")
        except OSError:
            continue
        if re.search(rf"(?<![a-z0-9\-]){re.escape(root_pkg)}(?![a-z0-9\-])", text):
            return fname
    return None


def build_command_failure_error(
    res: ExecutionResult,
    command: str,
    workspace_root: Path,
) -> ToolError:
    """Build a structured ToolError with actionable hints for command or test failures."""
    combined = res.output
    if res.timed_out:
        sec = res.timeout_seconds or max(1, round(res.duration_ms / 1000))
        return ToolError(
            code="timeout",
            message=f"Command timed out after {sec}s (exit_code={res.exit_code}).",
            hint="Use run_command(background=true) for servers/watchers, narrow the command scope, or pass a larger timeout.",
        )

    hints: list[str] = []
    if _CMD_NOT_FOUND_RE.search(combined):
        if "python" in command.lower() and "python3" not in command.lower():
            hints.append("Executable not found; try 'python3' or invoke via the workspace virtualenv.")
        else:
            hints.append("Command not found; verify it is installed or check PATH via get_environment.")
    mod_match = _MOD_NOT_FOUND_RE.search(combined)
    if mod_match:
        mod_name = mod_match.group(1)
        has_venv = any((workspace_root / name).is_dir() for name in (".venv", "venv"))
        manifest = _find_dependency_manifest(workspace_root, mod_name)
        if has_venv and manifest:
            hints.append(
                f"Module '{mod_name}' (listed in {manifest}) was not found; project has a local venv (.venv); ensure dependencies are installed there."
            )
        elif has_venv:
            hints.append(
                f"Module '{mod_name}' was not found; project has a local venv (.venv); ensure dependencies are installed there."
            )
        elif manifest:
            hints.append(
                f"Module '{mod_name}' (listed in {manifest}) was not found; verify the active interpreter via get_environment."
            )
        else:
            hints.append(f"Module '{mod_name}' was not found; verify the active interpreter via get_environment.")
    if _PERM_DENIED_RE.search(combined):
        hints.append("Permission denied; check file permissions or stay inside the workspace.")

    hint_text = " ".join(hints) if hints else "Inspect the command output above and fix the failing step before retrying."
    return ToolError(
        code="nonzero_exit",
        message=f"Command exited with code {res.exit_code} in {res.duration_ms}ms.",
        hint=hint_text,
    )


class RunCommandTool(BaseTool):
    name = "run_command"
    description = "Run shell command in workspace root (use forward slashes)."
    category = "execute"
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command"},
            "timeout": {"type": "integer", "description": "Timeout (s)", "default": 120},
            "background": {"type": "boolean", "description": "Run async", "default": False},
        },
        "required": ["command"],
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        max_cap = int(getattr(context, "max_command_timeout_seconds", 600) or 600)
        default_timeout = int(getattr(context, "default_command_timeout_seconds", 120) or 120)
        sandbox = getattr(context, "sandbox", None) or SandboxRunner(
            workspace_root,
            timeout_seconds=default_timeout,
            max_timeout_seconds=max_cap,
        )
        limits = get_tool_limits(context)

        command = arguments["command"]
        if not command.strip():
            return ToolResult.failure(
                code="invalid_arguments",
                message="command must be a non-empty string.",
                hint="Provide a shell command to run.",
            )

        if bool(arguments.get("background", False)):
            bg_mgr = getattr(context, "background_manager", None)
            if bg_mgr is None:
                bg_mgr = BackgroundProcessManager(workspace_root)
                try:
                    setattr(context, "background_manager", bg_mgr)
                except Exception:
                    pass
            info = bg_mgr.start(command)
            return ToolResult(
                content=(
                    f"Started background process id={info['id']} (pid={info['pid']}): {info['command']}\n"
                    f"Use read_process_output(id='{info['id']}', since_offset=0) to inspect logs and "
                    f"stop_process(id='{info['id']}') when done."
                ),
                success=True,
                metadata={"background": True, **info},
            )

        res = sandbox.run(
            command=command,
            timeout=arguments.get("timeout"),
        )
        full_output = res.output
        model_output = full_output
        meta: dict[str, Any] = {"exit_code": res.exit_code, "duration_ms": res.duration_ms}
        raw_content = None

        if limits.enabled:
            if looks_like_test_command(command):
                reduced = reduce_test_output(
                    full_output,
                    max_chars=limits.test_max_chars,
                    line_max_width=limits.line_max_width,
                )
                if reduced.truncated:
                    model_output = reduced.text
                    raw_content = full_output
                    meta.update(
                        {
                            "truncated": True,
                            "omitted_lines": reduced.omitted_lines,
                            "omitted_chars": reduced.omitted_chars,
                        }
                    )
            else:
                capped = cap_line_width(full_output, max_width=limits.line_max_width)
                half = max(5, limits.command_max_lines // 2)
                line_res = truncate_lines(
                    capped,
                    max_lines=limits.command_max_lines,
                    head=half,
                    tail=half,
                    preserve_error_lines=True,
                )
                char_res = truncate_middle(line_res.text, max_chars=limits.command_max_chars)
                if capped != full_output or line_res.truncated or char_res.truncated:
                    model_output = char_res.text
                    raw_content = full_output
                    meta.update(
                        {
                            "truncated": True,
                            "omitted_lines": line_res.omitted_lines + char_res.omitted_lines,
                            "omitted_chars": max(0, len(full_output) - len(model_output)),
                        }
                    )

        if res.exit_code == 0:
            return ToolResult(
                content=model_output,
                success=True,
                exit_code=0,
                duration_ms=res.duration_ms,
                raw_content=raw_content,
                metadata=meta,
            )

        tool_err = build_command_failure_error(res, command, workspace_root)
        annotated = f"{model_output}\n\n[{tool_err.message} Hint: {tool_err.hint}]"
        return ToolResult(
            content=annotated,
            success=False,
            exit_code=res.exit_code,
            duration_ms=res.duration_ms,
            error=tool_err.code,
            tool_error=tool_err,
            raw_content=raw_content,
            metadata=meta,
        )


class ReadProcessOutputTool(BaseTool):
    name = "read_process_output"
    description = "Read ring-buffered output from a background process."
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Process id"},
            "since_offset": {"type": "integer", "description": "Char offset", "default": 0},
        },
        "required": ["id"],
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        proc_id = str(arguments.get("id", "")).strip()
        since = int(arguments.get("since_offset", 0) or 0)
        bg_mgr = getattr(context, "background_manager", None)
        if bg_mgr is None:
            return ToolResult.failure(
                code="not_found",
                message=f"No background processes active in this session (id='{proc_id}').",
                hint="Start a background process first via run_command(background=true).",
            )
        res = bg_mgr.read_output(proc_id, since_offset=since)
        if res is None:
            return ToolResult.failure(
                code="not_found",
                message=f"Unknown background process id '{proc_id}'.",
                hint="Check active ids via the return value of run_command(background=true).",
            )
        text, next_offset, running, rc = res
        status = "running" if running else f"exited(code={rc})"
        header = f"[{proc_id} | {status} | next_offset={next_offset}]"
        body = text.strip() or "(no new output)"
        return ToolResult(
            content=f"{header}\n{body}",
            success=True,
            exit_code=rc,
            metadata={"id": proc_id, "next_offset": next_offset, "running": running},
        )


class StopProcessTool(BaseTool):
    name = "stop_process"
    description = "Stop a running session background process tree."
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Process id"},
        },
        "required": ["id"],
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        proc_id = str(arguments.get("id", "")).strip()
        bg_mgr = getattr(context, "background_manager", None)
        if bg_mgr is None:
            return ToolResult.failure(
                code="not_found",
                message=f"No background processes active in this session (id='{proc_id}').",
                hint="Start a background process first via run_command(background=true).",
            )
        stopped = bg_mgr.stop(proc_id)
        if stopped is None:
            return ToolResult.failure(
                code="not_found",
                message=f"Unknown background process id '{proc_id}'.",
                hint="Pass a valid process id returned by run_command(background=true).",
            )
        exit_code, tail = stopped
        msg = f"Stopped background process '{proc_id}' (exit_code={exit_code})."
        if tail.strip():
            msg += f"\nRecent output:\n{tail.strip()}"
        return ToolResult(content=msg, success=True, exit_code=exit_code, metadata={"id": proc_id})
