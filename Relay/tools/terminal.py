"""Terminal execution tool with actionable failure diagnostics (Section 8.5 & Harness Phase 2)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from Relay.security.sandbox import ExecutionResult, SandboxRunner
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


def build_command_failure_error(
    res: ExecutionResult,
    command: str,
    workspace_root: Path,
) -> ToolError:
    """Build a structured ToolError with actionable hints for command or test failures."""
    combined = res.output
    if res.timed_out:
        return ToolError(
            code="timeout",
            message=f"Command timed out after {res.duration_ms}ms (exit_code={res.exit_code}).",
            hint="Narrow the command scope, pass a larger timeout, or split into smaller steps.",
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
        if has_venv:
            hints.append(
                f"Module '{mod_name}' was not found; project has a local venv — ensure dependencies are installed there."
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
    description = (
        "Run a shell command inside the workspace root (prefer forward slashes '/', even on Windows)."
    )
    category = "execute"
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The shell command to execute"},
            "timeout": {"type": "integer", "description": "Command timeout in seconds", "default": 120},
        },
        "required": ["command"],
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        sandbox = getattr(context, "sandbox", None) or SandboxRunner(workspace_root)
        limits = get_tool_limits(context)

        command = arguments["command"]
        if not command.strip():
            return ToolResult.failure(
                code="invalid_arguments",
                message="command must be a non-empty string.",
                hint="Provide a shell command to run.",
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
