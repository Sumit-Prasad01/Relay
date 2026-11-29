"""Terminal execution tool (Section 8.5)."""

from pathlib import Path
from typing import Any, Dict
from Relay.security.sandbox import SandboxRunner
from Relay.tools.base import BaseTool, ToolResult
from Relay.tools.output_limits import (
    cap_line_width,
    get_tool_limits,
    looks_like_test_command,
    reduce_test_output,
    truncate_lines,
    truncate_middle,
)


class RunCommandTool(BaseTool):
    name = "run_command"
    description = "Run a terminal shell command inside the workspace directory."
    category = "execute"
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The shell command to execute"},
            "timeout": {"type": "integer", "description": "Command timeout in seconds", "default": 120},
        },
        "required": ["command"],
    }

    def run(self, arguments: Dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        sandbox = getattr(context, "sandbox", None) or SandboxRunner(workspace_root)
        limits = get_tool_limits(context)

        command = arguments["command"]
        res = sandbox.run(
            command=command,
            timeout=arguments.get("timeout"),
        )
        full_output = res.output
        model_output = full_output
        meta: Dict[str, Any] = {}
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
                    meta = {
                        "truncated": True,
                        "omitted_lines": reduced.omitted_lines,
                        "omitted_chars": reduced.omitted_chars,
                    }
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
                    meta = {
                        "truncated": True,
                        "omitted_lines": line_res.omitted_lines + char_res.omitted_lines,
                        "omitted_chars": max(0, len(full_output) - len(model_output)),
                    }

        return ToolResult(
            content=model_output,
            success=res.exit_code == 0,
            exit_code=res.exit_code,
            duration_ms=res.duration_ms,
            error=res.stderr if res.exit_code != 0 else None,
            raw_content=raw_content,
            metadata=meta,
        )
