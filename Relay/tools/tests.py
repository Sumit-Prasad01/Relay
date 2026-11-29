"""Automated test execution tool (Section 8.1 & 8.5)."""

from pathlib import Path
from typing import Any, Dict
from Relay.context.project import ProjectDiscovery
from Relay.security.sandbox import SandboxRunner
from Relay.tools.base import BaseTool, ToolResult
from Relay.tools.output_limits import get_tool_limits, reduce_test_output


class RunTestsTool(BaseTool):
    name = "run_tests"
    description = "Run the project's test suite or a targeted test command."
    category = "execute"
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Specific test command to run (e.g. 'pytest tests/test_calc.py')"},
        },
    }

    def run(self, arguments: Dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        sandbox = getattr(context, "sandbox", None) or SandboxRunner(workspace_root)
        limits = get_tool_limits(context)

        cmd = arguments.get("command")
        if not cmd:
            discovery = ProjectDiscovery(workspace_root)
            info = discovery.discover()
            if info.test_commands:
                cmd = info.test_commands[0]
            else:
                return ToolResult(content="Error: No automated test command detected in project.", success=False)

        res = sandbox.run(cmd)
        full_output = res.output
        model_output = full_output
        raw_content = None
        meta: Dict[str, Any] = {}

        if limits.enabled:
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

        return ToolResult(
            content=model_output,
            success=res.exit_code == 0,
            exit_code=res.exit_code,
            duration_ms=res.duration_ms,
            raw_content=raw_content,
            metadata=meta,
        )
