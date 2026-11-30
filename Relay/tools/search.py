"""Code search tool (Section 8.3)."""

from pathlib import Path
from typing import Any, Dict
from Relay.context.search import CodeSearchEngine
from Relay.security.permissions import is_safe_file_glob
from Relay.tools.base import BaseTool, ToolResult
from Relay.tools.output_limits import cap_line_width, get_tool_limits


class SearchCodeTool(BaseTool):
    name = "search_code"
    description = "Search codebase for a pattern or keyword using ripgrep with fallback."
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Text or regex to search for"},
            "is_regex": {"type": "boolean", "description": "Treat query as regular expression", "default": False},
            "file_glob": {"type": "string", "description": "Optional file glob filter, e.g. '*.py'"},
            "max_results": {"type": "integer", "description": "Maximum matches to return", "default": 50},
        },
        "required": ["query"],
    }

    def run(self, arguments: Dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        file_glob = arguments.get("file_glob")
        if file_glob is not None and str(file_glob).strip() and not is_safe_file_glob(str(file_glob)):
            return ToolResult(
                content=f"Blocked by policy: unsafe file_glob '{file_glob}'.",
                success=False,
                error="permission_denied",
            )
        engine = CodeSearchEngine(workspace_root)
        limits = get_tool_limits(context)

        requested_max = arguments.get("max_results")
        if limits.enabled:
            effective_max = (
                min(max(1, int(requested_max)), limits.search_max_matches)
                if requested_max is not None
                else limits.search_max_matches
            )
            fetch_limit = effective_max + 1
        else:
            effective_max = max(1, int(requested_max)) if requested_max is not None else 50
            fetch_limit = effective_max

        matches = engine.search(
            query=arguments["query"],
            is_regex=arguments.get("is_regex", False),
            file_glob=arguments.get("file_glob"),
            max_results=fetch_limit,
        )

        if not matches:
            return ToolResult(content=f"No matches found for '{arguments['query']}'.", success=True)

        has_more = limits.enabled and len(matches) > effective_max
        shown_matches = matches[:effective_max]

        raw_lines = [f"{m.path}:{m.line_number}: {m.line_text}" for m in matches]
        if limits.enabled:
            lines = [
                cap_line_width(f"{m.path}:{m.line_number}: {m.line_text}", max_width=limits.line_max_width)
                for m in shown_matches
            ]
        else:
            lines = [f"{m.path}:{m.line_number}: {m.line_text}" for m in shown_matches]

        width_truncated = lines != raw_lines[: len(lines)]
        if has_more:
            lines.append(
                f"... [Search results capped at {effective_max} matches. "
                "Narrow your query or pass file_glob to see specific matches] ..."
            )

        if has_more or width_truncated:
            return ToolResult(
                content="\n".join(lines),
                success=True,
                raw_content="\n".join(raw_lines),
                metadata={"truncated": True, "capped_at": effective_max if has_more else None},
            )

        return ToolResult(content="\n".join(lines), success=True)
