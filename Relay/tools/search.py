"""Code search tool (Section 8.3 & Harness Phase 2)."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

from Relay.context.search import CodeSearchEngine, SearchMatch
from Relay.security.permissions import is_safe_file_glob
from Relay.tools.base import BaseTool, ToolResult
from Relay.tools.output_limits import cap_line_width, get_tool_limits


def _format_match_lines(m: SearchMatch, context_lines: int) -> list[str]:
    if context_lines <= 0 or (not m.context_before and not m.context_after):
        return [f"{m.path}:{m.line_number}: {m.line_text}"]
    out: list[str] = []
    start_before = m.line_number - len(m.context_before)
    for offset, txt in enumerate(m.context_before):
        out.append(f"{m.path}:{start_before + offset}- {txt}")
    out.append(f"{m.path}:{m.line_number}: {m.line_text}")
    for offset, txt in enumerate(m.context_after, start=1):
        out.append(f"{m.path}:{m.line_number + offset}- {txt}")
    return out


class SearchCodeTool(BaseTool):
    name = "search_code"
    description = (
        "Search workspace code for text or regex patterns. Use output_mode='files' for cheap file discovery."
    )
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Text or regex to search for"},
            "is_regex": {"type": "boolean", "description": "Treat query as regular expression", "default": False},
            "file_glob": {"type": "string", "description": "Optional file glob filter, e.g. '*.py'"},
            "output_mode": {
                "type": "string",
                "enum": ["matches", "files", "count"],
                "description": "Output format: matches (lines), files (paths only), or count (per-file counts)",
                "default": "matches",
            },
            "context_lines": {"type": "integer", "description": "Context lines around each match (-C)", "default": 0},
            "case_sensitive": {"type": "boolean", "description": "Force case-sensitive (true) or insensitive (false) search"},
            "max_results": {"type": "integer", "description": "Maximum matches to return", "default": 50},
        },
        "required": ["query"],
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        file_glob = arguments.get("file_glob")
        if file_glob is not None and str(file_glob).strip() and not is_safe_file_glob(str(file_glob)):
            return ToolResult.failure(
                code="permission_denied",
                message=f"Unsafe file_glob '{file_glob}'.",
                hint="Use a relative glob like '*.py' or 'src/**/*.py' without '..' or leading '/'.",
                content=f"Blocked by policy: unsafe file_glob '{file_glob}'.",
            )

        query = arguments["query"]
        if not query:
            return ToolResult.failure(
                code="invalid_arguments",
                message="query must be a non-empty string.",
                hint="Provide text or a regex pattern to search for.",
            )

        output_mode = arguments.get("output_mode") or "matches"
        context_lines = max(0, int(arguments.get("context_lines") or 0))
        case_sensitive = arguments.get("case_sensitive")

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
            query=query,
            is_regex=bool(arguments.get("is_regex", False)),
            file_glob=file_glob,
            max_results=fetch_limit,
            context_lines=context_lines if output_mode == "matches" else 0,
            case_sensitive=case_sensitive,
        )

        if not matches:
            return ToolResult(content=f"No matches found for '{query}'.", success=True)

        has_more = limits.enabled and len(matches) > effective_max
        shown_matches = matches[:effective_max]

        if output_mode == "files":
            unique_files = list(dict.fromkeys(m.path for m in shown_matches))
            lines = list(unique_files)
            if has_more:
                lines.append(f"... [Search capped at {effective_max} matches; more files may match] ...")
            return ToolResult(content="\n".join(lines), success=True)

        if output_mode == "count":
            counts: OrderedDict[str, int] = OrderedDict()
            for m in shown_matches:
                counts[m.path] = counts.get(m.path, 0) + 1
            lines = [f"{path}: {cnt}" for path, cnt in counts.items()]
            lines.append(f"Total: {len(shown_matches)} match(es) across {len(counts)} file(s).")
            if has_more:
                lines.append(f"... [Search capped at {effective_max} matches] ...")
            return ToolResult(content="\n".join(lines), success=True)

        raw_lines: list[str] = []
        for m in matches:
            raw_lines.extend(_format_match_lines(m, context_lines))

        lines: list[str] = []
        for m in shown_matches:
            for item in _format_match_lines(m, context_lines):
                lines.append(
                    cap_line_width(item, max_width=limits.line_max_width)
                    if limits.enabled
                    else item
                )
            if context_lines > 0:
                lines.append("--")
        if context_lines > 0 and lines and lines[-1] == "--":
            lines.pop()

        width_truncated = any(
            len(line) > limits.line_max_width for line in raw_lines
        ) if limits.enabled else False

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
