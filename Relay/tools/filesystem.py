"""Filesystem inspection and modification tools (Section 8.2)."""

from pathlib import Path
from typing import Any, Dict, List
from Relay.context.ignore import IgnoreRules
from Relay.security.permissions import resolve_workspace_path
from Relay.security.snapshots import SnapshotManager
from Relay.tools.base import BaseTool, ToolResult
from Relay.tools.output_limits import cap_line_width, get_tool_limits


class ListFilesTool(BaseTool):
    name = "list_files"
    description = "List files and directories in the workspace."
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative directory path (default: root)"},
            "max_results": {"type": "integer", "description": "Maximum number of entries to return", "default": 200},
        },
    }

    def run(self, arguments: Dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        ignore_rules = IgnoreRules(workspace_root)
        limits = get_tool_limits(context)
        rel = arguments.get("path", "") or "."
        ok, target_dir, err = resolve_workspace_path(workspace_root, str(rel))
        if not ok or target_dir is None:
            return ToolResult(content=f"Blocked by policy: {err}", success=False, error="permission_denied")
        requested_max = arguments.get("max_results")
        if limits.enabled:
            cap = limits.list_files_max_entries
            max_results = min(int(requested_max), cap) if requested_max is not None else cap
        else:
            max_results = int(requested_max) if requested_max is not None else 200

        if not target_dir.is_dir():
            return ToolResult(content=f"Error: Directory '{rel}' not found.", success=False)

        all_items: List[str] = []
        for p in sorted(target_dir.iterdir()):
            if p.is_symlink():
                try:
                    if not p.resolve().is_relative_to(workspace_root):
                        continue
                except Exception:
                    continue
            if ignore_rules.is_ignored(p):
                continue
            all_items.append(f"{p.name}/" if p.is_dir() else p.name)

        if not all_items:
            return ToolResult(content="(empty directory)", success=True)

        if len(all_items) > max_results:
            omitted = len(all_items) - max_results
            shown = all_items[:max_results]
            shown.append(f"... [{omitted:,} more entries omitted. Narrow path or increase max_results] ...")
            return ToolResult(
                content="\n".join(shown),
                success=True,
                raw_content="\n".join(all_items),
                metadata={"truncated": True, "omitted_entries": omitted},
            )

        return ToolResult(content="\n".join(all_items), success=True)


class ReadFileTool(BaseTool):
    name = "read_file"
    description = "Read the contents of a text file with line numbers."
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative file path to read"},
            "offset": {"type": "integer", "description": "Start line (1-indexed)", "default": 1},
            "limit": {"type": "integer", "description": "Maximum lines to read", "default": 250},
        },
        "required": ["path"],
    }

    def run(self, arguments: Dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        ok, file_path, err = resolve_workspace_path(workspace_root, str(arguments["path"]))
        if not ok or file_path is None:
            return ToolResult(content=f"Blocked by policy: {err}", success=False, error="permission_denied")
        limits = get_tool_limits(context)

        if not file_path.is_file():
            return ToolResult(content=f"Error: File '{arguments['path']}' does not exist.", success=False)

        try:
            raw = file_path.read_bytes()
            if b"\x00" in raw[:1024]:
                return ToolResult(
                    content=f"Error: '{arguments['path']}' is a binary file ({len(raw):,} bytes).",
                    success=False,
                )

            lines = raw.decode("utf-8", errors="replace").splitlines()
            total_lines = len(lines)
            explicit_range = (
                arguments.get("offset") is not None or arguments.get("limit") is not None
            )

            if limits.enabled and not explicit_range and lines:
                max_line_len = max(len(l) for l in lines)
                if max_line_len > limits.minified_line_threshold:
                    full_numbered = "\n".join(f"{i + 1:>5} | {l}" for i, l in enumerate(lines))
                    return ToolResult(
                        content=(
                            f"File '{arguments['path']}' appears minified or has oversized lines "
                            f"({total_lines:,} lines, max line {max_line_len:,} chars). "
                            "Pass explicit offset and limit to inspect a range."
                        ),
                        success=True,
                        raw_content=full_numbered,
                        metadata={"truncated": True, "reason": "minified", "omitted_lines": total_lines},
                    )

            offset = max(1, int(arguments.get("offset") or 1)) - 1
            if arguments.get("limit") is not None:
                limit = max(1, int(arguments["limit"]))
            elif limits.enabled:
                limit = limits.read_file_default_lines
            else:
                limit = max(1, total_lines)

            selected = lines[offset: offset + limit]
            if not selected:
                return ToolResult(content="(empty file)" if total_lines == 0 else f"(no lines in range; file has {total_lines} lines)", success=True)

            raw_numbered_selected = [f"{offset + idx + 1:>5} | {line}" for idx, line in enumerate(selected)]
            if limits.enabled:
                formatted_lines = [
                    f"{offset + idx + 1:>5} | {cap_line_width(line, max_width=limits.line_max_width)}"
                    for idx, line in enumerate(selected)
                ]
            else:
                formatted_lines = raw_numbered_selected

            start_line = offset + 1
            end_line = offset + len(selected)
            lines_omitted = max(0, total_lines - len(selected))
            width_truncated = formatted_lines != raw_numbered_selected

            if lines_omitted > 0:
                formatted_lines.append(
                    f"[lines {start_line}-{end_line} of {total_lines}; use offset={end_line + 1} to read more]"
                )
            elif total_lines > 0 and limits.enabled:
                formatted_lines.append(f"[lines {start_line}-{end_line} of {total_lines}]")

            content_out = "\n".join(formatted_lines)
            if lines_omitted > 0 or width_truncated:
                full_numbered = "\n".join(f"{i + 1:>5} | {l}" for i, l in enumerate(lines))
                return ToolResult(
                    content=content_out,
                    success=True,
                    raw_content=full_numbered,
                    metadata={"truncated": True, "omitted_lines": lines_omitted},
                )

            return ToolResult(content=content_out, success=True)
        except Exception as e:
            return ToolResult(content=f"Error reading '{arguments['path']}': {e}", success=False)


class WriteFileTool(BaseTool):
    name = "write_file"
    description = "Create or overwrite a file with full contents."
    category = "write"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative file path to write"},
            "content": {"type": "string", "description": "Full file contents"},
        },
        "required": ["path", "content"],
    }

    def run(self, arguments: Dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        ok, file_path, err = resolve_workspace_path(workspace_root, str(arguments["path"]))
        if not ok or file_path is None:
            return ToolResult(content=f"Blocked by policy: {err}", success=False, error="permission_denied")
        content = arguments["content"]

        # Capture pre-change snapshot
        snapshots = getattr(context, "snapshots", None) or SnapshotManager(workspace_root)
        snapshots.capture_snapshot(file_path)

        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return ToolResult(content=f"Successfully wrote {len(content)} characters to {arguments['path']}.")
