"""Filesystem inspection, glob search, and file write tools (Section 8.2 & Harness Phase 2)."""

from __future__ import annotations

import difflib
import fnmatch
from pathlib import Path
from typing import Any

from Relay.context.ignore import IgnoreRules
from Relay.security.permissions import is_path_denied, is_safe_file_glob, resolve_workspace_path
from Relay.security.snapshots import SnapshotManager
from Relay.tools.base import BaseTool, ToolResult
from Relay.tools.output_limits import cap_line_width, get_tool_limits
from Relay.tools.patch import (
    check_python_syntax,
    normalize_newlines,
    record_file_hash,
    suggest_near_miss_files,
)


def _is_external_symlink(path: Path, workspace_root: Path) -> bool:
    if not path.is_symlink():
        return False
    try:
        return not path.resolve().is_relative_to(workspace_root)
    except OSError:
        return True


class ListFilesTool(BaseTool):
    name = "list_files"
    description = "List directory entries."
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Directory"},
            "max_results": {"type": "integer", "description": "Max entries", "default": 200},
        },
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        ignore_rules = IgnoreRules(workspace_root)
        limits = get_tool_limits(context)
        rel = arguments.get("path", "") or "."
        ok, target_dir, err = resolve_workspace_path(workspace_root, str(rel))
        if not ok or target_dir is None:
            return ToolResult.failure(
                code="permission_denied",
                message=err or f"Directory '{rel}' is outside workspace boundaries.",
                hint="Pass a relative path inside the workspace, e.g. '.'.",
                content=f"Blocked by policy: {err}",
            )

        requested_max = arguments.get("max_results")
        if limits.enabled:
            cap = limits.list_files_max_entries
            max_results = min(max(1, int(requested_max)), cap) if requested_max is not None else cap
        else:
            max_results = max(1, int(requested_max)) if requested_max is not None else 200

        if not target_dir.is_dir():
            near_msg, near_hint = suggest_near_miss_files(target_dir, workspace_root)
            return ToolResult.failure(
                code="not_found",
                message=f"Directory '{rel}' not found.{near_msg}",
                hint=near_hint,
            )

        all_items: list[str] = []
        for p in sorted(target_dir.iterdir()):
            if _is_external_symlink(p, workspace_root):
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


class FindFilesTool(BaseTool):
    name = "find_files"
    description = "Find workspace files matching a relative glob."
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Glob pattern"},
            "path": {"type": "string", "description": "Base dir", "default": "."},
            "max_results": {"type": "integer", "description": "Max entries", "default": 200},
        },
        "required": ["pattern"],
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        ignore_rules = IgnoreRules(workspace_root)
        limits = get_tool_limits(context)

        pattern = str(arguments["pattern"]).strip()
        if not pattern or not is_safe_file_glob(pattern):
            return ToolResult.failure(
                code="permission_denied",
                message=f"Unsafe or empty glob pattern '{pattern}'.",
                hint="Use a relative glob like '*.py' or 'src/**/*.ts' without '..' or leading '/'.",
                content=f"Blocked by policy: unsafe file pattern '{pattern}'.",
            )

        rel = arguments.get("path") or "."
        ok, base_dir, err = resolve_workspace_path(workspace_root, str(rel))
        if not ok or base_dir is None:
            return ToolResult.failure(
                code="permission_denied",
                message=err or f"Path '{rel}' is outside workspace boundaries.",
                hint="Pass a relative directory inside the workspace, e.g. '.'.",
                content=f"Blocked by policy: {err}",
            )

        if not base_dir.is_dir():
            near_msg, near_hint = suggest_near_miss_files(base_dir, workspace_root)
            return ToolResult.failure(
                code="not_found",
                message=f"Directory '{rel}' not found.{near_msg}",
                hint=near_hint,
            )

        requested_max = arguments.get("max_results")
        if limits.enabled:
            cap = limits.list_files_max_entries
            max_results = min(max(1, int(requested_max)), cap) if requested_max is not None else cap
        else:
            max_results = max(1, int(requested_max)) if requested_max is not None else 200

        norm_pat = pattern.replace("\\", "/")
        has_slash = "/" in norm_pat
        matches: list[str] = []

        for p in sorted(base_dir.rglob("*")):
            if _is_external_symlink(p, workspace_root) or not p.is_file():
                continue
            try:
                resolved = p.resolve()
                if not resolved.is_relative_to(workspace_root):
                    continue
            except OSError:
                continue
            if ignore_rules.is_ignored(p):
                continue

            rel_to_base = p.relative_to(base_dir).as_posix()
            target = rel_to_base if has_slash else p.name
            if fnmatch.fnmatch(target, norm_pat) or fnmatch.fnmatch(rel_to_base, norm_pat):
                matches.append(p.relative_to(workspace_root).as_posix())

        if not matches:
            return ToolResult(content=f"No files matched pattern '{pattern}'.", success=True)

        if len(matches) > max_results:
            omitted = len(matches) - max_results
            shown = matches[:max_results]
            shown.append(f"... [{omitted:,} more matches omitted. Narrow pattern or path] ...")
            return ToolResult(
                content="\n".join(shown),
                success=True,
                raw_content="\n".join(matches),
                metadata={"truncated": True, "omitted_entries": omitted},
            )

        return ToolResult(content="\n".join(matches), success=True)


class ReadFileTool(BaseTool):
    name = "read_file"
    description = "Read numbered lines (pass offset/limit on large files; strip prefixes before editing)."
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path"},
            "offset": {"type": "integer", "description": "1-indexed start", "default": 1},
            "limit": {"type": "integer", "description": "Max lines", "default": 250},
        },
        "required": ["path"],
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        path_label = str(arguments["path"])
        ok, file_path, err = resolve_workspace_path(workspace_root, path_label)
        if not ok or file_path is None:
            return ToolResult.failure(
                code="permission_denied",
                message=err or f"Path '{path_label}' is outside workspace boundaries.",
                hint="Pass a relative path inside the workspace, or call list_files on '.' first.",
                content=f"Blocked by policy: {err}",
            )
        deny_match = is_path_denied(
            file_path,
            workspace_root,
            getattr(context, "deny_paths", None),
        )
        if deny_match:
            return ToolResult.failure(
                code="permission_denied",
                message=f"Access denied: '{path_label}' matches protected deny rule '{deny_match}'.",
                hint="Secret and credential paths cannot be read by tools.",
                content=f"Blocked by policy: '{path_label}' matches deny rule '{deny_match}'.",
            )
        limits = get_tool_limits(context)

        if not file_path.is_file():
            near_msg, near_hint = suggest_near_miss_files(file_path, workspace_root)
            return ToolResult.failure(
                code="not_found",
                message=f"File '{path_label}' does not exist.{near_msg}",
                hint=near_hint,
            )

        try:
            raw = file_path.read_bytes()
            if b"\x00" in raw[:1024]:
                return ToolResult.failure(
                    code="binary_file",
                    message=f"'{path_label}' is a binary file ({len(raw):,} bytes).",
                    hint="Inspect text/source files instead of binary artifacts.",
                )

            record_file_hash(context, file_path, raw)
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
                            f"File '{path_label}' appears minified or has oversized lines "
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

            selected = lines[offset : offset + limit]
            if not selected:
                return ToolResult(
                    content="(empty file)" if total_lines == 0 else f"(no lines in range; file has {total_lines} lines)",
                    success=True,
                )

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
            return ToolResult.failure(
                code="read_error",
                message=f"Error reading '{path_label}': {e}",
                hint="Verify file permissions and encoding.",
            )


class WriteFileTool(BaseTool):
    name = "write_file"
    description = "Use edit_file or apply_patch for modifying existing files; write_file is for new files or full rewrites."
    category = "write"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path"},
            "content": {"type": "string", "description": "Full content"},
        },
        "required": ["path", "content"],
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        path_label = str(arguments["path"])
        ok, file_path, err = resolve_workspace_path(workspace_root, path_label)
        if not ok or file_path is None:
            return ToolResult.failure(
                code="permission_denied",
                message=err or f"Path '{path_label}' is outside workspace boundaries.",
                hint="Use a relative path inside the workspace.",
                content=f"Blocked by policy: {err}",
            )
        content = arguments["content"]

        # Capture pre-change snapshot
        snapshots = getattr(context, "snapshots", None) or SnapshotManager(workspace_root)
        before_snap = snapshots.capture_snapshot(file_path)

        file_path.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = content.encode("utf-8")
        file_path.write_bytes(raw_bytes)
        record_file_hash(context, file_path, raw_bytes)
        snapshots.record_change(file_path, before_snap, raw_bytes, context)

        syntax_warn = check_python_syntax(file_path, normalize_newlines(content), context)
        msg = f"Successfully wrote {len(content)} characters to {path_label}."
        meta: dict[str, Any] = {}
        if before_snap is not None:
            before_lines = normalize_newlines(before_snap.content).splitlines()
            after_lines = normalize_newlines(content).splitlines()
            if len(before_lines) >= 5 and len(after_lines) >= 5:
                sim = difflib.SequenceMatcher(None, before_lines, after_lines).ratio()
                if sim > 0.80:
                    hint_msg = (
                        "Note: Existing file shares >80% of lines with your write_file content; "
                        "prefer edit_file or apply_patch for targeted edits to save output tokens."
                    )
                    msg += f"\n{hint_msg}"
                    meta["prefer_targeted_edit_hint"] = True
        if syntax_warn:
            msg += f"\n{syntax_warn}"
            meta["syntax_warning"] = syntax_warn
        return ToolResult(content=msg, success=True, metadata=meta)
