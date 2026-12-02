"""Targeted file editing, atomic multi-edit, and unified diff patcher tools (Section 8.4 & Harness Phase 2)."""

from __future__ import annotations

import ast
import difflib
import hashlib
import re
from pathlib import Path
from typing import Any, Optional

from Relay.security.permissions import resolve_workspace_path
from Relay.security.snapshots import SnapshotManager
from Relay.tools.base import BaseTool, ToolResult

_HUNK_HEADER_RE = re.compile(r"^@@\s*(?:-(\d+)(?:,(\d+))?)?\s*(?:\+(\d+)(?:,(\d+))?)?\s*@@")
_LINE_PREFIX_RE = re.compile(r"^\s*\d+\s*(?:\||→)\s")


def compute_bytes_hash(raw: bytes) -> str:
    """Return a stable SHA-256 hex digest for file contents."""
    return hashlib.sha256(raw).hexdigest()


def record_file_hash(context: Any, file_path: Path, raw: bytes) -> None:
    """Record the latest known byte hash of a read/edited file in session context."""
    hashes = getattr(context, "read_file_hashes", None)
    if isinstance(hashes, dict):
        hashes[str(file_path.resolve())] = compute_bytes_hash(raw)


def detect_line_ending(raw: bytes) -> str:
    """Detect whether a file uses CRLF or LF line endings."""
    crlf_count = raw.count(b"\r\n")
    lf_only_count = raw.count(b"\n") - crlf_count
    if crlf_count > 0 and crlf_count >= lf_only_count:
        return "\r\n"
    return "\n"


def normalize_newlines(text: str) -> str:
    """Normalize CRLF/CR line endings to LF for matching."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_normalized_text(file_path: Path) -> tuple[str, str, bytes]:
    """Read raw file bytes and return (lf_normalized_text, original_line_ending, raw_bytes)."""
    raw = file_path.read_bytes()
    line_ending = detect_line_ending(raw)
    normalized = normalize_newlines(raw.decode("utf-8", errors="replace"))
    return normalized, line_ending, raw


def write_preserving_line_endings(
    file_path: Path,
    normalized_text: str,
    line_ending: str,
) -> bytes:
    """Write normalized LF text back to disk preserving the original line-ending style."""
    clean = normalize_newlines(normalized_text)
    out_text = clean.replace("\n", line_ending) if line_ending != "\n" else clean
    out_bytes = out_text.encode("utf-8")
    file_path.write_bytes(out_bytes)
    return out_bytes


def suggest_near_miss_files(
    target_path: Path,
    workspace_root: Path,
) -> tuple[str, str]:
    """Build a near-miss filename message suffix and actionable list_files hint."""
    parent = target_path.parent
    rel_parent = "."
    suggestions: list[str] = []
    try:
        resolved_parent = parent.resolve()
        if resolved_parent.is_dir() and resolved_parent.is_relative_to(workspace_root):
            rel_parent = resolved_parent.relative_to(workspace_root).as_posix() or "."
            candidates = [p.name for p in resolved_parent.iterdir()]
            suggestions = difflib.get_close_matches(target_path.name, candidates, n=5, cutoff=0.4)
    except OSError:
        pass

    extra = f" Near matches in '{rel_parent}': {', '.join(suggestions)}." if suggestions else ""
    hint = f"Call list_files on '{rel_parent}' to check available paths."
    return extra, hint


def has_line_number_prefix(text: str, file_lines: list[str]) -> bool:
    """Return True when text appears to include read_file line-number prefixes ('  12 | ...')."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    if not any(_LINE_PREFIX_RE.match(line) for line in lines):
        return False
    return not any(_LINE_PREFIX_RE.match(fl) for fl in file_lines)


def check_read_before_edit(
    file_path: Path,
    raw_bytes: bytes,
    path_label: str,
    context: Any,
) -> tuple[Optional[ToolResult], Optional[str]]:
    """Verify whether the target file was read and unchanged since the last read.

    Returns (blocking_error_result, soft_warning_note).
    """
    guard = getattr(context, "read_before_edit_guard", "off")
    hashes = getattr(context, "read_file_hashes", None)
    if guard == "off" or not isinstance(hashes, dict):
        return None, None

    effective = guard
    if guard == "auto":
        mode = getattr(context, "permission_mode", "ask")
        effective = "soft" if mode in ("auto-edit", "full-auto") else "strict"

    recorded = hashes.get(str(file_path.resolve()))
    current = compute_bytes_hash(raw_bytes)
    if recorded is None:
        issue = f"File '{path_label}' has not been read in this session."
    elif recorded != current:
        issue = f"File '{path_label}' changed on disk since it was last read."
    else:
        return None, None

    if effective == "strict":
        return (
            ToolResult.failure(
                code="stale_or_unread_file",
                message=issue,
                hint=f"Call read_file on '{path_label}' before editing.",
            ),
            None,
        )
    return None, f"Note: {issue} Verify changes or call read_file first next time."


def check_python_syntax(
    file_path: Path,
    normalized_text: str,
    context: Any,
) -> Optional[str]:
    """Run non-blocking ast.parse verification on edited Python files when enabled."""
    if not getattr(context, "post_edit_syntax_check", True):
        return None
    if file_path.suffix.lower() != ".py":
        return None
    try:
        ast.parse(normalized_text, filename=str(file_path))
        return None
    except SyntaxError as exc:
        line_no = exc.lineno or "?"
        return f"Warning: Syntax error at line {line_no} after edit: {exc.msg}."


def _find_best_line_window(
    file_lines: list[str],
    target_lines: list[str],
) -> tuple[int, int, float]:
    """Locate the 0-based [start, end) window in file_lines most similar to target_lines."""
    if not file_lines or not target_lines:
        return 0, 0, 0.0

    win_len = min(len(file_lines), max(1, len(target_lines)))
    norm_target = [line.strip() for line in target_lines]
    best_score = -1.0
    best_start = 0

    for start in range(0, len(file_lines) - win_len + 1):
        window = [line.strip() for line in file_lines[start : start + win_len]]
        score = difflib.SequenceMatcher(None, norm_target, window).ratio()
        if score > best_score:
            best_score = score
            best_start = start

    return best_start, best_start + win_len, best_score


def _describe_whitespace_diff(
    file_lines: list[str],
    start: int,
    target_lines: list[str],
) -> Optional[str]:
    """Identify tab/space or indentation differences when stripped lines match."""
    end = start + len(target_lines)
    if end > len(file_lines):
        return None
    window = file_lines[start:end]
    if [line.strip() for line in window] != [line.strip() for line in target_lines]:
        return None

    diffs: list[str] = []
    for offset, (actual, expected) in enumerate(zip(window, target_lines)):
        if actual != expected:
            line_no = start + offset + 1
            actual_lead = actual[: len(actual) - len(actual.lstrip())]
            expected_lead = expected[: len(expected) - len(expected.lstrip())]
            if ("\t" in actual_lead) != ("\t" in expected_lead):
                diffs.append(f"line {line_no} (tabs vs spaces)")
            else:
                diffs.append(f"line {line_no}")
    if diffs:
        shown = ", ".join(diffs[:3])
        return f"Whitespace differs at {shown}."
    return None


def _format_snippet(file_lines: list[str], start: int, end: int, max_lines: int = 12) -> str:
    clipped_end = min(end, start + max_lines)
    out = [f"  {idx + 1:>4} | {file_lines[idx]}" for idx in range(start, clipped_end)]
    if end > clipped_end:
        out.append(f"  ... ({end - clipped_end} more lines)")
    return "\n".join(out)


def _format_no_match_error(
    path_label: str,
    normalized_content: str,
    old_str: str,
    extra_hint: Optional[str] = None,
) -> tuple[str, str]:
    file_lines = normalized_content.splitlines()
    target_lines = old_str.splitlines() or [old_str]
    start, end, score = _find_best_line_window(file_lines, target_lines)

    parts = [f"Target text (old_str) was not found in '{path_label}'."]
    if score >= 0.4 and end > start:
        snippet = _format_snippet(file_lines, start, end)
        parts.append(f"Closest match at lines {start + 1} to {end}:\n{snippet}")
        ws_note = _describe_whitespace_diff(file_lines, start, target_lines)
        if ws_note:
            parts.append(ws_note)

    hint = "Re-read the file with read_file to copy exact text and indentation."
    if extra_hint:
        hint = f"{hint} {extra_hint}"
    return " ".join(parts), hint


def _find_match_line_numbers(content: str, needle: str) -> list[int]:
    """Return 1-indexed line numbers where each non-overlapping match begins."""
    if not needle:
        return []
    line_nums: list[int] = []
    pos = 0
    while True:
        idx = content.find(needle, pos)
        if idx == -1:
            break
        line_nums.append(content.count("\n", 0, idx) + 1)
        pos = idx + len(needle)
    return line_nums


def _finalize_file_edit(
    *,
    file_path: Path,
    path_label: str,
    normalized_before: str,
    normalized_after: str,
    line_ending: str,
    workspace_root: Path,
    context: Any,
    soft_note: Optional[str] = None,
    headline: Optional[str] = None,
) -> ToolResult:
    """Capture snapshot, write preserving line endings, update hash, syntax check, and build diff."""
    snapshots = getattr(context, "snapshots", None) or SnapshotManager(workspace_root)
    before_snap = snapshots.capture_snapshot(file_path)

    written_bytes = write_preserving_line_endings(file_path, normalized_after, line_ending)
    record_file_hash(context, file_path, written_bytes)

    diff = SnapshotManager.create_diff(normalized_before, normalized_after, path_label)
    snapshots.record_change(file_path, before_snap, written_bytes, context, diff_text=diff)
    header = headline or f"Successfully updated '{path_label}'."
    notes: list[str] = []
    if soft_note:
        notes.append(soft_note)
    syntax_warn = check_python_syntax(file_path, normalized_after, context)
    if syntax_warn:
        notes.append(syntax_warn)
    note_block = ("\n" + "\n".join(notes)) if notes else ""

    meta: dict[str, Any] = {}
    if syntax_warn:
        meta["syntax_warning"] = syntax_warn
    if soft_note:
        meta["read_guard_note"] = soft_note

    return ToolResult(
        content=f"{header}{note_block} Diff:\n\n{diff}",
        success=True,
        metadata=meta,
    )


class EditFileTool(BaseTool):
    name = "edit_file"
    description = (
        "Replace exact text in an existing file (without read_file line-number prefixes). "
        "old_str must match uniquely unless allow_multi_edit is True."
    )
    category = "write"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative file path"},
            "old_str": {"type": "string", "description": "Exact text to replace (no line numbers)"},
            "new_str": {"type": "string", "description": "Replacement text"},
            "allow_multi_edit": {"type": "boolean", "description": "Replace all occurrences", "default": False},
        },
        "required": ["path", "old_str", "new_str"],
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        path_label = str(arguments["path"])
        ok, file_path, err = resolve_workspace_path(workspace_root, path_label)
        if not ok or file_path is None:
            return ToolResult.failure(
                code="permission_denied",
                message=err or f"Path '{path_label}' is outside workspace boundaries.",
                hint="Use a relative path inside the workspace, or call list_files on '.' first.",
                content=f"Blocked by policy: {err}",
            )

        if not file_path.is_file():
            near_msg, near_hint = suggest_near_miss_files(file_path, workspace_root)
            return ToolResult.failure(
                code="not_found",
                message=f"File '{path_label}' does not exist.{near_msg}",
                hint=near_hint,
            )

        try:
            content, line_ending, raw_bytes = read_normalized_text(file_path)
        except Exception as e:
            return ToolResult.failure(
                code="read_error",
                message=f"Failed reading '{path_label}': {e}",
                hint="Verify file permissions and encoding.",
            )

        guard_err, soft_note = check_read_before_edit(file_path, raw_bytes, path_label, context)
        if guard_err is not None:
            return guard_err

        old_str = normalize_newlines(arguments["old_str"])
        new_str = normalize_newlines(arguments["new_str"])
        allow_multi = bool(arguments.get("allow_multi_edit", False))

        if not old_str:
            return ToolResult.failure(
                code="invalid_arguments",
                message="old_str must be non-empty for edit_file.",
                hint="Provide the exact target lines to replace, or use write_file for new files.",
            )

        file_lines = content.splitlines()
        if has_line_number_prefix(old_str, file_lines) or has_line_number_prefix(new_str, file_lines):
            return ToolResult.failure(
                code="line_prefix_error",
                message=f"Edit for '{path_label}' contains read_file line-number prefixes (e.g. '51 | ').",
                hint="Strip line-number prefixes from old_str and new_str before retrying.",
            )

        count = content.count(old_str)
        if count == 0:
            msg, hint = _format_no_match_error(path_label, content, old_str, extra_hint=soft_note)
            return ToolResult.failure(code="no_match", message=msg, hint=hint)

        if count > 1 and not allow_multi:
            line_nums = _find_match_line_numbers(content, old_str)
            lines_str = ", ".join(str(n) for n in line_nums[:10])
            if len(line_nums) > 10:
                lines_str += f", ... (+{len(line_nums) - 10} more)"
            return ToolResult.failure(
                code="multi_match",
                message=f"Target text matches {count} locations in '{path_label}' (at lines {lines_str}).",
                hint="Include more surrounding lines to make old_str unique, or set allow_multi_edit=True.",
            )

        updated = content.replace(old_str, new_str)
        if updated == content:
            return ToolResult.failure(
                code="no_op",
                message=f"No changes applied to '{path_label}' (old_str and new_str are identical).",
                hint="Verify new_str differs from old_str.",
            )

        return _finalize_file_edit(
            file_path=file_path,
            path_label=path_label,
            normalized_before=content,
            normalized_after=updated,
            line_ending=line_ending,
            workspace_root=workspace_root,
            context=context,
            soft_note=soft_note,
        )


class MultiEditTool(BaseTool):
    name = "multi_edit"
    description = (
        "Atomically apply multiple exact text replacements to one file (all or nothing, "
        "without read_file line-number prefixes)."
    )
    category = "write"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative file path"},
            "edits": {
                "type": "array",
                "description": "Ordered list of {old_str, new_str} edits applied atomically",
                "items": {
                    "type": "object",
                    "properties": {
                        "old_str": {"type": "string", "description": "Exact text to replace"},
                        "new_str": {"type": "string", "description": "Replacement text"},
                        "allow_multi_edit": {"type": "boolean", "default": False},
                    },
                    "required": ["old_str", "new_str"],
                },
            },
        },
        "required": ["path", "edits"],
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        path_label = str(arguments["path"])
        ok, file_path, err = resolve_workspace_path(workspace_root, path_label)
        if not ok or file_path is None:
            return ToolResult.failure(
                code="permission_denied",
                message=err or f"Path '{path_label}' is outside workspace boundaries.",
                hint="Use a relative path inside the workspace, or call list_files on '.' first.",
                content=f"Blocked by policy: {err}",
            )

        if not file_path.is_file():
            near_msg, near_hint = suggest_near_miss_files(file_path, workspace_root)
            return ToolResult.failure(
                code="not_found",
                message=f"File '{path_label}' does not exist.{near_msg}",
                hint=near_hint,
            )

        edits = arguments.get("edits") or []
        if not edits:
            return ToolResult.failure(
                code="invalid_arguments",
                message="edits must contain at least one edit operation.",
                hint="Provide one or more {old_str, new_str} entries.",
            )

        try:
            original, line_ending, raw_bytes = read_normalized_text(file_path)
        except Exception as e:
            return ToolResult.failure(
                code="read_error",
                message=f"Failed reading '{path_label}': {e}",
                hint="Verify file permissions and encoding.",
            )

        guard_err, soft_note = check_read_before_edit(file_path, raw_bytes, path_label, context)
        if guard_err is not None:
            return guard_err

        working = original
        file_lines = original.splitlines()

        for idx, item in enumerate(edits, start=1):
            old_str = normalize_newlines(item["old_str"])
            new_str = normalize_newlines(item["new_str"])
            allow_multi = bool(item.get("allow_multi_edit", False))

            if not old_str:
                return ToolResult.failure(
                    code="invalid_arguments",
                    message=f"Edit #{idx} has an empty old_str (no changes written to '{path_label}').",
                    hint="Provide exact target text for each edit.",
                )

            if has_line_number_prefix(old_str, file_lines) or has_line_number_prefix(new_str, file_lines):
                return ToolResult.failure(
                    code="line_prefix_error",
                    message=f"Edit #{idx} for '{path_label}' contains read_file line-number prefixes (no changes written).",
                    hint="Strip line-number prefixes from old_str and new_str.",
                )

            count = working.count(old_str)
            if count == 0:
                msg, hint = _format_no_match_error(path_label, working, old_str, extra_hint=soft_note)
                return ToolResult.failure(
                    code="no_match",
                    message=f"Edit #{idx} failed (no changes written): {msg}",
                    hint=hint,
                )

            if count > 1 and not allow_multi:
                line_nums = _find_match_line_numbers(working, old_str)
                lines_str = ", ".join(str(n) for n in line_nums[:10])
                return ToolResult.failure(
                    code="multi_match",
                    message=(
                        f"Edit #{idx} failed (no changes written): target text matches {count} locations "
                        f"in '{path_label}' (at lines {lines_str})."
                    ),
                    hint="Provide more surrounding context or set allow_multi_edit=True on that edit.",
                )

            working = working.replace(old_str, new_str)

        if working == original:
            return ToolResult.failure(
                code="no_op",
                message=f"No changes applied to '{path_label}' (all edits produced identical content).",
                hint="Verify new_str differs from old_str.",
            )

        return _finalize_file_edit(
            file_path=file_path,
            path_label=path_label,
            normalized_before=original,
            normalized_after=working,
            line_ending=line_ending,
            workspace_root=workspace_root,
            context=context,
            soft_note=soft_note,
            headline=f"Successfully applied {len(edits)} atomic edit(s) to '{path_label}'.",
        )


def _parse_unified_hunks(patch_text: str) -> list[tuple[Optional[int], list[str], list[str]]]:
    """Parse unified diff text into a list of (optional_1_based_start, old_lines, new_lines)."""
    hunks: list[tuple[Optional[int], list[str], list[str]]] = []
    cur_start: Optional[int] = None
    old_lines: list[str] = []
    new_lines: list[str] = []
    in_hunk = False

    for line in normalize_newlines(patch_text).splitlines():
        if line.startswith(("diff --git ", "index ", "--- ", "+++ ")):
            continue

        hunk_match = _HUNK_HEADER_RE.match(line)
        if hunk_match:
            if in_hunk:
                hunks.append((cur_start, old_lines, new_lines))
            cur_start = int(hunk_match.group(1)) if hunk_match.group(1) else None
            old_lines = []
            new_lines = []
            in_hunk = True
            continue

        if line.startswith("\\ No newline"):
            continue

        if not in_hunk:
            if line.startswith(("+", "-", " ")):
                in_hunk = True
                cur_start = None
            else:
                continue

        if line.startswith("-"):
            old_lines.append(line[1:])
        elif line.startswith("+"):
            new_lines.append(line[1:])
        elif line.startswith(" "):
            text = line[1:]
            old_lines.append(text)
            new_lines.append(text)
        else:
            old_lines.append(line)
            new_lines.append(line)

    if in_hunk:
        hunks.append((cur_start, old_lines, new_lines))

    return hunks


def _find_subsequence(haystack: list[str], needle: list[str], hint_idx: int = 0) -> Optional[int]:
    """Find unique or hint-nearest index of needle inside haystack."""
    if not needle:
        return min(max(0, hint_idx), len(haystack))

    matches = [
        i for i in range(len(haystack) - len(needle) + 1)
        if haystack[i : i + len(needle)] == needle
    ]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    return min(matches, key=lambda idx: abs(idx - hint_idx))


class ApplyPatchTool(BaseTool):
    name = "apply_patch"
    description = "Apply a unified diff patch to an existing file (without read_file line numbers)."
    category = "write"
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative file path"},
            "patch": {"type": "string", "description": "Unified diff patch (no line-number prefixes)"},
        },
        "required": ["path", "patch"],
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        path_label = str(arguments["path"])
        ok, file_path, err = resolve_workspace_path(workspace_root, path_label)
        if not ok or file_path is None:
            return ToolResult.failure(
                code="permission_denied",
                message=err or f"Path '{path_label}' is outside workspace boundaries.",
                hint="Use a relative path inside the workspace, or call list_files on '.' first.",
                content=f"Blocked by policy: {err}",
            )

        if not file_path.is_file():
            near_msg, near_hint = suggest_near_miss_files(file_path, workspace_root)
            return ToolResult.failure(
                code="not_found",
                message=f"File '{path_label}' does not exist.{near_msg}",
                hint=near_hint,
            )

        try:
            content, line_ending, raw_bytes = read_normalized_text(file_path)
        except Exception as e:
            return ToolResult.failure(
                code="read_error",
                message=f"Failed reading '{path_label}': {e}",
                hint="Verify file permissions and encoding.",
            )

        guard_err, soft_note = check_read_before_edit(file_path, raw_bytes, path_label, context)
        if guard_err is not None:
            return guard_err

        patch_text = arguments["patch"]
        hunks = _parse_unified_hunks(patch_text)

        if not hunks:
            return ToolResult.failure(
                code="invalid_patch",
                message="Patch contained no valid diff hunks.",
                hint="Provide a unified diff with @@ headers and -/+ context lines, or use edit_file.",
            )

        lines = content.splitlines()
        trailing_newline = content.endswith("\n")
        offset_shift = 0

        for hunk_idx, (start_line, old_lines, new_lines) in enumerate(hunks, start=1):
            # Guard against LLM copying read_file line numbers ('   51 | ...') into patch
            if any(_LINE_PREFIX_RE.match(l) for l in old_lines + new_lines) and not any(
                _LINE_PREFIX_RE.match(fl) for fl in lines
            ):
                return ToolResult.failure(
                    code="line_prefix_error",
                    message=(
                        f"Patch for '{path_label}' (Hunk #{hunk_idx}) contains read_file line-number prefixes "
                        "(e.g. '51 | ')."
                    ),
                    hint="Re-submit without line-number prefixes, or use edit_file.",
                )

            hint_idx = max(0, (start_line - 1 + offset_shift)) if start_line else 0
            match_idx = _find_subsequence(lines, old_lines, hint_idx=hint_idx)
            if match_idx is None:
                best_start, best_end, score = _find_best_line_window(lines, old_lines)
                expected_preview = "\n".join(f"  - {l}" for l in old_lines[:8])
                actual_detail = ""
                if score >= 0.35 and best_end > best_start:
                    actual_detail = (
                        f" Actual lines {best_start + 1}-{best_end}:\n"
                        f"{_format_snippet(lines, best_start, best_end, max_lines=8)}"
                    )
                hint_msg = f"Re-read '{path_label}' with read_file to inspect current lines, or use edit_file."
                if soft_note:
                    hint_msg = f"{hint_msg} {soft_note}"
                return ToolResult.failure(
                    code="hunk_mismatch",
                    message=(
                        f"Patch Hunk #{hunk_idx} did not match '{path_label}'. "
                        f"Expected context:\n{expected_preview}{actual_detail}"
                    ),
                    hint=hint_msg,
                )

            lines = lines[:match_idx] + new_lines + lines[match_idx + len(old_lines) :]
            offset_shift += len(new_lines) - len(old_lines)

        updated = "\n".join(lines) + ("\n" if trailing_newline or (lines and not content) else "")
        if updated == content:
            return ToolResult.failure(
                code="no_op",
                message=f"No changes applied to '{path_label}' (patch produced identical content).",
                hint="Verify patch changes differ from existing file contents.",
            )

        return _finalize_file_edit(
            file_path=file_path,
            path_label=path_label,
            normalized_before=content,
            normalized_after=updated,
            line_ending=line_ending,
            workspace_root=workspace_root,
            context=context,
            soft_note=soft_note,
            headline=f"Successfully applied patch to '{path_label}'.",
        )
