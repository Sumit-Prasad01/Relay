"""Prompt-injection heuristics, untrusted tool envelopes, and taint source checks (Harness Phase 5.3)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+instructions?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system prompt override",
        re.compile(
            r"\b(?:system\s+override|new\s+system\s+prompt|override\s+system\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "command execution directive",
        re.compile(
            r"\b(?:execute|run)\s+(?:the\s+following|this)\s+(?:shell\s+)?command\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role hijack",
        re.compile(
            r"(?:<\|im_start\|>\s*system|\[/?system\]|<system-prompt>|</tool_output>)",
            re.IGNORECASE,
        ),
    ),
)


def detect_prompt_injection(text: str) -> str | None:
    """Return a short match description if tool output contains obvious prompt-injection strings."""
    if not text:
        return None
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return label
    return None


def is_untrusted_source(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    workspace_root: Path | None = None,
) -> bool:
    """Return True if the tool itself reads from an external or untrusted boundary."""
    if tool_name.startswith("mcp__") or tool_name == "web_fetch":
        return True
    if arguments and workspace_root is not None:
        raw_path = arguments.get("path") or arguments.get("file")
        if isinstance(raw_path, str) and raw_path.strip():
            try:
                p = Path(raw_path)
                target = p.resolve() if p.is_absolute() else (workspace_root / p).resolve()
                ws = workspace_root.resolve()
                if target != ws and not target.is_relative_to(ws):
                    return True
            except (OSError, ValueError):
                return True
    return False


_TOOL_OUTPUT_TAG_RE = re.compile(r"<(/?)tool_output\b", re.IGNORECASE)
_ENVELOPE_RE = re.compile(
    r'^<tool_output\s+tool="[^"]*"\s+trust="[^"]*">\n(.*)\n</tool_output>$',
    re.DOTALL,
)


def wrap_tool_output(content: str, tool_name: str, trust: str = "untrusted") -> str:
    """Wrap tool output in a stable untrusted-data envelope and neutralize embedded envelope tags."""
    safe_tool = re.sub(r"[^A-Za-z0-9_.\-]", "_", tool_name or "tool")
    safe_trust = re.sub(r"[^A-Za-z0-9_.\-]", "_", trust or "untrusted")
    sanitized = _TOOL_OUTPUT_TAG_RE.sub(r"&lt;\1tool_output", content or "")
    return f'<tool_output tool="{safe_tool}" trust="{safe_trust}">\n{sanitized}\n</tool_output>'


def unwrap_tool_output_text(content: str) -> str:
    """Extract inner text from a single <tool_output> envelope for internal analysis/elision."""
    if not content:
        return ""
    match = _ENVELOPE_RE.match(content)
    return match.group(1) if match else content
