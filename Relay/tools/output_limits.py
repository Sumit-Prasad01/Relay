"""Shared tool output truncation and test-output reduction utilities (Token Plan Phase 2)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, List, Set

from Relay.config.schemas import ToolLimitsConfig


def get_tool_limits(context: Any) -> ToolLimitsConfig:
    """Resolve ToolLimitsConfig from execution context with safe defaults."""
    limits = getattr(context, "tool_limits", None)
    if isinstance(limits, ToolLimitsConfig):
        return limits
    return ToolLimitsConfig()

_ERROR_LINE_RE = re.compile(r"\b(error|fail(?:ed|ure)?|traceback|exception|assert(?:ionerror)?)\b", re.IGNORECASE)
_TEST_CMD_RE = re.compile(
    r"(?:^|[\s;|&])(?:pytest|py\.test|python\s+-m\s+pytest|python\s+-m\s+unittest|npm\s+test|cargo\s+test|go\s+test)\b",
    re.IGNORECASE,
)


@dataclass
class TruncationResult:
    """Result of truncating a tool output string."""

    text: str
    truncated: bool
    omitted_lines: int
    omitted_chars: int


def cap_line_width(text: str, max_width: int = 400) -> str:
    """Cap individual line lengths while preserving line breaks."""
    if not text or max_width <= 0:
        return text

    out_lines: List[str] = []
    changed = False
    for line in text.splitlines():
        if len(line) > max_width:
            changed = True
            omitted = len(line) - max_width
            out_lines.append(f"{line[:max_width]} ... [+{omitted} chars]")
        else:
            out_lines.append(line)

    if not changed:
        return text
    trailing = "\n" if text.endswith("\n") else ""
    return "\n".join(out_lines) + trailing


def truncate_middle(text: str, max_chars: int, head_ratio: float = 0.6) -> TruncationResult:
    """Truncate text in the middle when it exceeds max_chars."""
    if not text or max_chars <= 0 or len(text) <= max_chars:
        return TruncationResult(text=text, truncated=False, omitted_lines=0, omitted_chars=0)

    ratio = min(max(head_ratio, 0.1), 0.9)
    # Reserve space for marker
    budget = max(80, max_chars - 120)
    head_len = int(budget * ratio)
    tail_len = max(0, budget - head_len)

    head = text[:head_len].rstrip()
    tail = text[-tail_len:].lstrip() if tail_len > 0 else ""
    middle = text[len(head): len(text) - len(tail)]
    omitted_chars = max(0, len(middle))
    omitted_lines = middle.count("\n")

    marker = (
        f"\n... [{omitted_lines:,} lines / {omitted_chars:,} chars omitted. "
        "Full output stored; narrow the command or use read_file with offset/limit] ...\n"
    )
    combined = f"{head}{marker}{tail}".strip()
    return TruncationResult(
        text=combined,
        truncated=True,
        omitted_lines=omitted_lines,
        omitted_chars=omitted_chars,
    )


def truncate_lines(
    text: str,
    max_lines: int,
    head: int,
    tail: int,
    preserve_error_lines: bool = False,
) -> TruncationResult:
    """Keep head + tail lines (and optional error-matching middle lines) when exceeding max_lines."""
    if not text or max_lines <= 0:
        return TruncationResult(text=text, truncated=False, omitted_lines=0, omitted_chars=0)

    lines = text.splitlines()
    if len(lines) <= max_lines:
        return TruncationResult(text=text, truncated=False, omitted_lines=0, omitted_chars=0)

    head_count = max(1, min(head, len(lines)))
    tail_count = max(0, min(tail, len(lines) - head_count))
    middle_start = head_count
    middle_end = len(lines) - tail_count

    kept_middle: List[str] = []
    if preserve_error_lines and middle_end > middle_start:
        seen_idx: Set[int] = set()
        for idx in range(middle_start, middle_end):
            if _ERROR_LINE_RE.search(lines[idx]):
                for ctx_idx in range(max(middle_start, idx - 1), min(middle_end, idx + 2)):
                    seen_idx.add(ctx_idx)
        for idx in sorted(seen_idx)[:40]:
            kept_middle.append(lines[idx])

    omitted_lines = max(0, (middle_end - middle_start) - len(kept_middle))
    omitted_chars = sum(len(lines[i]) + 1 for i in range(middle_start, middle_end)) - sum(
        len(l) + 1 for l in kept_middle
    )
    omitted_chars = max(0, omitted_chars)

    marker = (
        f"... [{omitted_lines:,} lines omitted. "
        "Full output stored; narrow the command or use read_file with offset/limit] ..."
    )

    parts: List[str] = []
    parts.extend(lines[:head_count])
    if kept_middle:
        parts.append(marker)
        parts.extend(kept_middle)
        parts.append("... [remaining output omitted] ...")
    else:
        parts.append(marker)
    if tail_count > 0:
        parts.extend(lines[-tail_count:])

    return TruncationResult(
        text="\n".join(parts),
        truncated=True,
        omitted_lines=omitted_lines,
        omitted_chars=omitted_chars,
    )


def looks_like_test_command(command: str) -> bool:
    """Return True when a shell command invokes a standard test runner."""
    return bool(command and _TEST_CMD_RE.search(command))


def _reduce_pytest_output(text: str, max_chars: int, line_max_width: int) -> TruncationResult:
    """Extract pytest FAILURES/ERRORS (bounded per failure), short summary, and final status line."""
    lines = text.splitlines()
    total_lines = len(lines)

    # Identify key pytest section headers
    kept_sections: List[str] = []
    idx = 0
    found_structured_section = False

    while idx < len(lines):
        line = lines[idx]
        if re.match(r"^=+\s*(FAILURES|ERRORS)\s*=+$", line.strip()):
            found_structured_section = True
            kept_sections.append(line)
            idx += 1
            failure_lines: List[str] = []
            while idx < len(lines) and not re.match(r"^=+\s*(short test summary info|.*(?:failed|passed|error).*)\s*=+$", lines[idx].strip(), re.IGNORECASE):
                cur = lines[idx]
                if re.match(r"^_+\s+.+\s+_+$", cur.strip()):
                    if failure_lines:
                        kept_sections.extend(_cap_failure_block(failure_lines, max_lines=60))
                        failure_lines = []
                failure_lines.append(cur)
                idx += 1
            if failure_lines:
                kept_sections.extend(_cap_failure_block(failure_lines, max_lines=60))
            continue

        if re.match(r"^=+\s*short test summary info\s*=+$", line.strip(), re.IGNORECASE):
            found_structured_section = True
            kept_sections.append(line)
            idx += 1
            summary_count = 0
            while idx < len(lines) and not re.match(r"^=+\s*.+\s*=+$", lines[idx].strip()):
                if summary_count < 60:
                    kept_sections.append(lines[idx])
                elif summary_count == 60:
                    kept_sections.append("... [additional short test summary lines omitted] ...")
                summary_count += 1
                idx += 1
            continue

        if re.match(r"^=+\s*.*\b(?:passed|failed|error|errors|skipped|xfailed|warnings)\b.*=+$", line.strip(), re.IGNORECASE):
            found_structured_section = True
            kept_sections.append(line)

        idx += 1

    if not found_structured_section:
        return _reduce_generic_test_output(text, max_chars=max_chars, line_max_width=line_max_width)

    reduced = cap_line_width("\n".join(kept_sections), max_width=line_max_width)
    omitted_lines = max(0, total_lines - len(reduced.splitlines()))
    omitted_chars = max(0, len(text) - len(reduced))

    if len(reduced) > max_chars:
        mid = truncate_middle(reduced, max_chars=max_chars)
        return TruncationResult(
            text=mid.text,
            truncated=True,
            omitted_lines=max(omitted_lines, mid.omitted_lines),
            omitted_chars=max(omitted_chars, mid.omitted_chars),
        )

    if omitted_lines > 0 or omitted_chars > 0:
        header = f"[Test output reduced: {omitted_lines:,} verbose/passing lines omitted. Full output stored.]\n"
        return TruncationResult(
            text=header + reduced,
            truncated=True,
            omitted_lines=omitted_lines,
            omitted_chars=omitted_chars,
        )

    return TruncationResult(text=reduced, truncated=False, omitted_lines=0, omitted_chars=0)


def _cap_failure_block(block: List[str], max_lines: int = 60) -> List[str]:
    if len(block) <= max_lines:
        return block
    head = block[: max_lines - 10]
    tail = block[-10:]
    omitted = len(block) - len(head) - len(tail)
    return [*head, f"... [{omitted} failure trace lines omitted] ...", *tail]


def _reduce_generic_test_output(text: str, max_chars: int, line_max_width: int) -> TruncationResult:
    """Keep error/traceback lines with 2 lines of context plus the last 80 lines."""
    lines = text.splitlines()
    if len(lines) <= 80 and len(text) <= max_chars:
        capped = cap_line_width(text, max_width=line_max_width)
        return TruncationResult(
            text=capped,
            truncated=capped != text,
            omitted_lines=0,
            omitted_chars=max(0, len(text) - len(capped)),
        )

    keep_indices: Set[int] = set()
    tail_start = max(0, len(lines) - 80)
    for i in range(tail_start, len(lines)):
        keep_indices.add(i)

    for idx, line in enumerate(lines):
        if _ERROR_LINE_RE.search(line):
            for ctx_i in range(max(0, idx - 2), min(len(lines), idx + 3)):
                keep_indices.add(ctx_i)

    ordered = sorted(keep_indices)
    out_lines: List[str] = []
    prev_idx = -1
    for idx in ordered:
        if prev_idx != -1 and idx > prev_idx + 1:
            gap = idx - prev_idx - 1
            out_lines.append(f"... [{gap:,} lines omitted] ...")
        out_lines.append(lines[idx])
        prev_idx = idx

    reduced = cap_line_width("\n".join(out_lines), max_width=line_max_width)
    omitted_lines = max(0, len(lines) - len(ordered))
    omitted_chars = max(0, len(text) - len(reduced))

    if len(reduced) > max_chars:
        mid = truncate_middle(reduced, max_chars=max_chars)
        return TruncationResult(
            text=mid.text,
            truncated=True,
            omitted_lines=max(omitted_lines, mid.omitted_lines),
            omitted_chars=max(omitted_chars, mid.omitted_chars),
        )

    return TruncationResult(
        text=reduced,
        truncated=omitted_lines > 0 or omitted_chars > 0,
        omitted_lines=omitted_lines,
        omitted_chars=omitted_chars,
    )


def reduce_test_output(
    text: str,
    max_chars: int = 15_000,
    line_max_width: int = 400,
) -> TruncationResult:
    """Reduce verbose test output while preserving failure diagnostics and summary."""
    if not text:
        return TruncationResult(text=text, truncated=False, omitted_lines=0, omitted_chars=0)

    if len(text) <= max_chars and text.count("\n") <= 120:
        capped = cap_line_width(text, max_width=line_max_width)
        return TruncationResult(
            text=capped,
            truncated=capped != text,
            omitted_lines=0,
            omitted_chars=max(0, len(text) - len(capped)),
        )

    is_pytest = (
        "short test summary info" in text.lower()
        or "=== failures ===" in text.lower()
        or "=== errors ===" in text.lower()
        or bool(re.search(r"^=+\s*\d+\s+(?:passed|failed|error)", text, re.MULTILINE | re.IGNORECASE))
    )
    if is_pytest:
        return _reduce_pytest_output(text, max_chars=max_chars, line_max_width=line_max_width)
    return _reduce_generic_test_output(text, max_chars=max_chars, line_max_width=line_max_width)
