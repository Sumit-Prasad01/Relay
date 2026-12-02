"""Conservative single-pass JSON argument repair for weak/local models (Harness Phase 7.3)."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

_FENCE_STRIP_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _escape_raw_controls_in_strings(text: str) -> Tuple[str, bool]:
    """Escape raw newline/carriage-return/tab bytes appearing inside JSON string literals."""
    out: List[str] = []
    in_string = False
    escaped = False
    changed = False

    for ch in text:
        if in_string:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                out.append(ch)
                in_string = False
            elif ch == "\n":
                out.append("\\n")
                changed = True
            elif ch == "\r":
                out.append("\\r")
                changed = True
            elif ch == "\t":
                out.append("\\t")
                changed = True
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_string = True
            out.append(ch)

    return "".join(out), changed


def _strip_trailing_commas(text: str) -> Tuple[str, bool]:
    """Remove trailing commas before '}' or ']' outside JSON strings."""
    out: List[str] = []
    in_string = False
    escaped = False
    changed = False
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == ",":
            j = i + 1
            while j < n and text[j] in (" ", "\t", "\r", "\n"):
                j += 1
            if j < n and text[j] in ("}", "]"):
                changed = True
                i += 1
                continue

        out.append(ch)
        i += 1

    return "".join(out), changed


def _close_unmatched_brackets(text: str) -> Tuple[str, bool]:
    """Close unmatched '{' or '[' at EOF only when no string literal is left open."""
    stack: List[str] = []
    in_string = False
    escaped = False

    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in ("}", "]"):
            if stack and stack[-1] == ch:
                stack.pop()
            else:
                return text, False

    if in_string or not stack:
        return text, False

    return text + "".join(reversed(stack)), True


def conservative_repair_json_arguments(raw: str) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Attempt one conservative non-semantic repair on malformed JSON tool-call arguments.

    Repairs only:
    1. Outer markdown code fences
    2. Raw unescaped newlines/tabs inside closed JSON string literals
    3. Trailing commas before '}' or ']'
    4. Unmatched trailing '{'/'[' structural brackets (never closing unterminated strings)

    Returns `(parsed_dict, applied_steps)` or `(None, [])` if uncertain or unrepairable.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None, []

    try:
        already = json.loads(raw)
        if isinstance(already, dict):
            return already, []
        return None, []
    except Exception:
        pass

    candidate = raw.strip()
    steps: List[str] = []

    fence_match = _FENCE_STRIP_RE.match(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()
        steps.append("strip_code_fence")

    candidate, escaped_ctrl = _escape_raw_controls_in_strings(candidate)
    if escaped_ctrl:
        steps.append("escape_raw_newlines")

    candidate, removed_comma = _strip_trailing_commas(candidate)
    if removed_comma:
        steps.append("remove_trailing_comma")

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed, steps
        return None, []
    except Exception:
        pass

    candidate_closed, closed_brackets = _close_unmatched_brackets(candidate)
    if closed_brackets:
        steps.append("close_unmatched_brackets")
        try:
            parsed = json.loads(candidate_closed)
            if isinstance(parsed, dict):
                return parsed, steps
        except Exception:
            pass

    return None, []
