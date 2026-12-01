"""Pure model-facing history elision pipeline (Token Plan Phase 3).

Shrinks stale tool results and executed write_file payloads in the model-facing
view without mutating AgentState.messages or SQLite persistence.

Cache stability:
Elision operates in batches of ``elide_batch_size`` over the region older than
``keep_recent_messages``. Between batch boundaries, the already-elided prefix
stays byte-identical across iterations so provider prompt caching remains intact.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Dict, List, Optional, Set, Tuple

from Relay.config.schemas import ElisionConfig
from Relay.providers.base import ModelMessage, ToolCall
from Relay.security.injection import unwrap_tool_output_text

_STUB_PREFIXES = (
    "[stale:",
    "[superseded by later identical read]",
    "[denied:",
)
_RETRIEVED_BLOCK_RE = re.compile(r"<retrieved-context>.*?</retrieved-context>", re.DOTALL)


def _normalize_path(path_str: str) -> str:
    clean = path_str.strip().replace("\\", "/")
    while clean.startswith("./"):
        clean = clean[2:]
    return str(PurePosixPath(clean)).lower()


def _is_elision_stub(text: str) -> bool:
    if not text:
        return False
    if text.startswith(_STUB_PREFIXES):
        return True
    return " chars elided | " in text and text.startswith("[") and text.endswith("Re-run if needed.]")


@dataclass
class ElisionState:
    """Optional runtime metadata to improve elision classification accuracy."""

    modified_paths: Dict[str, List[int]] = field(default_factory=dict)
    failed_call_ids: Set[str] = field(default_factory=set)
    denied_call_ids: Set[str] = field(default_factory=set)
    instructed_call_ids: Set[str] = field(default_factory=set)
    invalid_call_ids: Set[str] = field(default_factory=set)


@dataclass
class ElisionResult:
    """Result returned by build_model_view_with_stats."""

    messages: List[ModelMessage]
    elided_count: int = 0


def _classify_tool_outcome(
    call_id: str,
    content: str,
    state: ElisionState,
) -> str:
    """Classify a tool message outcome as succeeded, failed, denied, instructed, or invalid."""
    inner = unwrap_tool_output_text(content)
    if call_id in state.instructed_call_ids or (
        inner.startswith("User declined ") and "explicit instructions to follow instead:" in inner
    ):
        return "instructed"
    if (
        call_id in state.denied_call_ids
        or inner.startswith("User rejected this tool execution.")
        or inner.startswith("Blocked by policy:")
        or inner.startswith("[denied:")
    ):
        return "denied"
    if (
        call_id in state.invalid_call_ids
        or inner.startswith("Invalid tool arguments for ")
        or inner.startswith("Error: Unknown tool ")
    ):
        return "invalid"
    if (
        call_id in state.failed_call_ids
        or inner.startswith("Error:")
        or inner.startswith("No changes applied")
        or inner.startswith("Skipped repeated call")
    ):
        return "failed"
    return "succeeded"


def _extract_arg_label(tc: Optional[ToolCall]) -> str:
    if tc is None:
        return ""
    args = tc.parsed_arguments()
    for key in ("path", "query", "command", "name"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            short = val.strip().splitlines()[0][:60]
            return f" {key}={short!r}"
    return ""


def _first_line_preview(text: str, max_len: int = 80) -> str:
    for line in unwrap_tool_output_text(text).splitlines():
        s = line.strip()
        if s:
            return s[:max_len] + ("..." if len(s) > max_len else "")
    return "(empty)"


def build_model_view_with_stats(
    messages: List[ModelMessage],
    state: Optional[ElisionState] = None,
    cfg: Optional[ElisionConfig] = None,
    *,
    force_pass: bool = False,
) -> ElisionResult:
    """Return a non-mutating, cache-stable elided copy of conversation history plus count."""
    config = cfg or ElisionConfig()
    elision_state = state or ElisionState()

    if not messages:
        return ElisionResult(messages=[], elided_count=0)

    cloned = [m.model_copy(deep=True) for m in messages]
    if not config.enabled:
        return ElisionResult(messages=cloned, elided_count=0)

    # Preserve leading system message(s) untouched
    sys_prefix: List[ModelMessage] = []
    body = cloned
    while body and body[0].role == "system":
        sys_prefix.append(body[0])
        body = body[1:]

    older_len_initial = max(0, len(body) - config.keep_recent_messages)
    if older_len_initial == 0:
        return ElisionResult(messages=sys_prefix + body, elided_count=0)

    # Index all tool calls and tool result messages across the full conversation body
    call_by_id: Dict[str, Tuple[int, ToolCall]] = {}
    tool_msg_by_call_id: Dict[str, Tuple[int, ModelMessage]] = {}
    for idx, msg in enumerate(body):
        if msg.role == "assistant" and msg.tool_calls:
            for tc in msg.tool_calls:
                if tc.id:
                    call_by_id[tc.id] = (idx, tc)
        elif msg.role == "tool" and msg.tool_call_id:
            tool_msg_by_call_id[msg.tool_call_id] = (idx, msg)

    outcomes: Dict[str, str] = {}
    has_later_valid_turn_after: int = -1
    for call_id, (tool_idx, tool_msg) in tool_msg_by_call_id.items():
        outcome = _classify_tool_outcome(call_id, tool_msg.content, elision_state)
        outcomes[call_id] = outcome
        if call_id in call_by_id and outcome == "succeeded":
            has_later_valid_turn_after = max(has_later_valid_turn_after, tool_idx)

    for idx, msg in enumerate(body):
        if msg.role == "assistant" and not msg.tool_calls and msg.content.strip():
            has_later_valid_turn_after = max(has_later_valid_turn_after, idx)

    elided_count = 0

    # Rule 5: Drop failed self-correction exchanges older than keep_recent_messages atomically
    # BEFORE computing the batch cutoff so len(body) stays invariant on repeated passes (idempotency).
    drop_indices: Set[int] = set()
    for idx in range(older_len_initial):
        msg = body[idx]
        if msg.role != "assistant" or not msg.tool_calls:
            continue
        if msg.content.strip():
            continue
        if has_later_valid_turn_after <= idx:
            continue

        paired_tool_indices: List[int] = []
        all_invalid = True
        for tc in msg.tool_calls:
            t_pair = tool_msg_by_call_id.get(tc.id)
            if t_pair is None or t_pair[0] >= older_len_initial:
                all_invalid = False
                break
            t_idx, _ = t_pair
            if outcomes.get(tc.id) != "invalid":
                all_invalid = False
                break
            paired_tool_indices.append(t_idx)

        if all_invalid and paired_tool_indices:
            prev_idx = idx - 1
            while prev_idx >= 0 and prev_idx in drop_indices:
                prev_idx -= 1
            if prev_idx >= 0 and body[prev_idx].role == "assistant" and not body[prev_idx].tool_calls:
                continue
            drop_indices.add(idx)
            drop_indices.update(paired_tool_indices)
            elided_count += 1

    if drop_indices:
        body = [m for i, m in enumerate(body) if i not in drop_indices]

    older_len = max(0, len(body) - config.keep_recent_messages)
    if older_len == 0:
        return ElisionResult(messages=sys_prefix + body, elided_count=elided_count)

    raw_cutoff = older_len if force_pass else (older_len // config.elide_batch_size) * config.elide_batch_size
    if raw_cutoff <= 0:
        return ElisionResult(messages=sys_prefix + body, elided_count=elided_count)

    # Align cutoff backwards so an assistant(tool_calls) and all its tool results stay together
    cutoff = min(raw_cutoff, len(body))
    while cutoff > 0 and cutoff < len(body) and body[cutoff].role == "tool":
        cutoff -= 1
    if cutoff <= 0:
        return ElisionResult(messages=sys_prefix + body, elided_count=elided_count)

    # Re-index after optional Rule 5 drops so latest_mod_idx / latest_read_idx reflect final positions
    call_by_id = {}
    tool_msg_by_call_id = {}
    latest_mod_idx: Dict[str, int] = {}
    latest_read_idx: Dict[Tuple[str, Any, Any], int] = {}

    for norm_p, indices in elision_state.modified_paths.items():
        if indices:
            latest_mod_idx[_normalize_path(norm_p)] = max(indices)

    for idx, msg in enumerate(body):
        if msg.role == "assistant" and msg.tool_calls:
            for tc in msg.tool_calls:
                if tc.id:
                    call_by_id[tc.id] = (idx, tc)
        elif msg.role == "tool" and msg.tool_call_id:
            tool_msg_by_call_id[msg.tool_call_id] = (idx, msg)

    outcomes = {}
    for call_id, (tool_idx, tool_msg) in tool_msg_by_call_id.items():
        outcome = _classify_tool_outcome(call_id, tool_msg.content, elision_state)
        outcomes[call_id] = outcome
        pair = call_by_id.get(call_id)
        if pair is not None and outcome == "succeeded":
            _, tc = pair
            args = tc.parsed_arguments()
            path_val = args.get("path")
            if tc.name in ("write_file", "edit_file", "multi_edit", "apply_patch") and isinstance(path_val, str) and path_val.strip():
                norm = _normalize_path(path_val)
                latest_mod_idx[norm] = max(latest_mod_idx.get(norm, -1), tool_idx)
            elif tc.name == "read_file" and isinstance(path_val, str) and path_val.strip():
                norm = _normalize_path(path_val)
                read_key = (norm, args.get("offset", 1), args.get("limit"))
                latest_read_idx[read_key] = max(latest_read_idx.get(read_key, -1), tool_idx)

    # Rule 1: Executed write_file arguments inside body[:cutoff]
    for idx in range(cutoff):
        msg = body[idx]
        if msg.role != "assistant" or not msg.tool_calls:
            continue
        for tc in msg.tool_calls:
            if tc.name != "write_file":
                continue
            outcome = outcomes.get(tc.id)
            if outcome != "succeeded":
                continue
            try:
                args = json.loads(tc.arguments)
            except Exception:
                continue
            if not isinstance(args, dict):
                continue
            file_body = args.get("content")
            if not isinstance(file_body, str) or file_body.startswith("[file body elided:"):
                continue
            line_count = len(file_body.splitlines()) if file_body else 0
            digest = hashlib.sha256(file_body.encode("utf-8", errors="replace")).hexdigest()[:12]
            args["content"] = f"[file body elided: {line_count} lines, sha256={digest}. Use read_file to view.]"
            tc.arguments = json.dumps(args, sort_keys=True)
            elided_count += 1

    # Rules 2, 3, 4, 6 on tool results and stale retrieved-context blocks inside body[:cutoff]
    for idx in range(cutoff):
        msg = body[idx]
        if msg.role == "user" and "<retrieved-context>" in msg.content:
            def _stub_ret(match: re.Match[str]) -> str:
                return f"[retrieved-context -> {len(match.group(0)):,} chars elided. Use search_code/read_file if needed.]"
            updated_user = _RETRIEVED_BLOCK_RE.sub(_stub_ret, msg.content)
            if updated_user != msg.content:
                msg.content = updated_user
                elided_count += 1
            continue
        if msg.role != "tool":
            continue

        call_id = msg.tool_call_id or ""
        outcome = outcomes.get(call_id, _classify_tool_outcome(call_id, msg.content, elision_state))
        pair = call_by_id.get(call_id)
        tc = pair[1] if pair else None
        tool_name = tc.name if tc else "tool"

        # Rule 6: Never elide user guidance; keep rejected calls concise
        if outcome == "instructed":
            continue
        if outcome == "denied":
            if len(msg.content) > config.elide_min_chars and not msg.content.startswith("[denied:"):
                msg.content = f"[denied: {tool_name} rejected — {_first_line_preview(msg.content, 120)}]"
                elided_count += 1
            continue

        if _is_elision_stub(msg.content):
            continue

        # Rule 2 & 3 for read_file
        if tc is not None and tc.name == "read_file" and outcome == "succeeded":
            args = tc.parsed_arguments()
            raw_path = args.get("path")
            if isinstance(raw_path, str) and raw_path.strip():
                norm = _normalize_path(raw_path)
                if latest_mod_idx.get(norm, -1) > idx:
                    msg.content = f"[stale: {raw_path} was modified after this read. Re-read if needed.]"
                    elided_count += 1
                    continue
                read_key = (norm, args.get("offset", 1), args.get("limit"))
                if latest_read_idx.get(read_key, -1) > idx:
                    msg.content = "[superseded by later identical read]"
                    elided_count += 1
                    continue

        # Rule 4: Bulky old tool results
        if len(msg.content) > config.elide_min_chars:
            arg_label = _extract_arg_label(tc)
            preview = _first_line_preview(msg.content)
            msg.content = (
                f"[{tool_name}{arg_label} -> {len(msg.content):,} chars elided | "
                f"{preview}. Re-run if needed.]"
            )
            elided_count += 1

    return ElisionResult(messages=sys_prefix + body, elided_count=elided_count)


def build_model_view(
    messages: List[ModelMessage],
    state: Optional[ElisionState] = None,
    cfg: Optional[ElisionConfig] = None,
    *,
    force_pass: bool = False,
) -> List[ModelMessage]:
    """Pure function returning a non-mutating elided model-facing message list."""
    return build_model_view_with_stats(
        messages,
        state=state,
        cfg=cfg,
        force_pass=force_pass,
    ).messages
