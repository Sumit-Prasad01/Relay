"""Autonomous context compaction and non-LLM fallback logic (Token Plan Phase 6, Section 7.2)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from Relay.config.schemas import CompactionConfig, ElisionConfig
from Relay.context.elision import build_model_view_with_stats
from Relay.context.tokenizer import TokenEstimator
from Relay.providers.base import LLMProvider, ModelMessage, ModelRequest

HANDOFF_TEMPLATE = """<summary>
## Goal
{goal}

## What Happened
{what_happened}

## Files Modified
{files}

## Current State
{state}

## Next Step
{next_step}
</summary>"""

_SUMMARY_BLOCK_RE = re.compile(r"<summary>\s*(.*?)\s*</summary>", re.DOTALL | re.IGNORECASE)

COMPACTOR_SYSTEM_PROMPT = (
    "You are a technical conversation compactor. Summarize the provided middle conversation segment "
    "into a concise, factual markdown block using exact headings:\n"
    "## Goal\n## What Happened\n## Files Modified\n## Current State\n## Next Step\n"
    "If a previous summary is provided, fold and update its facts into your new summary without repeating or nesting <summary> tags. "
    "Preserve exact file paths, symbol names, error messages, and architectural decisions. "
    "Wrap the entire response in <summary>...</summary>."
)


@dataclass
class CompactionResult:
    """Result returned from ContextCompactor operations."""

    messages: List[ModelMessage]
    summary_text: str
    first_user_goal: str
    kept_recent_count: int
    mode: Literal["llm", "deterministic", "fallback", "noop"]
    error: Optional[str] = None


def _strip_summary_wrappers(text: str) -> str:
    """Remove <summary> wrapper tags from a summary body so summaries never nest."""
    cleaned = _SUMMARY_BLOCK_RE.sub(lambda m: m.group(1).strip(), text or "")
    return cleaned.strip()


def _extract_goal_and_prior_summary(messages: Sequence[ModelMessage]) -> Tuple[str, Optional[str]]:
    """Extract the original first user goal and the latest prior summary (if already compacted)."""
    prior_summary: Optional[str] = None
    first_goal: Optional[str] = None

    for msg in messages:
        if msg.role != "user" or not msg.content:
            continue
        match = _SUMMARY_BLOCK_RE.search(msg.content)
        if match:
            prior_summary = _strip_summary_wrappers(match.group(1))
            # Recover embedded Goal section if we haven't seen a raw first user message
            if first_goal is None:
                goal_match = re.search(
                    r"##\s*Goal\s*\n(.*?)(?:\n##\s|\Z)",
                    prior_summary,
                    re.DOTALL | re.IGNORECASE,
                )
                if goal_match and goal_match.group(1).strip():
                    first_goal = goal_match.group(1).strip()
        elif first_goal is None:
            first_goal = msg.content.strip()

    return (first_goal or "User requested coding task."), prior_summary


def _format_todo_state(todos: Optional[List[Dict[str, str]]]) -> Tuple[str, str]:
    if not todos:
        return (
            "Work completed up to compaction boundary.",
            "Continue with active user request.",
        )
    todo_lines = [
        f"- [{t.get('status', 'pending')}] ({t.get('id', '?')}) {t.get('content', '')}"
        for t in todos
    ]
    open_todos = [t for t in todos if t.get("status") != "completed"]
    next_step = (
        f"Continue with open todo item: {open_todos[0].get('content', '')}"
        if open_todos
        else "All todo items completed; verify and wrap up."
    )
    return ("Current Todo Checklist:\n" + "\n".join(todo_lines), next_step)


def _find_safe_cut(body: Sequence[ModelMessage], keep_recent: int, cut_index: Optional[int] = None) -> int:
    """Compute a cut index into non-system `body` that never splits assistant(tool_calls) and tool results."""
    n = len(body)
    if n == 0:
        return 0
    if cut_index is not None:
        cut = max(0, min(cut_index, n))
        while cut < n and body[cut].role == "tool":
            cut += 1
        return cut

    if n <= keep_recent:
        return 0

    cut = max(1, n - keep_recent)
    # If cut lands on tool responses, pull cut back to the paired assistant(tool_calls) so both stay in recent.
    if cut < n and body[cut].role == "tool":
        back = cut
        while back > 0 and body[back].role == "tool":
            back -= 1
        if back > 0 and body[back].role == "assistant" and body[back].tool_calls:
            cut = back
        else:
            # Fallback: advance past orphaned tool messages so recent starts cleanly.
            while cut < n and body[cut].role == "tool":
                cut += 1
    return cut


def _format_summary_for_middle(
    older_messages: Sequence[ModelMessage],
    goal: str,
    prior_summary: Optional[str],
    todos: Optional[List[Dict[str, str]]] = None,
    changed_files: Optional[List[str]] = None,
) -> str:
    """Build deterministic structured summary folding any prior summary."""
    middle_turns = [
        m
        for m in older_messages
        if not (m.role == "user" and _SUMMARY_BLOCK_RE.search(m.content or ""))
    ]
    tool_names: List[str] = []
    for m in middle_turns:
        if m.role == "assistant" and m.tool_calls:
            for tc in m.tool_calls:
                if tc.name not in tool_names:
                    tool_names.append(tc.name)

    what_parts: List[str] = []
    if prior_summary:
        prior_what = re.search(
            r"##\s*What(?:\s+Happened)?\s*\n(.*?)(?:\n##\s|\Z)",
            prior_summary,
            re.DOTALL | re.IGNORECASE,
        )
        if prior_what and prior_what.group(1).strip():
            what_parts.append(prior_what.group(1).strip())
    tools_desc = f" using tools ({', '.join(tool_names[:8])})" if tool_names else ""
    what_parts.append(f"Processed {len(middle_turns)} message(s){tools_desc}.")
    what_happened = " ".join(what_parts).strip()

    if changed_files:
        files_text = ", ".join(changed_files)
    elif prior_summary:
        prior_files = re.search(
            r"##\s*Files(?:\s+Modified)?\s*\n(.*?)(?:\n##\s|\Z)",
            prior_summary,
            re.DOTALL | re.IGNORECASE,
        )
        files_text = (
            prior_files.group(1).strip()
            if prior_files and prior_files.group(1).strip()
            else "Referenced files in transcript."
        )
    else:
        files_text = "Referenced files in transcript."

    state_text, next_step = _format_todo_state(todos)
    return HANDOFF_TEMPLATE.format(
        goal=goal,
        what_happened=what_happened,
        files=files_text,
        state=state_text,
        next_step=next_step,
    )


def _group_atomic_units(messages: Sequence[ModelMessage]) -> List[List[ModelMessage]]:
    """Group messages into atomic units so assistant(tool_calls)+tool responses are never split."""
    units: List[List[ModelMessage]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if msg.role == "assistant" and msg.tool_calls:
            expected_ids = {tc.id for tc in msg.tool_calls if tc.id}
            group = [msg]
            j = i + 1
            while j < n and messages[j].role == "tool":
                if not expected_ids or messages[j].tool_call_id in expected_ids:
                    group.append(messages[j])
                    j += 1
                else:
                    break
            units.append(group)
            i = j
        else:
            units.append([msg])
            i += 1
    return units


class ContextCompactor:
    """Two-tier compaction manager: aggressive elision, bounded LLM summary, and fallback truncation."""

    @staticmethod
    def effective_context_tokens(reported_context_tokens: int, messages: List[ModelMessage]) -> int:
        """Prefer provider-reported latest prompt_tokens; fall back to local estimate."""
        if reported_context_tokens and reported_context_tokens > 0:
            return int(reported_context_tokens)
        return TokenEstimator.estimate_messages(messages)

    @staticmethod
    def needs_compaction(messages: List[ModelMessage], max_tokens: int, threshold: float = 0.75) -> bool:
        total = TokenEstimator.estimate_messages(messages)
        return total > max_tokens * threshold

    @staticmethod
    def threshold_tier(
        current_tokens: int,
        max_context_tokens: int,
        config: Optional[CompactionConfig] = None,
    ) -> Literal["none", "soft", "hard"]:
        """Classify current context pressure into none / soft (elide) / hard (compact)."""
        cfg = config or CompactionConfig()
        if not cfg.enabled or max_context_tokens <= 0:
            return "none"
        if current_tokens >= int(max_context_tokens * cfg.hard_threshold):
            return "hard"
        if current_tokens >= int(max_context_tokens * cfg.soft_threshold):
            return "soft"
        return "none"

    @staticmethod
    def can_compact(
        iteration_count: int,
        last_compaction_iteration: Optional[int],
        config: Optional[CompactionConfig] = None,
        emergency: bool = False,
    ) -> bool:
        """Enforce min_gap_iterations between compactions unless recovering from explicit overflow."""
        if emergency:
            return True
        if last_compaction_iteration is None:
            return True
        cfg = config or CompactionConfig()
        return (iteration_count - last_compaction_iteration) >= cfg.min_gap_iterations

    @classmethod
    def compact(
        cls,
        messages: List[ModelMessage],
        cut_index: Optional[int] = None,
        todos: Optional[List[Dict[str, str]]] = None,
        changed_files: Optional[List[str]] = None,
        keep_recent_messages: int = 4,
    ) -> List[ModelMessage]:
        """Deterministically compact messages up to cut_index, preserving goal, folded summary, and pairings."""
        if len(messages) <= 2:
            return list(messages)

        has_sys = messages[0].role == "system"
        prefix = [messages[0]] if has_sys else []
        body = messages[1:] if has_sys else list(messages)

        adjusted_cut = (cut_index - 1) if (cut_index is not None and has_sys) else cut_index
        cut = _find_safe_cut(body, keep_recent=keep_recent_messages, cut_index=adjusted_cut)
        if cut <= 0:
            return list(messages)

        older_messages = body[:cut]
        recent_messages = body[cut:]

        goal, prior_summary = _extract_goal_and_prior_summary(older_messages)
        handoff_content = _format_summary_for_middle(
            older_messages=older_messages,
            goal=goal,
            prior_summary=prior_summary,
            todos=todos,
            changed_files=changed_files,
        )

        return [
            *prefix,
            ModelMessage(role="user", content=handoff_content),
            *recent_messages,
        ]

    @classmethod
    def aggressive_truncate(
        cls,
        messages: List[ModelMessage],
        max_tokens: int,
        keep_recent_messages: int = 4,
        todos: Optional[List[Dict[str, str]]] = None,
        changed_files: Optional[List[str]] = None,
    ) -> CompactionResult:
        """
        Non-LLM emergency fallback (Section 6.4):
        1. Aggressively elide/shrink older tool outputs first (keeping pairing intact).
        2. Compact middle into structured summary if still above max_tokens.
        3. Drop oldest atomic turns/tool groups from history until <= max_tokens.
        """
        if not messages:
            return CompactionResult(
                messages=[],
                summary_text="",
                first_user_goal="",
                kept_recent_count=0,
                mode="fallback",
            )

        has_sys = messages[0].role == "system"
        prefix = [messages[0]] if has_sys else []
        body = [m.model_copy() for m in (messages[1:] if has_sys else messages)]
        goal, _ = _extract_goal_and_prior_summary(body)

        # Stage 1: Shrink bulky tool result messages oldest-first while keeping pairing intact.
        current = prefix + body
        if TokenEstimator.estimate_messages(current) > max_tokens:
            elided = build_model_view_with_stats(
                current,
                cfg=ElisionConfig(
                    enabled=True,
                    keep_recent_messages=max(1, keep_recent_messages),
                    elide_min_chars=80,
                    elide_batch_size=1,
                ),
                force_pass=True,
            ).messages
            body = elided[1:] if (has_sys and elided and elided[0].role == "system") else elided
            # If still huge because recent tool results are massive, trim older tool results directly
            protected_start = max(0, len(body) - 2)
            for idx, m in enumerate(body):
                if TokenEstimator.estimate_messages(prefix + body) <= max_tokens:
                    break
                if idx >= protected_start:
                    continue
                if m.role == "tool" and len(m.content) > 160:
                    body[idx] = m.model_copy(
                        update={"content": "[tool result dropped during emergency compaction]"}
                    )

        # Stage 2: Compact older turns into structured summary
        current = prefix + body
        if TokenEstimator.estimate_messages(current) > max_tokens and len(body) > 1:
            cut = _find_safe_cut(body, keep_recent=keep_recent_messages)
            if cut > 0:
                older = body[:cut]
                recent = body[cut:]
                g, p_sum = _extract_goal_and_prior_summary(older)
                goal = g
                summary_text = _format_summary_for_middle(
                    older_messages=older,
                    goal=goal,
                    prior_summary=p_sum,
                    todos=todos,
                    changed_files=changed_files,
                )
                summary_msg = ModelMessage(role="user", content=summary_text)
                units = _group_atomic_units(recent)

                # Stage 3: Drop oldest atomic turns/groups until within max_tokens
                while len(units) > 1:
                    candidate = [*prefix, summary_msg, *[m for u in units for m in u]]
                    if TokenEstimator.estimate_messages(candidate) <= max_tokens:
                        break
                    units.pop(0)

                kept = [m for u in units for m in u]
                final_msgs = [*prefix, summary_msg, *kept]
                # Final safety if single newest tool output still blows budget
                if TokenEstimator.estimate_messages(final_msgs) > max_tokens:
                    for idx, m in enumerate(kept):
                        if m.role == "tool" and len(m.content) > 200:
                            kept[idx] = m.model_copy(
                                update={"content": m.content[:180] + "\n... [truncated on context overflow]"}
                            )
                    final_msgs = [*prefix, summary_msg, *kept]

                return CompactionResult(
                    messages=final_msgs,
                    summary_text=summary_text,
                    first_user_goal=goal,
                    kept_recent_count=len(kept),
                    mode="fallback",
                )

        # Fallback if cut == 0 (single giant turn) - keep atomic tail under budget
        summary_text = _format_summary_for_middle(
            older_messages=[],
            goal=goal,
            prior_summary=None,
            todos=todos,
            changed_files=changed_files,
        )
        units = _group_atomic_units(body)
        while len(units) > 1 and TokenEstimator.estimate_messages([*prefix, *[m for u in units for m in u]]) > max_tokens:
            units.pop(0)
        kept = [m for u in units for m in u]
        return CompactionResult(
            messages=[*prefix, *kept],
            summary_text=summary_text,
            first_user_goal=goal,
            kept_recent_count=len(kept),
            mode="fallback",
        )

    @classmethod
    async def compact_with_model(
        cls,
        messages: List[ModelMessage],
        provider: Optional[LLMProvider] = None,
        model: Optional[str] = None,
        compaction_config: Optional[CompactionConfig] = None,
        elision_config: Optional[ElisionConfig] = None,
        todos: Optional[List[Dict[str, str]]] = None,
        changed_files: Optional[List[str]] = None,
        max_context_tokens: int = 1_000_000,
    ) -> CompactionResult:
        """
        Compact history with an LLM Compactor over ONLY the pre-elided middle segment.
        Falls back cleanly to non-LLM truncation on provider failure or empty response.
        """
        cfg = compaction_config or CompactionConfig()
        has_sys = bool(messages and messages[0].role == "system")
        prefix = [messages[0]] if has_sys else []
        body = list(messages[1:]) if has_sys else list(messages)

        goal, prior_summary = _extract_goal_and_prior_summary(body)
        cut = _find_safe_cut(body, keep_recent=cfg.keep_recent_messages)
        if cut <= 0 or len(body) <= cfg.keep_recent_messages:
            return CompactionResult(
                messages=list(messages),
                summary_text="",
                first_user_goal=goal,
                kept_recent_count=len(body),
                mode="noop",
            )

        older_messages = body[:cut]
        recent_messages = body[cut:]
        goal, prior_summary = _extract_goal_and_prior_summary(older_messages)

        # Bound and pre-elide the middle segment only (excluding system prompt & recent window)
        middle_only = [
            m
            for m in older_messages
            if not (m.role == "user" and _SUMMARY_BLOCK_RE.search(m.content or ""))
        ]
        elide_cfg = ElisionConfig(
            enabled=True,
            keep_recent_messages=0,
            elide_min_chars=min((elision_config.elide_min_chars if elision_config else 600), 250),
            elide_batch_size=1,
        )
        middle_elided = build_model_view_with_stats(middle_only, cfg=elide_cfg, force_pass=True).messages

        # Bound total middle input so the Compactor request never itself overflows context
        compactor_input_cap = max(1000, int(max_context_tokens * 0.45))
        trimmed_middle: List[ModelMessage] = []
        spent = 0
        for m in reversed(middle_elided):
            cost = TokenEstimator.estimate_messages([m])
            if spent + cost > compactor_input_cap and trimmed_middle:
                break
            trimmed_middle.append(m)
            spent += cost
        trimmed_middle.reverse()
        while trimmed_middle and trimmed_middle[0].role == "tool":
            trimmed_middle.pop(0)

        if provider is not None and model:
            transcript_lines: List[str] = []
            if prior_summary:
                transcript_lines.append(
                    "### Previous Summary (fold into new summary, do not nest <summary> tags)\n"
                    + prior_summary
                )
            transcript_lines.append("### Middle Conversation Segment")
            for m in trimmed_middle:
                snippet = (m.content or "").strip()
                if m.role == "assistant" and m.tool_calls:
                    calls = ", ".join(tc.name for tc in m.tool_calls)
                    snippet = f"{snippet} [tool_calls: {calls}]".strip()
                if snippet:
                    transcript_lines.append(f"[{m.role.upper()}] {snippet}")
            if changed_files:
                transcript_lines.append(f"\nModified files so far: {', '.join(changed_files)}")
            if todos:
                todo_state, _ = _format_todo_state(todos)
                transcript_lines.append(f"\n{todo_state}")

            compactor_req = ModelRequest(
                model=model,
                messages=[
                    ModelMessage(role="system", content=COMPACTOR_SYSTEM_PROMPT),
                    ModelMessage(role="user", content="\n\n".join(transcript_lines)),
                ],
                tools=None,
                temperature=0.1,
                max_output_tokens=cfg.max_summary_tokens,
            )
            try:
                res = await provider.generate(compactor_req)
                raw_summary = (res.content or "").strip()
                if not raw_summary:
                    raise ValueError("Compactor model returned an empty summary.")

                inner = _strip_summary_wrappers(raw_summary)
                # Ensure verbatim original goal is preserved under ## Goal and wrapped once in <summary>
                if goal and goal not in inner:
                    if re.search(r"##\s*Goal\b", inner, re.IGNORECASE):
                        inner = re.sub(
                            r"(##\s*Goal\s*\n)",
                            rf"\1{goal}\n",
                            inner,
                            count=1,
                            flags=re.IGNORECASE,
                        )
                    else:
                        inner = f"## Goal\n{goal}\n\n{inner}"
                if todos:
                    todo_state, _ = _format_todo_state(todos)
                    if "Current Todo Checklist" not in inner:
                        inner = f"{inner}\n\n## Todo State\n{todo_state}"

                wrapped_summary = f"<summary>\n{inner.strip()}\n</summary>"
                final_msgs = [
                    *prefix,
                    ModelMessage(role="user", content=wrapped_summary),
                    *recent_messages,
                ]
                return CompactionResult(
                    messages=final_msgs,
                    summary_text=wrapped_summary,
                    first_user_goal=goal,
                    kept_recent_count=len(recent_messages),
                    mode="llm",
                )
            except Exception as exc:
                fallback = cls.aggressive_truncate(
                    messages,
                    max_tokens=max(1000, int(max_context_tokens * cfg.hard_threshold)),
                    keep_recent_messages=cfg.keep_recent_messages,
                    todos=todos,
                    changed_files=changed_files,
                )
                fallback.error = str(exc)
                return fallback

        deterministic_summary = _format_summary_for_middle(
            older_messages=older_messages,
            goal=goal,
            prior_summary=prior_summary,
            todos=todos,
            changed_files=changed_files,
        )
        return CompactionResult(
            messages=[
                *prefix,
                ModelMessage(role="user", content=deterministic_summary),
                *recent_messages,
            ],
            summary_text=deterministic_summary,
            first_user_goal=goal,
            kept_recent_count=len(recent_messages),
            mode="deterministic",
        )
