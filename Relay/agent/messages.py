"""Message conversion and history normalization between SQLite and provider contract (Section 7.1)."""

import json
from typing import Any, Dict, List, Optional

from Relay.providers.base import ModelMessage, ToolCall
from Relay.security.injection import wrap_tool_output
from Relay.tools.base import ToolResult


def user_message(content: str) -> ModelMessage:
    """Create a normalized user message."""
    return ModelMessage(role="user", content=content)


def assistant_message(content: str = "", tool_calls: Optional[List[ToolCall]] = None) -> ModelMessage:
    """Create a normalized assistant message with optional tool calls."""
    return ModelMessage(role="assistant", content=content, tool_calls=tool_calls or None)


def tool_result_message(
    tool_call_id: str,
    result: ToolResult,
    tool_name: Optional[str] = None,
    wrap_untrusted: bool = False,
) -> ModelMessage:
    """Create a normalized tool message from an executed ToolResult."""
    content = wrap_tool_output(result.content, tool_name=tool_name or "tool", trust="untrusted") if wrap_untrusted else result.content
    return ModelMessage(
        role="tool",
        content=content,
        tool_call_id=tool_call_id,
    )


def system_message(content: str) -> ModelMessage:
    """Create a normalized system message."""
    return ModelMessage(role="system", content=content)


def serialize_for_storage(msg: ModelMessage) -> Dict[str, Any]:
    """Extract fields for SQLite storage via SessionStore."""
    raw_payload: Dict[str, Any] = {}
    if msg.tool_calls:
        raw_payload["tool_calls"] = [tc.model_dump() for tc in msg.tool_calls]
    if msg.tool_call_id:
        raw_payload["tool_call_id"] = msg.tool_call_id

    return {
        "role": msg.role,
        "content": msg.content,
        "raw_payload": raw_payload if raw_payload else None,
    }


def deserialize_from_storage(row: Dict[str, Any]) -> ModelMessage:
    """Reconstruct a ModelMessage from a SQLite database row."""
    role = row.get("role", "user")
    content = row.get("content", "")
    raw_json = row.get("raw_payload")

    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None

    if raw_json:
        try:
            payload = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
            if "tool_calls" in payload and isinstance(payload["tool_calls"], list):
                tool_calls = [ToolCall(**tc) for tc in payload["tool_calls"]]
            if "tool_call_id" in payload:
                tool_call_id = payload["tool_call_id"]
        except Exception:
            pass

    return ModelMessage(
        role=role,
        content=content,
        tool_calls=tool_calls,
        tool_call_id=tool_call_id,
    )


def validate_and_repair_history(
    messages: List[ModelMessage],
    strict: bool = False,
) -> tuple[List[ModelMessage], int]:
    """Ensure every assistant tool_call has a matching tool result and no orphaned tool messages exist.

    When `strict=True` (tests), raises ValueError on structural violations.
    When `strict=False` (runtime/resume), synthesizes interrupted tool results or drops orphans.
    Returns `(repaired_messages, repair_count)`.
    """
    repaired: List[ModelMessage] = []
    repairs = 0
    i = 0
    n = len(messages)

    while i < n:
        msg = messages[i]
        if msg.role == "assistant" and msg.tool_calls:
            expected_order = [tc.id for tc in msg.tool_calls if tc.id]
            expected_set = set(expected_order)
            repaired.append(msg)

            matched_tools: Dict[str, ModelMessage] = {}
            j = i + 1
            while j < n and messages[j].role == "tool":
                t_msg = messages[j]
                tc_id = t_msg.tool_call_id or ""
                if tc_id in expected_set and tc_id not in matched_tools:
                    matched_tools[tc_id] = t_msg
                else:
                    if strict:
                        raise ValueError(
                            f"Orphaned or duplicate tool result '{tc_id}' after assistant message at index {i}."
                        )
                    repairs += 1
                j += 1

            missing = [tc_id for tc_id in expected_order if tc_id not in matched_tools]
            if missing and strict:
                raise ValueError(
                    f"Dangling tool call(s) {missing} without matching tool results at index {i}."
                )

            for tc_id in expected_order:
                if tc_id in matched_tools:
                    repaired.append(matched_tools[tc_id])
                else:
                    repairs += 1
                    repaired.append(
                        ModelMessage(
                            role="tool",
                            content="[interrupted: tool execution did not complete before session ended]",
                            tool_call_id=tc_id,
                        )
                    )
            i = j
            continue

        if msg.role == "tool":
            if strict:
                raise ValueError(f"Orphaned tool message (tool_call_id={msg.tool_call_id}) at index {i}.")
            repairs += 1
            i += 1
            continue

        repaired.append(msg)
        i += 1

    return repaired, repairs
