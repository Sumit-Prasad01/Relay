"""Text-protocol fenced JSON tool-call fallback for models without native tool calling (Harness Phase 7.2)."""

from __future__ import annotations

import json
import re
from typing import Any, List, Sequence, Tuple

from Relay.providers.base import (
    ModelCapabilities,
    ModelMessage,
    ModelRequest,
    ToolCall,
    ToolDefinition,
)

_FENCE_RE = re.compile(r"```(tool_call|json)\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)
OptionalTools = Sequence[ToolDefinition] | None


def should_use_text_tool_fallback(
    caps: ModelCapabilities,
    tools: OptionalTools,
    enabled: bool = True,
) -> bool:
    """Return True when tool calling is unsupported by the model and tools are requested."""
    if not enabled or not tools:
        return False
    return caps.is_unsupported("tool_calling")


def format_tools_prompt(tools: Sequence[ToolDefinition]) -> str:
    """Format tool definitions and fenced JSON calling protocol cleanly."""
    lines = [
        "# Tool Calling Protocol",
        "Native tool calling is unavailable on this model.",
        "When you need to run a tool, emit one or more fenced `tool_call` blocks containing strictly valid JSON:",
        "```tool_call",
        '{"name": "<tool_name>", "arguments": {"param": "value"}}',
        "```",
        "",
        "Available tools:",
    ]
    for tool in sorted(tools, key=lambda t: t.name):
        schema_str = json.dumps(tool.parameters or {}, sort_keys=True)
        lines.append(f"- `{tool.name}`: {tool.description} Parameters JSON Schema: {schema_str}")
    return "\n".join(lines)


def rewrite_request_for_text_tools(
    request: ModelRequest,
    supports_system_prompt: bool = True,
) -> ModelRequest:
    """Rewrite ModelRequest so tools and prior tool turns use plain text instead of vendor tool fields."""
    if not request.tools:
        return request

    tools_block = format_tools_prompt(request.tools)
    rewritten: List[ModelMessage] = []
    injected_into_system = False

    for msg in request.messages:
        if msg.role == "system":
            if supports_system_prompt:
                content = f"{msg.content}\n\n{tools_block}".strip() if msg.content else tools_block
                rewritten.append(ModelMessage(role="system", content=content))
                injected_into_system = True
            else:
                # Defer merging system guidance into first user message below
                rewritten.append(ModelMessage(role="user", content=f"[System Instructions]\n{msg.content}"))
        elif msg.role == "assistant" and msg.tool_calls:
            parts: List[str] = []
            if msg.content:
                parts.append(msg.content)
            for tc in msg.tool_calls:
                try:
                    parsed_args: Any = json.loads(tc.arguments) if tc.arguments else {}
                except Exception:
                    parsed_args = tc.arguments
                payload = json.dumps({"name": tc.name, "arguments": parsed_args})
                parts.append(f"```tool_call\n{payload}\n```")
            rewritten.append(ModelMessage(role="assistant", content="\n\n".join(parts)))
        elif msg.role == "tool":
            call_label = msg.tool_call_id or "tool"
            rewritten.append(
                ModelMessage(role="user", content=f"[Tool Result ({call_label})]\n{msg.content}")
            )
        else:
            rewritten.append(msg.model_copy())

    if not injected_into_system:
        if supports_system_prompt:
            rewritten.insert(0, ModelMessage(role="system", content=tools_block))
        else:
            first_user_idx = next((idx for idx, m in enumerate(rewritten) if m.role == "user"), None)
            if first_user_idx is not None:
                u = rewritten[first_user_idx]
                rewritten[first_user_idx] = ModelMessage(
                    role="user",
                    content=f"{tools_block}\n\n{u.content}".strip(),
                )
            else:
                rewritten.insert(0, ModelMessage(role="user", content=tools_block))

    return request.model_copy(update={"messages": rewritten, "tools": None})


def parse_text_tool_calls(text: str) -> Tuple[str, List[ToolCall]]:
    """Tolerantly extract fenced tool_call JSON objects from assistant prose."""
    if not text:
        return "", []

    tool_calls: List[ToolCall] = []
    spans_to_strip: List[Tuple[int, int]] = []

    for match in _FENCE_RE.finditer(text):
        label = (match.group(1) or "").strip().lower()
        body = (match.group(2) or "").strip()
        try:
            obj = json.loads(body)
        except Exception:
            continue

        if not isinstance(obj, dict):
            continue
        name = obj.get("name") or obj.get("tool")
        has_args = "arguments" in obj or label == "tool_call"
        if not isinstance(name, str) or not name.strip() or not has_args:
            continue

        raw_args = obj.get("arguments", {})
        if isinstance(raw_args, dict):
            args_str = json.dumps(raw_args)
        elif isinstance(raw_args, str):
            args_str = raw_args
        else:
            args_str = json.dumps({"value": raw_args})

        call_id = str(obj.get("id") or f"text_call_{len(tool_calls) + 1}")
        tool_calls.append(ToolCall(id=call_id, name=name.strip(), arguments=args_str))
        spans_to_strip.append(match.span())

    if not spans_to_strip:
        return text, []

    pieces: List[str] = []
    cursor = 0
    for start, end in spans_to_strip:
        pieces.append(text[cursor:start])
        cursor = end
    pieces.append(text[cursor:])
    residual = re.sub(r"\n{3,}", "\n\n", "".join(pieces)).strip()
    return residual, tool_calls
