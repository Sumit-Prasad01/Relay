"""Token estimation, budgeting, and per-iteration request breakdown (Section 10.3)."""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def estimate_tokens(text: str) -> int:
    """Shared lightweight token estimate (~4 characters per token for code/text)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


_INJECTED_BLOCK_RE = re.compile(
    r"<(project-instructions|environment|runtime-context|skills|retrieved-context)\b[^>]*>.*?</\1>",
    re.DOTALL,
)


@dataclass
class TokenBudget:
    max_context_tokens: int = 1_000_000
    reserved_output_tokens: int = 4_096
    reserved_headroom_tokens: int = 2_000
    discovery_max_pct: float = 0.04
    discovery_max_tokens: int = 4_000
    retrieval_max_pct: float = 0.08
    retrieval_max_tokens: int = 8_000

    @property
    def max_prompt_budget(self) -> int:
        return max(1_000, self.max_context_tokens - self.reserved_output_tokens - self.reserved_headroom_tokens)

    @property
    def discovery_cap_tokens(self) -> int:
        return min(max(1, int(self.max_context_tokens * self.discovery_max_pct)), self.discovery_max_tokens)

    @property
    def retrieval_cap_tokens(self) -> int:
        return min(max(1, int(self.max_context_tokens * self.retrieval_max_pct)), self.retrieval_max_tokens)


@dataclass
class RequestTokenBreakdown:
    """Local estimated token breakdown of an outgoing ModelRequest."""

    system_tokens: int = 0
    injected_context_tokens: int = 0
    tool_schema_tokens: int = 0
    history_user_tokens: int = 0
    history_assistant_text_tokens: int = 0
    history_tool_call_args_tokens: int = 0
    history_tool_result_tokens: Dict[str, int] = field(default_factory=dict)
    history_tool_result_total_tokens: int = 0
    total_estimated_prompt_tokens: int = 0
    estimated: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "system_tokens": self.system_tokens,
            "injected_context_tokens": self.injected_context_tokens,
            "tool_schema_tokens": self.tool_schema_tokens,
            "history_user_tokens": self.history_user_tokens,
            "history_assistant_text_tokens": self.history_assistant_text_tokens,
            "history_tool_call_args_tokens": self.history_tool_call_args_tokens,
            "history_tool_result_tokens": dict(self.history_tool_result_tokens),
            "history_tool_result_total_tokens": self.history_tool_result_total_tokens,
            "total_estimated_prompt_tokens": self.total_estimated_prompt_tokens,
            "estimated": self.estimated,
        }


class TokenEstimator:
    """Fast, reliable token estimation across providers."""

    @staticmethod
    def estimate_text(text: str) -> int:
        """Estimate token count (approx 4 characters per token for code/text)."""
        return estimate_tokens(text)

    @classmethod
    def estimate_messages(cls, messages: List[Any]) -> int:
        """Estimate token count for a message array."""
        total = 0
        for m in messages:
            if isinstance(m, dict):
                content = m.get("content") or ""
                total += cls.estimate_text(str(content)) + 4
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    total += cls.estimate_text(fn.get("name", "")) + cls.estimate_text(fn.get("arguments", "")) + 8
            else:
                total += cls.estimate_text(getattr(m, "content", "") or "") + 4
                for tc in getattr(m, "tool_calls", None) or []:
                    total += cls.estimate_text(getattr(tc, "name", "") or "") + cls.estimate_text(getattr(tc, "arguments", "") or "") + 8
        return total

    @classmethod
    def estimate_request_breakdown(
        cls,
        request: Any,
        base_system_prompt: Optional[str] = None,
    ) -> RequestTokenBreakdown:
        """Compute local estimated breakdown of an outgoing ModelRequest."""
        bd = RequestTokenBreakdown()
        call_id_to_tool: Dict[str, str] = {}

        # Tool schemas
        tools = getattr(request, "tools", None) or []
        for t in tools:
            if hasattr(t, "model_dump"):
                serialized = json.dumps(t.model_dump(), sort_keys=True)
            elif isinstance(t, dict):
                serialized = json.dumps(t, sort_keys=True)
            else:
                serialized = str(t)
            bd.tool_schema_tokens += cls.estimate_text(serialized)

        # Messages
        for m in getattr(request, "messages", None) or []:
            role = m.get("role") if isinstance(m, dict) else getattr(m, "role", "")
            content = (m.get("content") if isinstance(m, dict) else getattr(m, "content", "")) or ""

            if role == "system":
                injected_chars = 0
                for match in _INJECTED_BLOCK_RE.finditer(content):
                    injected_chars += len(match.group(0))
                if injected_chars > 0:
                    static_content = _INJECTED_BLOCK_RE.sub("", content).strip()
                    bd.system_tokens += cls.estimate_text(static_content) + 4
                    bd.injected_context_tokens += max(1, injected_chars // 4)
                elif base_system_prompt and content.startswith(base_system_prompt.strip()):
                    base_part = base_system_prompt.strip()
                    rest = content[len(base_part):].strip()
                    bd.system_tokens += cls.estimate_text(base_part) + 4
                    if rest:
                        bd.injected_context_tokens += cls.estimate_text(rest)
                else:
                    bd.system_tokens += cls.estimate_text(content) + 4

            elif role == "user":
                # Check if trailing volatile injected context blocks exist inside user message
                injected_chars = sum(len(match.group(0)) for match in _INJECTED_BLOCK_RE.finditer(content))
                if injected_chars > 0:
                    user_only = _INJECTED_BLOCK_RE.sub("", content).strip()
                    bd.history_user_tokens += cls.estimate_text(user_only) + 4
                    bd.injected_context_tokens += max(1, injected_chars // 4)
                else:
                    bd.history_user_tokens += cls.estimate_text(content) + 4

            elif role == "assistant":
                if content:
                    bd.history_assistant_text_tokens += cls.estimate_text(content) + 4
                else:
                    bd.history_assistant_text_tokens += 4
                tool_calls = m.get("tool_calls") if isinstance(m, dict) else getattr(m, "tool_calls", None)
                for tc in tool_calls or []:
                    if isinstance(tc, dict):
                        tc_id = tc.get("id", "")
                        fn = tc.get("function") or {}
                        tc_name = fn.get("name", tc.get("name", ""))
                        tc_args = fn.get("arguments", tc.get("arguments", ""))
                    else:
                        tc_id = getattr(tc, "id", "")
                        tc_name = getattr(tc, "name", "")
                        tc_args = getattr(tc, "arguments", "")
                    if tc_id and tc_name:
                        call_id_to_tool[tc_id] = tc_name
                    bd.history_tool_call_args_tokens += (
                        cls.estimate_text(tc_name) + cls.estimate_text(tc_args) + 8
                    )

            elif role == "tool":
                tc_id = (m.get("tool_call_id") if isinstance(m, dict) else getattr(m, "tool_call_id", "")) or ""
                tool_name = call_id_to_tool.get(tc_id, "unknown")
                tok = cls.estimate_text(content) + 4
                bd.history_tool_result_tokens[tool_name] = bd.history_tool_result_tokens.get(tool_name, 0) + tok
                bd.history_tool_result_total_tokens += tok

        bd.total_estimated_prompt_tokens = (
            bd.system_tokens
            + bd.injected_context_tokens
            + bd.tool_schema_tokens
            + bd.history_user_tokens
            + bd.history_assistant_text_tokens
            + bd.history_tool_call_args_tokens
            + bd.history_tool_result_total_tokens
        )
        return bd
