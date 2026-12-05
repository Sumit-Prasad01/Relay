"""Normalized provider contracts and data models (Section 6.1)."""

import json
import re
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Protocol, runtime_checkable
from pydantic import BaseModel, Field, field_validator

from Relay.utils.logging import redact_secrets


MessageRole = Literal["system", "user", "assistant", "tool"]

_REASONING_TAG_RE = re.compile(r"<(?:think|thinking)\b[^>]*>.*?</(?:think|thinking)>", re.IGNORECASE | re.DOTALL)


def strip_reasoning_blocks(text: str) -> str:
    """Remove transient reasoning/thinking blocks from prior assistant history messages."""
    if not isinstance(text, str) or ("<think" not in text.lower()):
        return text
    cleaned = _REASONING_TAG_RE.sub("", text).strip()
    return cleaned


class ToolCall(BaseModel):
    id: str = ""
    name: str
    arguments: str  # JSON string

    def parsed_arguments(self) -> Dict[str, Any]:
        try:
            return json.loads(self.arguments)
        except Exception:
            return {}

    def parse_arguments_strict(self) -> Dict[str, Any]:
        """Parse JSON tool-call arguments strictly, raising ValueError on malformed or non-object input."""
        if not isinstance(self.arguments, str) or not self.arguments.strip():
            raise ValueError("Tool call arguments are empty or not a JSON string.")
        try:
            parsed = json.loads(self.arguments)
        except json.JSONDecodeError as e:
            raise ValueError(f"Malformed JSON arguments: {e.msg} (line {e.lineno}, col {e.colno})") from e
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object for tool arguments, got {type(parsed).__name__}.")
        return parsed

    def parse_arguments_with_repair(self) -> tuple[Dict[str, Any], List[str]]:
        """Parse arguments strictly first; on failure apply one conservative non-semantic JSON repair."""
        try:
            return self.parse_arguments_strict(), []
        except ValueError as orig_err:
            from Relay.providers.json_repair import conservative_repair_json_arguments

            repaired, steps = conservative_repair_json_arguments(self.arguments)
            if repaired is not None:
                return repaired, steps
            raise orig_err


class ToolDefinition(BaseModel):
    name: str
    description: str
    parameters: Dict[str, Any] = Field(default_factory=dict)


class ModelMessage(BaseModel):
    role: MessageRole
    content: str = ""
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    cache_creation_tokens: int = 0
    reasoning_tokens: int = 0
    estimated: bool = False

    @field_validator("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens", "cache_creation_tokens", "reasoning_tokens", mode="before")
    @classmethod
    def _coerce_none_to_zero(cls, v: Any) -> int:
        return 0 if v is None else int(v)


class ModelRequest(BaseModel):
    model: str
    messages: List[ModelMessage]
    tools: Optional[List[ToolDefinition]] = None
    temperature: Optional[float] = None
    max_output_tokens: Optional[int] = None
    timeout: float = 60.0
    structured_output: Optional[Dict[str, Any]] = None
    provider_options: Dict[str, Any] = Field(default_factory=dict)


class ModelResponse(BaseModel):
    content: str = ""
    tool_calls: List[ToolCall] = Field(default_factory=list)
    finish_reason: str = "stop"  # stop, tool_calls, length, content_filter
    usage: Optional[UsageInfo] = None
    model: str = ""
    provider: str = ""
    raw_metadata: Dict[str, Any] = Field(default_factory=dict)

    def sanitized_metadata(self) -> Dict[str, Any]:
        return {k: redact_secrets(str(v)) for k, v in self.raw_metadata.items()}


ModelEventType = Literal["text_delta", "tool_call_delta", "usage", "completion", "error"]
CapabilityStatus = Literal["supported", "unsupported", "unknown"]
CAPABILITY_FEATURES = (
    "tool_calling",
    "streaming",
    "vision",
    "structured_output",
    "parallel_tool_calls",
    "reasoning_controls",
    "supports_streaming_tool_calls",
    "supports_system_prompt",
    "requires_strict_alternation",
    "supports_prompt_caching",
    "supports_prompt_caching_explicit",
)


class ModelEvent(BaseModel):
    event_type: ModelEventType
    text_delta: Optional[str] = None
    tool_call: Optional[ToolCall] = None
    usage: Optional[UsageInfo] = None
    finish_reason: Optional[str] = None
    error: Optional[str] = None


class ModelCapabilities(BaseModel):
    """Tri-state model capabilities: True ('supported'), False ('unsupported'), None ('unknown')."""

    tool_calling: Optional[bool] = None
    streaming: Optional[bool] = None
    vision: Optional[bool] = None
    structured_output: Optional[bool] = None
    parallel_tool_calls: Optional[bool] = None
    max_context_tokens: Optional[int] = None
    max_output_tokens: Optional[int] = None
    reasoning_controls: Optional[bool] = None
    supports_streaming_tool_calls: Optional[bool] = None
    supports_system_prompt: Optional[bool] = None
    requires_strict_alternation: Optional[bool] = None
    supports_prompt_caching: Optional[bool] = None
    supports_prompt_caching_explicit: Optional[bool] = None
    source: str = "unknown"

    def status_of(self, feature: str) -> CapabilityStatus:
        """Return 'supported', 'unsupported', or 'unknown' for a boolean capability."""
        val = getattr(self, feature, None)
        if val is True:
            return "supported"
        if val is False:
            return "unsupported"
        return "unknown"

    def is_supported(self, feature: str) -> bool:
        return getattr(self, feature, None) is True

    def is_unsupported(self, feature: str) -> bool:
        return getattr(self, feature, None) is False

    def is_unknown(self, feature: str) -> bool:
        return getattr(self, feature, None) is None

    def merge_with(self, fallback: "ModelCapabilities", source: Optional[str] = None) -> "ModelCapabilities":
        """Fill any unknown (None) fields from a lower-priority capability record."""
        merged: Dict[str, Any] = self.model_dump()
        for key in (*CAPABILITY_FEATURES, "max_context_tokens", "max_output_tokens"):
            if merged.get(key) is None:
                merged[key] = getattr(fallback, key, None)
        if source is not None:
            merged["source"] = source
        elif merged.get("source") == "unknown" and fallback.source != "unknown":
            merged["source"] = fallback.source
        return ModelCapabilities(**merged)


class ModelInfo(BaseModel):
    id: str
    name: str
    context_length: Optional[int] = None
    capabilities: Optional[ModelCapabilities] = None
    description: Optional[str] = None


class ProviderHealth(BaseModel):
    healthy: bool
    provider: str
    message: str
    models: List[str] = Field(default_factory=list)


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol defining internal contract for all LLM providers."""

    async def generate(self, request: ModelRequest) -> ModelResponse:
        ...

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelEvent]:
        ...

    async def validate(self) -> ProviderHealth:
        ...

    async def list_models(self) -> List[ModelInfo]:
        ...

    def get_capabilities(self, model: str) -> ModelCapabilities:
        ...


class BaseProvider(ABC):
    """Abstract base class for provider adapters."""

    def __init__(self, name: str, base_url: Optional[str] = None, api_key: Optional[str] = None, timeout: float = 60.0):
        self.name = name
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout

    @abstractmethod
    async def generate(self, request: ModelRequest) -> ModelResponse:
        pass

    @abstractmethod
    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelEvent]:
        pass

    @abstractmethod
    async def validate(self) -> ProviderHealth:
        pass

    @abstractmethod
    async def list_models(self) -> List[ModelInfo]:
        pass

    @abstractmethod
    def get_capabilities(self, model: str) -> ModelCapabilities:
        pass

    async def aclose(self) -> None:
        """Release any open network clients or connection pools."""
        return None
