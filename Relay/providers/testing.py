"""Deterministic Fake, Recording, and Replay providers for testing and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Literal, Optional, Sequence, Union

from pydantic import BaseModel, Field

from Relay.providers.base import (
    BaseProvider,
    LLMProvider,
    ModelCapabilities,
    ModelEvent,
    ModelInfo,
    ModelRequest,
    ModelResponse,
    ProviderHealth,
    ToolCall,
    UsageInfo,
)
from Relay.providers.text_tool_protocol import (
    parse_text_tool_calls,
    rewrite_request_for_text_tools,
    should_use_text_tool_fallback,
)
from Relay.utils.errors import AuthenticationError, NetworkTimeoutError, RateLimitError, RelayError
from Relay.utils.logging import get_logger, redact_secrets

logger = get_logger(__name__)

InjectedErrorType = Literal[
    "rate_limit",
    "timeout",
    "auth",
    "tool_use_failed",
    "undeclared_tool",
    "runtime",
]


def _redact_obj(obj: Any) -> Any:
    """Recursively redact secrets in JSON-serializable structures."""
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, list):
        return [_redact_obj(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _redact_obj(v) for k, v in obj.items()}
    return obj


def _coerce_tool_call(tc: Union[ToolCall, Dict[str, Any]], idx: int) -> ToolCall:
    if isinstance(tc, ToolCall):
        return tc.model_copy()
    raw_args = tc.get("arguments", "{}")
    if isinstance(raw_args, dict):
        args_str = json.dumps(raw_args)
    else:
        args_str = str(raw_args)
    return ToolCall(
        id=str(tc.get("id") or f"fake_call_{idx}"),
        name=str(tc["name"]),
        arguments=args_str,
    )


class ScriptedTurn(BaseModel):
    """One deterministic model response (or injected error) for FakeProvider."""

    text: str = ""
    text_chunks: List[str] = Field(default_factory=list)
    tool_calls: List[Union[ToolCall, Dict[str, Any]]] = Field(default_factory=list)
    usage: Optional[UsageInfo] = None
    finish_reason: Optional[str] = None
    error: Optional[str] = None
    error_type: InjectedErrorType = "runtime"

    def build_exception(self) -> Exception:
        msg = self.error or "Injected FakeProvider error"
        if self.error_type == "rate_limit":
            return RateLimitError(msg)
        if self.error_type == "timeout":
            return NetworkTimeoutError(msg)
        if self.error_type == "auth":
            return AuthenticationError(msg)
        if self.error_type == "tool_use_failed":
            return RelayError(f"tool_use_failed: Failed to parse tool call arguments as JSON: {msg}")
        if self.error_type == "undeclared_tool":
            return RelayError(f"Tool call validation failed: {msg} was not in request.tools")
        return RelayError(msg)


TurnSpec = Union[ScriptedTurn, Dict[str, Any], Callable[[ModelRequest, int], ScriptedTurn]]


class FakeProvider(BaseProvider):
    """Deterministic scripted LLMProvider for unit tests and offline evaluation."""

    def __init__(
        self,
        turns: Sequence[TurnSpec] = (),
        name: str = "fake",
        model_id: str = "fake-model",
        capabilities: Optional[ModelCapabilities] = None,
        text_tool_fallback: bool = True,
    ):
        super().__init__(name=name, base_url="fake://local", api_key=None)
        self._turns: List[TurnSpec] = list(turns)
        self._model_id = model_id
        self._capabilities = capabilities or ModelCapabilities(
            tool_calling=True,
            streaming=True,
            parallel_tool_calls=True,
            max_context_tokens=128_000,
            max_output_tokens=4_096,
        )
        self.text_tool_fallback = text_tool_fallback
        self.requests: List[ModelRequest] = []
        self._cursor = 0

    def _next_turn(self, request: ModelRequest) -> ScriptedTurn:
        idx = self._cursor
        self._cursor += 1
        self.requests.append(request)

        if idx >= len(self._turns):
            return ScriptedTurn(text="", finish_reason="stop")

        spec = self._turns[idx]
        if callable(spec):
            return spec(request, idx)
        if isinstance(spec, ScriptedTurn):
            return spec
        return ScriptedTurn.model_validate(spec)

    async def generate(self, request: ModelRequest) -> ModelResponse:
        caps = self.get_capabilities(request.model)
        use_text_tools = should_use_text_tool_fallback(caps, request.tools, enabled=self.text_tool_fallback)
        effective_req = (
            rewrite_request_for_text_tools(request, supports_system_prompt=(caps.supports_system_prompt is not False))
            if use_text_tools
            else request
        )
        turn = self._next_turn(effective_req)
        if turn.error is not None:
            raise turn.build_exception()

        text = "".join(turn.text_chunks) if turn.text_chunks else turn.text
        calls = [_coerce_tool_call(tc, i) for i, tc in enumerate(turn.tool_calls)]
        if use_text_tools and not calls and text:
            text, calls = parse_text_tool_calls(text)
        finish = turn.finish_reason or ("tool_calls" if calls else "stop")
        return ModelResponse(
            content=text,
            tool_calls=calls,
            finish_reason=finish,
            usage=turn.usage,
            model=request.model or self._model_id,
            provider=self.name,
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelEvent]:
        caps = self.get_capabilities(request.model)
        use_text_tools = should_use_text_tool_fallback(caps, request.tools, enabled=self.text_tool_fallback)
        effective_req = (
            rewrite_request_for_text_tools(request, supports_system_prompt=(caps.supports_system_prompt is not False))
            if use_text_tools
            else request
        )
        turn = self._next_turn(effective_req)
        if turn.error is not None:
            raise turn.build_exception()

        chunks = turn.text_chunks if turn.text_chunks else ([turn.text] if turn.text else [])
        calls = [_coerce_tool_call(tc, i) for i, tc in enumerate(turn.tool_calls)]

        if use_text_tools and not calls:
            raw_text = "".join(chunks)
            clean_text, calls = parse_text_tool_calls(raw_text)
            if clean_text:
                yield ModelEvent(event_type="text_delta", text_delta=clean_text)
        else:
            for chunk in chunks:
                if chunk:
                    yield ModelEvent(event_type="text_delta", text_delta=chunk)

        for tc in calls:
            yield ModelEvent(event_type="tool_call_delta", tool_call=tc)

        if turn.usage is not None:
            yield ModelEvent(event_type="usage", usage=turn.usage)

        finish = turn.finish_reason or ("tool_calls" if calls else "stop")
        yield ModelEvent(event_type="completion", finish_reason=finish, usage=turn.usage)

    async def validate(self) -> ProviderHealth:
        return ProviderHealth(
            healthy=True,
            provider=self.name,
            message="Fake provider ready.",
            models=[self._model_id],
        )

    async def list_models(self) -> List[ModelInfo]:
        return [
            ModelInfo(
                id=self._model_id,
                name=self._model_id,
                context_length=self._capabilities.max_context_tokens,
                capabilities=self._capabilities,
            )
        ]

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return self._capabilities


def _serialize_request_for_cassette(request: ModelRequest) -> Dict[str, Any]:
    return _redact_obj(
        {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
            "tools": [t.name for t in request.tools] if request.tools else [],
            "temperature": request.temperature,
            "max_output_tokens": request.max_output_tokens,
        }
    )


class RecordingProvider(BaseProvider):
    """Wraps an LLMProvider and records request/event streams into a secret-redacted JSONL cassette."""

    def __init__(self, inner: LLMProvider, cassette_path: Path, name: str = "recording"):
        super().__init__(name=getattr(inner, "name", name))
        self.inner = inner
        self.cassette_path = Path(cassette_path)
        self.cassette_path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0

    def _append_entry(self, entry: Dict[str, Any]) -> None:
        safe_entry = _redact_obj(entry)
        line = redact_secrets(json.dumps(safe_entry, ensure_ascii=False)) + "\n"
        with open(self.cassette_path, "a", encoding="utf-8") as f:
            f.write(line)

    async def generate(self, request: ModelRequest) -> ModelResponse:
        seq = self._seq
        self._seq += 1
        req_payload = _serialize_request_for_cassette(request)
        try:
            response = await self.inner.generate(request)
        except Exception as e:
            self._append_entry(
                {
                    "seq": seq,
                    "mode": "generate",
                    "request": req_payload,
                    "error": redact_secrets(str(e)),
                    "error_type": type(e).__name__,
                }
            )
            raise

        self._append_entry(
            {
                "seq": seq,
                "mode": "generate",
                "request": req_payload,
                "response": response.model_dump(),
            }
        )
        return response

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelEvent]:
        seq = self._seq
        self._seq += 1
        req_payload = _serialize_request_for_cassette(request)
        recorded_events: List[Dict[str, Any]] = []

        try:
            async for event in self.inner.stream(request):
                recorded_events.append(event.model_dump())
                yield event
        except Exception as e:
            self._append_entry(
                {
                    "seq": seq,
                    "mode": "stream",
                    "request": req_payload,
                    "events": recorded_events,
                    "error": redact_secrets(str(e)),
                    "error_type": type(e).__name__,
                }
            )
            raise

        self._append_entry(
            {
                "seq": seq,
                "mode": "stream",
                "request": req_payload,
                "events": recorded_events,
            }
        )

    async def validate(self) -> ProviderHealth:
        return await self.inner.validate()

    async def list_models(self) -> List[ModelInfo]:
        return await self.inner.list_models()

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return self.inner.get_capabilities(model)

    async def aclose(self) -> None:
        if hasattr(self.inner, "aclose"):
            await self.inner.aclose()


class ReplayProvider(BaseProvider):
    """Replays recorded JSONL cassettes deterministically by sequence number."""

    is_replay: bool = True

    def __init__(
        self,
        cassette_path: Path,
        warn_on_divergence: bool = True,
        name: str = "replay",
    ):
        super().__init__(name=name, base_url="replay://cassette")
        self.cassette_path = Path(cassette_path)
        self.warn_on_divergence = warn_on_divergence
        self.warnings: List[str] = []
        self.requests: List[ModelRequest] = []
        self._entries = self._load_entries(self.cassette_path)
        self._cursor = 0
        self._capabilities = ModelCapabilities(
            tool_calling=True,
            streaming=True,
            parallel_tool_calls=True,
            max_context_tokens=128_000,
            max_output_tokens=4_096,
        )

    @staticmethod
    def _load_entries(path: Path) -> List[Dict[str, Any]]:
        if not path.is_file():
            raise FileNotFoundError(f"Replay cassette not found: {path}")
        entries: List[Dict[str, Any]] = []
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
        return entries

    def _check_divergence(self, seq: int, recorded_req: Dict[str, Any], actual_req: ModelRequest) -> None:
        if not self.warn_on_divergence or not recorded_req:
            return
        diffs: List[str] = []
        rec_msgs = recorded_req.get("messages", [])
        act_msgs = [m.model_dump() for m in actual_req.messages]
        if len(rec_msgs) != len(act_msgs):
            diffs.append(f"message count {len(act_msgs)} != recorded {len(rec_msgs)}")
        else:
            for i, (rm, am) in enumerate(zip(rec_msgs, act_msgs)):
                if rm.get("role") != am.get("role"):
                    diffs.append(f"msg[{i}] role '{am.get('role')}' != '{rm.get('role')}'")
                elif rm.get("role") != "system" and rm.get("content") != am.get("content"):
                    diffs.append(f"msg[{i}] content diverged")
        rec_tools = recorded_req.get("tools", [])
        act_tools = [t.name for t in actual_req.tools] if actual_req.tools else []
        if rec_tools != act_tools:
            diffs.append(f"tools {act_tools} != recorded {rec_tools}")

        if diffs:
            warning_msg = f"Replay seq={seq} prompt divergence: " + "; ".join(diffs)
            self.warnings.append(warning_msg)
            logger.warning(warning_msg)

    def _next_entry(self, request: ModelRequest) -> Dict[str, Any]:
        seq = self._cursor
        self._cursor += 1
        self.requests.append(request)
        if seq >= len(self._entries):
            raise RelayError(
                f"Replay cassette '{self.cassette_path.name}' exhausted at sequence {seq} "
                f"(recorded {len(self._entries)} entries)."
            )
        entry = self._entries[seq]
        self._check_divergence(seq, entry.get("request", {}), request)
        return entry

    @staticmethod
    def _raise_recorded_error(entry: Dict[str, Any]) -> None:
        err_msg = entry.get("error", "Recorded error")
        err_type = entry.get("error_type", "RelayError")
        if err_type == "RateLimitError":
            raise RateLimitError(err_msg)
        if err_type == "NetworkTimeoutError":
            raise NetworkTimeoutError(err_msg)
        if err_type == "AuthenticationError":
            raise AuthenticationError(err_msg)
        raise RelayError(err_msg)

    async def generate(self, request: ModelRequest) -> ModelResponse:
        entry = self._next_entry(request)
        if "error" in entry:
            self._raise_recorded_error(entry)
        if "response" in entry:
            return ModelResponse.model_validate(entry["response"])

        # Reconstruct ModelResponse from recorded stream events
        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []
        usage: Optional[UsageInfo] = None
        finish_reason = "stop"
        for ev_dict in entry.get("events", []):
            ev = ModelEvent.model_validate(ev_dict)
            if ev.event_type == "text_delta" and ev.text_delta:
                text_parts.append(ev.text_delta)
            elif ev.event_type == "tool_call_delta" and ev.tool_call:
                tool_calls.append(ev.tool_call)
            elif ev.event_type == "usage" and ev.usage:
                usage = ev.usage
            elif ev.event_type == "completion" and ev.finish_reason:
                finish_reason = ev.finish_reason

        return ModelResponse(
            content="".join(text_parts),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            model=request.model or entry.get("request", {}).get("model", "replay-model"),
            provider=self.name,
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelEvent]:
        entry = self._next_entry(request)
        if "events" in entry:
            for ev_dict in entry["events"]:
                yield ModelEvent.model_validate(ev_dict)
            if "error" in entry:
                self._raise_recorded_error(entry)
            return

        if "error" in entry:
            self._raise_recorded_error(entry)

        resp = ModelResponse.model_validate(entry["response"])
        if resp.content:
            yield ModelEvent(event_type="text_delta", text_delta=resp.content)
        for tc in resp.tool_calls:
            yield ModelEvent(event_type="tool_call_delta", tool_call=tc)
        if resp.usage is not None:
            yield ModelEvent(event_type="usage", usage=resp.usage)
        yield ModelEvent(event_type="completion", finish_reason=resp.finish_reason, usage=resp.usage)

    async def validate(self) -> ProviderHealth:
        return ProviderHealth(
            healthy=True,
            provider=self.name,
            message=f"Replay cassette loaded ({len(self._entries)} turns).",
            models=["replay-model"],
        )

    async def list_models(self) -> List[ModelInfo]:
        return [ModelInfo(id="replay-model", name="Replay Model", capabilities=self._capabilities)]

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return self._capabilities
