"""OpenAI-compatible base adapter used by Groq, OpenRouter, OpenAI, and Gemini."""

import asyncio
import json
from typing import Any, AsyncIterator, Dict, List, Optional
from openai import AsyncOpenAI
import httpx

from Relay.providers.base import (
    BaseProvider,
    ModelCapabilities,
    ModelEvent,
    ModelInfo,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ProviderHealth,
    ToolCall,
    UsageInfo,
    strip_reasoning_blocks,
)
from Relay.providers.capabilities import CapabilityRegistry
from Relay.providers.text_tool_protocol import (
    parse_text_tool_calls,
    rewrite_request_for_text_tools,
    should_use_text_tool_fallback,
)
from Relay.utils.errors import AuthenticationError, RateLimitError, NetworkTimeoutError, RelayError


def _safe_int(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    if isinstance(val, (int, float)):
        return int(val)
    return 0


def _extract_detail_int(obj: Any, attr: str, nested_key: str) -> int:
    details = obj.get(attr) if isinstance(obj, dict) else getattr(obj, attr, None)
    if details is None:
        return 0
    val = details.get(nested_key) if isinstance(details, dict) else getattr(details, nested_key, None)
    return _safe_int(val)


def _parse_openai_usage(usage_obj: Any) -> UsageInfo:
    prompt_tokens = _safe_int(usage_obj.get("prompt_tokens") if isinstance(usage_obj, dict) else getattr(usage_obj, "prompt_tokens", 0))
    completion_tokens = _safe_int(usage_obj.get("completion_tokens") if isinstance(usage_obj, dict) else getattr(usage_obj, "completion_tokens", 0))
    raw_total = usage_obj.get("total_tokens") if isinstance(usage_obj, dict) else getattr(usage_obj, "total_tokens", None)
    total_tokens = _safe_int(raw_total) if raw_total is not None else (prompt_tokens + completion_tokens)
    cached_tokens = _extract_detail_int(usage_obj, "prompt_tokens_details", "cached_tokens")
    if cached_tokens == 0:
        cached_tokens = _safe_int(usage_obj.get("cached_tokens") if isinstance(usage_obj, dict) else getattr(usage_obj, "cached_tokens", 0))
    reasoning_tokens = _extract_detail_int(usage_obj, "completion_tokens_details", "reasoning_tokens")
    return UsageInfo(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cached_tokens=cached_tokens,
        reasoning_tokens=reasoning_tokens,
        estimated=False,
    )


class OpenAICompatibleProvider(BaseProvider):
    """Base provider handling any endpoint conforming to the OpenAI Chat Completions API."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: Optional[str] = None,
        default_headers: Optional[Dict[str, str]] = None,
        timeout: float = 60.0,
        text_tool_fallback: bool = True,
    ):
        super().__init__(name=name, base_url=base_url, api_key=api_key, timeout=timeout)
        self.default_headers = default_headers or {}
        self.capabilities_registry = CapabilityRegistry()
        self.text_tool_fallback = text_tool_fallback
        self._client: Optional[AsyncOpenAI] = None

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                base_url=self.base_url,
                api_key=self.api_key or "missing-key",
                default_headers=self.default_headers,
                timeout=httpx.Timeout(self.timeout, connect=10.0),
            )
        return self._client

    async def aclose(self) -> None:
        """Close the AsyncOpenAI httpx pool while the active event loop is still running."""
        if self._client is not None:
            client = self._client
            self._client = None
            try:
                await client.close()
                # Allow Windows ProactorEventLoop TLS transport callbacks to finish before loop teardown
                await asyncio.sleep(0.05)
            except Exception:
                pass

    def _convert_messages(
        self,
        messages: List[ModelMessage],
        supports_system_prompt: bool = True,
    ) -> List[Dict[str, Any]]:
        normalized_msgs = list(messages)
        if not supports_system_prompt:
            sys_parts = [m.content for m in normalized_msgs if m.role == "system" and m.content]
            non_sys = [m for m in normalized_msgs if m.role != "system"]
            if sys_parts:
                sys_blob = "\n\n".join(sys_parts)
                first_user = next((i for i, m in enumerate(non_sys) if m.role == "user"), None)
                if first_user is not None:
                    orig = non_sys[first_user]
                    non_sys[first_user] = orig.model_copy(
                        update={"content": f"{sys_blob}\n\n{orig.content}".strip()}
                    )
                else:
                    non_sys.insert(0, ModelMessage(role="user", content=sys_blob))
            normalized_msgs = non_sys

        payload = []
        for m in normalized_msgs:
            content_val = strip_reasoning_blocks(m.content) if m.role == "assistant" else m.content
            msg_dict: Dict[str, Any] = {"role": m.role, "content": content_val}
            if m.role == "tool" and m.tool_call_id:
                msg_dict["tool_call_id"] = m.tool_call_id
            if m.role == "assistant" and m.tool_calls:
                msg_dict["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        },
                    }
                    for tc in m.tool_calls
                ]
            payload.append(msg_dict)
        return payload

    def _prepare_text_tool_request(self, request: ModelRequest) -> tuple[ModelRequest, bool]:
        caps = self.get_capabilities(request.model)
        use_fallback = should_use_text_tool_fallback(
            caps,
            request.tools,
            enabled=getattr(self, "text_tool_fallback", True),
        )
        if not use_fallback:
            return request, False
        rewritten = rewrite_request_for_text_tools(
            request,
            supports_system_prompt=(caps.supports_system_prompt is not False),
        )
        return rewritten, True

    def _convert_tools(self, tools: Optional[List[Any]]) -> Optional[List[Dict[str, Any]]]:
        if not tools:
            return None
        sorted_tools = sorted(tools, key=lambda t: t.name)
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": json.loads(json.dumps(t.parameters, sort_keys=True)),
                },
            }
            for t in sorted_tools
        ]

    def _build_chat_kwargs(self, request: ModelRequest, stream: bool = False) -> Dict[str, Any]:
        caps = self.get_capabilities(request.model)
        messages = self._convert_messages(
            request.messages,
            supports_system_prompt=(caps.supports_system_prompt is not False),
        )
        tools = self._convert_tools(request.tools)

        kwargs: Dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "timeout": request.timeout or self.timeout,
        }
        if stream:
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}
        if tools:
            kwargs["tools"] = tools
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if request.max_output_tokens is not None:
            kwargs["max_tokens"] = request.max_output_tokens
        return kwargs

    async def generate(self, request: ModelRequest) -> ModelResponse:
        client = self._get_client()
        eff_req, use_text_tools = self._prepare_text_tool_request(request)
        kwargs = self._build_chat_kwargs(eff_req, stream=False)

        try:
            res = await client.chat.completions.create(**kwargs)
        except Exception as e:
            self._handle_api_error(e)

        choice = res.choices[0]
        content = choice.message.content or ""
        tool_calls = []

        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                tool_calls.append(
                    ToolCall(
                        id=tc.id or "",
                        name=tc.function.name,
                        arguments=tc.function.arguments or "{}",
                    )
                )

        if use_text_tools and not tool_calls and content:
            content, tool_calls = parse_text_tool_calls(content)

        usage = None
        if getattr(res, "usage", None):
            usage = _parse_openai_usage(res.usage)

        return ModelResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=("tool_calls" if (use_text_tools and tool_calls) else (choice.finish_reason or "stop")),
            usage=usage,
            model=request.model,
            provider=self.name,
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelEvent]:
        client = self._get_client()
        eff_req, use_text_tools = self._prepare_text_tool_request(request)
        kwargs = self._build_chat_kwargs(eff_req, stream=True)

        try:
            stream = await client.chat.completions.create(**kwargs)
        except Exception as e:
            self._handle_api_error(e)

        # Buffers for accumulating streaming tool call arguments
        accumulated_tools: Dict[int, Dict[str, str]] = {}
        accumulated_text: List[str] = []
        finish_reason = "stop"
        latest_usage: Optional[UsageInfo] = None

        try:
            async for chunk in stream:
                # Check for usage in chunk
                if getattr(chunk, "usage", None):
                    latest_usage = _parse_openai_usage(chunk.usage)
                    yield ModelEvent(
                        event_type="usage",
                        usage=latest_usage,
                    )

                if not chunk.choices:
                    continue

                choice = chunk.choices[0]
                if choice.finish_reason:
                    finish_reason = choice.finish_reason

                delta = choice.delta
                if delta.content:
                    if use_text_tools:
                        accumulated_text.append(delta.content)
                    else:
                        yield ModelEvent(event_type="text_delta", text_delta=delta.content)

                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index if tc_delta.index is not None else 0
                        if idx not in accumulated_tools:
                            accumulated_tools[idx] = {
                                "id": tc_delta.id or "",
                                "name": tc_delta.function.name or "" if tc_delta.function else "",
                                "arguments": "",
                            }
                        else:
                            if tc_delta.id and not accumulated_tools[idx]["id"]:
                                accumulated_tools[idx]["id"] = tc_delta.id
                            if tc_delta.function and tc_delta.function.name and not accumulated_tools[idx]["name"]:
                                accumulated_tools[idx]["name"] = tc_delta.function.name

                        if tc_delta.function and tc_delta.function.arguments:
                            accumulated_tools[idx]["arguments"] += tc_delta.function.arguments
        finally:
            if hasattr(stream, "close"):
                await stream.close()

        if use_text_tools:
            clean_text, parsed_calls = parse_text_tool_calls("".join(accumulated_text))
            if clean_text:
                yield ModelEvent(event_type="text_delta", text_delta=clean_text)
            for tc in parsed_calls:
                yield ModelEvent(event_type="tool_call_delta", tool_call=tc)
            if parsed_calls and finish_reason == "stop":
                finish_reason = "tool_calls"

        # Emit assembled native tool calls
        for idx in sorted(accumulated_tools.keys()):
            tool_data = accumulated_tools[idx]
            yield ModelEvent(
                event_type="tool_call_delta",
                tool_call=ToolCall(
                    id=tool_data["id"] or f"call_{idx}",
                    name=tool_data["name"],
                    arguments=tool_data["arguments"] or "{}",
                ),
            )

        yield ModelEvent(event_type="completion", finish_reason=finish_reason, usage=latest_usage)

    async def validate(self) -> ProviderHealth:
        """Validate connectivity and authentication."""
        client = self._get_client()
        try:
            # Simple non-destructive models probe
            models = await client.models.list()
            model_ids = [m.id for m in models.data][:10] if models and models.data else []
            return ProviderHealth(
                healthy=True,
                provider=self.name,
                message="Provider credentials and connectivity verified.",
                models=model_ids,
            )
        except Exception as e:
            return ProviderHealth(
                healthy=False,
                provider=self.name,
                message=f"Validation failed: {e}",
            )

    async def list_models(self) -> List[ModelInfo]:
        client = self._get_client()
        try:
            models = await client.models.list()
            result: List[ModelInfo] = []
            for m in (models.data or []):
                raw_meta: Dict[str, Any] = {}
                if hasattr(m, "model_dump"):
                    raw_meta = m.model_dump()
                elif isinstance(m, dict):
                    raw_meta = dict(m)
                extra = getattr(m, "model_extra", None)
                if isinstance(extra, dict):
                    for k, v in extra.items():
                        raw_meta.setdefault(k, v)

                caps = self.capabilities_registry.register_from_metadata(
                    provider=self.name,
                    model_id=m.id,
                    metadata=raw_meta,
                )
                result.append(
                    ModelInfo(
                        id=m.id,
                        name=str(raw_meta.get("name") or m.id),
                        context_length=caps.max_context_tokens,
                        capabilities=caps,
                        description=raw_meta.get("description"),
                    )
                )
            return result
        except Exception:
            return []

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return self.capabilities_registry.get_capabilities(model, provider=self.name)

    def _handle_api_error(self, e: Exception) -> None:
        err_msg = str(e).lower()
        details: Dict[str, Any] = {}
        resp = getattr(e, "response", None)
        headers = getattr(resp, "headers", None) if resp is not None else None
        if headers:
            ra = headers.get("retry-after") or headers.get("Retry-After")
            if ra is not None:
                try:
                    details["retry_after"] = float(ra)
                except ValueError:
                    pass
        if "auth" in err_msg or "unauthorized" in err_msg or "api key" in err_msg or "401" in err_msg:
            raise AuthenticationError(f"Authentication failed for {self.name}: {e}")
        if "rate limit" in err_msg or "429" in err_msg:
            raise RateLimitError(f"Rate limit exceeded for {self.name}: {e}", details=details)
        if "timeout" in err_msg:
            raise NetworkTimeoutError(f"Network timeout contacting {self.name}: {e}")
        raise RelayError(f"Error calling {self.name} provider: {e}")
