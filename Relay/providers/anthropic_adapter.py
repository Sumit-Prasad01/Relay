"""Anthropic Messages API provider adapter (Section 6.2)."""

import json
from typing import Any, AsyncIterator, Dict, List, Optional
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


class AnthropicProvider(BaseProvider):
    """Adapter for native Anthropic Messages API."""

    DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
    API_VERSION = "2026-10-21"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        prompt_caching: bool = True,
        text_tool_fallback: bool = True,
    ):
        super().__init__(name="anthropic", base_url=base_url or self.DEFAULT_BASE_URL, api_key=api_key, timeout=timeout)
        self.capabilities_registry = CapabilityRegistry()
        self.prompt_caching = prompt_caching
        self.text_tool_fallback = text_tool_fallback

    def _headers(self) -> Dict[str, str]:
        return {
            "x-api-key": self.api_key or "",
            "anthropic-version": self.API_VERSION,
            "content-type": "application/json",
        }

    @staticmethod
    def _attach_cache_control(msg: Dict[str, Any]) -> None:
        """Attach Anthropic ephemeral cache_control to a message's last content block."""
        content = msg.get("content")
        if isinstance(content, str):
            msg["content"] = [
                {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
            ]
        elif isinstance(content, list) and content:
            last_block = dict(content[-1])
            last_block["cache_control"] = {"type": "ephemeral"}
            content[-1] = last_block

    @staticmethod
    def _to_blocks(content: Any) -> List[Dict[str, Any]]:
        if isinstance(content, list):
            return list(content)
        if isinstance(content, str) and content:
            return [{"type": "text", "text": content}]
        return []

    def _convert_request(self, request: ModelRequest) -> Dict[str, Any]:
        caps = self.get_capabilities(request.model)
        supports_sys = caps.supports_system_prompt is not False
        strict_alt = caps.requires_strict_alternation is not False

        system_prompts = []
        messages_payload: List[Dict[str, Any]] = []

        def _append_normalized(role: str, content: Any, is_tool_result: bool = False) -> None:
            if strict_alt and messages_payload and messages_payload[-1]["role"] == role:
                prev_c = messages_payload[-1]["content"]
                prev_is_tool = isinstance(prev_c, list) and any(
                    isinstance(b, dict) and b.get("type") == "tool_result" for b in prev_c
                )
                # Merge consecutive same-role messages (coalescing tool_results with tool_results,
                # and plain text user/assistant turns together, without folding trailing user turns into tool_result)
                if (is_tool_result and prev_is_tool) or (not is_tool_result and not prev_is_tool):
                    prev_blocks = self._to_blocks(prev_c)
                    new_blocks = self._to_blocks(content)
                    merged = prev_blocks + new_blocks
                    if merged:
                        messages_payload[-1]["content"] = merged
                    return
            messages_payload.append({"role": role, "content": content})

        for m in request.messages:
            if m.role == "system":
                if supports_sys:
                    if m.content:
                        system_prompts.append(m.content)
                elif m.content:
                    _append_normalized("user", f"[System Instructions]\n{m.content}")
            elif m.role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id or "",
                    "content": m.content,
                }
                _append_normalized("user", [block], is_tool_result=True)
            elif m.role == "assistant" and m.tool_calls:
                content_blocks: List[Dict[str, Any]] = []
                clean_text = strip_reasoning_blocks(m.content)
                if clean_text:
                    content_blocks.append({"type": "text", "text": clean_text})
                for tc in m.tool_calls:
                    content_blocks.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.parsed_arguments(),
                    })
                _append_normalized("assistant", content_blocks)
            elif m.role == "assistant":
                clean_text = strip_reasoning_blocks(m.content)
                if clean_text:
                    _append_normalized(m.role, clean_text)
            else:
                _append_normalized(m.role, m.content)

        use_explicit_cache = self.prompt_caching and caps.is_supported("supports_prompt_caching_explicit")
        breakpoints_used = 0

        payload: Dict[str, Any] = {
            "model": request.model,
            "messages": messages_payload,
            "max_tokens": request.max_output_tokens or 4096,
        }
        if system_prompts:
            joined_system = "\n\n".join(system_prompts)
            if use_explicit_cache and breakpoints_used < 4:
                payload["system"] = [
                    {
                        "type": "text",
                        "text": joined_system,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
                breakpoints_used += 1
            else:
                payload["system"] = joined_system
        if request.temperature is not None:
            payload["temperature"] = request.temperature

        if request.tools:
            sorted_tools = sorted(request.tools, key=lambda t: t.name)
            tools_payload = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": json.loads(json.dumps(t.parameters, sort_keys=True)),
                }
                for t in sorted_tools
            ]
            if use_explicit_cache and breakpoints_used < 4:
                tools_payload[-1]["cache_control"] = {"type": "ephemeral"}
                breakpoints_used += 1
            payload["tools"] = tools_payload

        # Breakpoint on last stable message block (before the trailing volatile message)
        if use_explicit_cache and breakpoints_used < 4 and len(messages_payload) >= 2:
            self._attach_cache_control(messages_payload[-2])
            breakpoints_used += 1

        return payload

    async def generate(self, request: ModelRequest) -> ModelResponse:
        caps = self.get_capabilities(request.model)
        use_text_tools = should_use_text_tool_fallback(
            caps, request.tools, enabled=getattr(self, "text_tool_fallback", True)
        )
        eff_req = (
            rewrite_request_for_text_tools(request, supports_system_prompt=(caps.supports_system_prompt is not False))
            if use_text_tools
            else request
        )
        url = f"{self.base_url.rstrip('/')}/messages"
        payload = self._convert_request(eff_req)

        async with httpx.AsyncClient(timeout=request.timeout or self.timeout) as client:
            try:
                res = await client.post(url, headers=self._headers(), json=payload)
            except httpx.TimeoutException as e:
                raise NetworkTimeoutError(f"Timeout calling Anthropic: {e}")
            except Exception as e:
                raise RelayError(f"Error connecting to Anthropic: {e}")

            if res.status_code != 200:
                self._handle_http_error(res.status_code, res.text, headers=res.headers)

            data = res.json()

        content_parts = []
        tool_calls: List[ToolCall] = []

        for block in data.get("content", []):
            if block.get("type") == "text":
                content_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.get("id", ""),
                        name=block.get("name", ""),
                        arguments=json.dumps(block.get("input", {})),
                    )
                )

        content = "".join(content_parts)
        if use_text_tools and not tool_calls and content:
            content, tool_calls = parse_text_tool_calls(content)

        usage = None
        if "usage" in data:
            usage = self._parse_usage(data["usage"])

        return ModelResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=("tool_calls" if (use_text_tools and tool_calls) else data.get("stop_reason", "stop")),
            usage=usage,
            model=request.model,
            provider="anthropic",
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelEvent]:
        caps = self.get_capabilities(request.model)
        use_text_tools = should_use_text_tool_fallback(
            caps, request.tools, enabled=getattr(self, "text_tool_fallback", True)
        )
        eff_req = (
            rewrite_request_for_text_tools(request, supports_system_prompt=(caps.supports_system_prompt is not False))
            if use_text_tools
            else request
        )
        url = f"{self.base_url.rstrip('/')}/messages"
        payload = self._convert_request(eff_req)
        payload["stream"] = True

        async with httpx.AsyncClient(timeout=request.timeout or self.timeout) as client:
            try:
                async with client.stream("POST", url, headers=self._headers(), json=payload) as response:
                    if response.status_code != 200:
                        err_body = await response.aread()
                        self._handle_http_error(response.status_code, err_body.decode(), headers=response.headers)

                    current_tool_id = ""
                    current_tool_name = ""
                    tool_arg_chunks: List[str] = []
                    accumulated_text: List[str] = []
                    stream_usage_raw: Dict[str, int] = {}
                    final_usage: Optional[UsageInfo] = None
                    finish_reason = "stop"

                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        raw_data = line[6:].strip()
                        if raw_data == "[DONE]":
                            break
                        try:
                            event = json.loads(raw_data)
                        except json.JSONDecodeError:
                            continue

                        event_type = event.get("type")

                        if event_type == "message_start":
                            msg_usage = event.get("message", {}).get("usage") or {}
                            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                                if k in msg_usage and msg_usage[k] is not None:
                                    stream_usage_raw[k] = int(msg_usage[k])

                        elif event_type == "content_block_start":
                            block = event.get("content_block", {})
                            if block.get("type") == "tool_use":
                                current_tool_id = block.get("id", "")
                                current_tool_name = block.get("name", "")
                                tool_arg_chunks = []

                        elif event_type == "content_block_delta":
                            delta = event.get("delta", {})
                            if delta.get("type") == "text_delta":
                                txt = delta.get("text", "")
                                if use_text_tools:
                                    accumulated_text.append(txt)
                                else:
                                    yield ModelEvent(event_type="text_delta", text_delta=txt)
                            elif delta.get("type") == "input_json_delta":
                                tool_arg_chunks.append(delta.get("partial_json", ""))

                        elif event_type == "content_block_stop":
                            if current_tool_name:
                                yield ModelEvent(
                                    event_type="tool_call_delta",
                                    tool_call=ToolCall(
                                        id=current_tool_id,
                                        name=current_tool_name,
                                        arguments="".join(tool_arg_chunks) or "{}",
                                    ),
                                )
                                current_tool_name = ""
                                current_tool_id = ""
                                tool_arg_chunks = []

                        elif event_type == "message_delta":
                            delta_meta = event.get("delta", {})
                            if delta_meta.get("stop_reason"):
                                finish_reason = delta_meta["stop_reason"]
                            usage_data = event.get("usage")
                            if usage_data:
                                for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                                    if k in usage_data and usage_data[k] is not None:
                                        stream_usage_raw[k] = int(usage_data[k])
                                final_usage = self._parse_usage(stream_usage_raw)
                                yield ModelEvent(
                                    event_type="usage",
                                    usage=final_usage,
                                )

                    if use_text_tools:
                        clean_text, parsed_calls = parse_text_tool_calls("".join(accumulated_text))
                        if clean_text:
                            yield ModelEvent(event_type="text_delta", text_delta=clean_text)
                        for tc in parsed_calls:
                            yield ModelEvent(event_type="tool_call_delta", tool_call=tc)
                        if parsed_calls and finish_reason in ("stop", "end_turn"):
                            finish_reason = "tool_calls"

                    if final_usage is None and stream_usage_raw:
                        final_usage = self._parse_usage(stream_usage_raw)
                        yield ModelEvent(event_type="usage", usage=final_usage)
            except httpx.TimeoutException as e:
                raise NetworkTimeoutError(f"Timeout streaming from Anthropic: {e}")

        yield ModelEvent(event_type="completion", finish_reason=finish_reason, usage=final_usage)

    async def validate(self) -> ProviderHealth:
        if not self.api_key:
            return ProviderHealth(healthy=False, provider="anthropic", message="API key is missing.")
        # Minimal probe
        try:
            req = ModelRequest(
                model="claude-3-5-haiku-20241022",
                messages=[ModelMessage(role="user", content="ping")],
                max_output_tokens=1,
            )
            await self.generate(req)
            return ProviderHealth(
                healthy=True,
                provider="anthropic",
                message="Anthropic API credentials verified.",
                models=["claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022", "claude-3-opus-20240229"],
            )
        except Exception as e:
            return ProviderHealth(healthy=False, provider="anthropic", message=str(e))

    async def list_models(self) -> List[ModelInfo]:
        if self.api_key:
            url = f"{self.base_url.rstrip('/')}/models"
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    res = await client.get(url, headers=self._headers())
                    if res.status_code == 200:
                        data = res.json()
                        discovered: List[ModelInfo] = []
                        for item in data.get("data", []):
                            m_id = item.get("id")
                            if not m_id:
                                continue
                            caps = self.capabilities_registry.register_from_metadata(
                                provider="anthropic",
                                model_id=m_id,
                                metadata=item,
                            )
                            discovered.append(
                                ModelInfo(
                                    id=m_id,
                                    name=item.get("display_name") or m_id,
                                    context_length=caps.max_context_tokens,
                                    capabilities=caps,
                                )
                            )
                        if discovered:
                            return discovered
            except Exception:
                pass

        return [
            ModelInfo(
                id="claude-3-5-sonnet-20241022",
                name="Claude 3.5 Sonnet",
                context_length=self.get_capabilities("claude-3-5-sonnet-20241022").max_context_tokens,
                capabilities=self.get_capabilities("claude-3-5-sonnet-20241022"),
            ),
            ModelInfo(
                id="claude-3-5-haiku-20241022",
                name="Claude 3.5 Haiku",
                context_length=self.get_capabilities("claude-3-5-haiku-20241022").max_context_tokens,
                capabilities=self.get_capabilities("claude-3-5-haiku-20241022"),
            ),
            ModelInfo(
                id="claude-3-opus-20240229",
                name="Claude 3 Opus",
                context_length=self.get_capabilities("claude-3-opus-20240229").max_context_tokens,
                capabilities=self.get_capabilities("claude-3-opus-20240229"),
            ),
        ]

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return self.capabilities_registry.get_capabilities(model, provider="anthropic")

    @staticmethod
    def _parse_usage(usage_data: Dict[str, Any]) -> UsageInfo:
        input_tokens = int(usage_data.get("input_tokens", 0) or 0)
        cache_read = int(usage_data.get("cache_read_input_tokens", 0) or 0)
        cache_create = int(usage_data.get("cache_creation_input_tokens", 0) or 0)
        output_tokens = int(usage_data.get("output_tokens", 0) or 0)
        prompt_tokens = input_tokens + cache_read + cache_create
        return UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=output_tokens,
            total_tokens=prompt_tokens + output_tokens,
            cached_tokens=cache_read,
            cache_creation_tokens=cache_create,
            estimated=False,
        )

    def _handle_http_error(self, status: int, text: str, headers: Optional[Any] = None) -> None:
        if status in (401, 403):
            raise AuthenticationError(f"Anthropic authentication failed ({status}): {text}")
        if status == 429:
            details: Dict[str, Any] = {}
            if headers:
                ra = headers.get("retry-after") or headers.get("Retry-After")
                if ra is not None:
                    try:
                        details["retry_after"] = float(ra)
                    except ValueError:
                        pass
            raise RateLimitError(f"Anthropic rate limit reached ({status}): {text}", details=details)
        raise RelayError(f"Anthropic API returned error ({status}): {text}")
