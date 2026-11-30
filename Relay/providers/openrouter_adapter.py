"""OpenRouter provider adapter (Section 6.2)."""

from typing import Any, Dict, Optional

from Relay.providers.base import ModelRequest
from Relay.providers.openai_compatible import OpenAICompatibleProvider


class OpenRouterProvider(OpenAICompatibleProvider):
    """Adapter for OpenRouter API with attribution headers, sticky session routing, and caching."""

    DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        prompt_caching: bool = True,
    ):
        headers = {
            "HTTP-Referer": "https://github.com/relay-agent/relay",
            "X-Title": "Relay Coding Agent",
        }
        super().__init__(
            name="openrouter",
            base_url=base_url or self.DEFAULT_BASE_URL,
            api_key=api_key,
            default_headers=headers,
            timeout=timeout,
        )
        self.prompt_caching = prompt_caching

    @staticmethod
    def _attach_cache_control(msg: Dict[str, Any]) -> bool:
        """Convert string message content into a multipart text block with cache_control."""
        content = msg.get("content")
        if isinstance(content, str) and content:
            msg["content"] = [
                {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
            ]
            return True
        if isinstance(content, list) and content:
            last_block = dict(content[-1])
            last_block["cache_control"] = {"type": "ephemeral"}
            content[-1] = last_block
            return True
        return False

    def _uses_explicit_cache_control(self, model: str) -> bool:
        if not self.prompt_caching:
            return False
        low = (model or "").strip().lower()
        if low.startswith("anthropic/"):
            return True
        return self.get_capabilities(model).is_supported("supports_prompt_caching_explicit")

    def _build_chat_kwargs(self, request: ModelRequest, stream: bool = False) -> Dict[str, Any]:
        kwargs = super()._build_chat_kwargs(request, stream=stream)

        session_id = request.provider_options.get("session_id")
        if session_id:
            extra_body = dict(kwargs.get("extra_body") or {})
            extra_body["session_id"] = str(session_id)
            kwargs["extra_body"] = extra_body

        if self._uses_explicit_cache_control(request.model):
            messages = kwargs.get("messages") or []
            breakpoints_used = 0
            # Breakpoint 1: system message
            for msg in messages:
                if msg.get("role") == "system" and breakpoints_used < 4:
                    if self._attach_cache_control(msg):
                        breakpoints_used += 1
                    break

            # Breakpoint 2: latest stable user/assistant message before the trailing turn
            non_sys_indices = [i for i, m in enumerate(messages) if m.get("role") != "system"]
            if len(non_sys_indices) >= 2 and breakpoints_used < 4:
                for idx in reversed(non_sys_indices[:-1]):
                    target_msg = messages[idx]
                    if target_msg.get("role") in ("user", "assistant") and target_msg.get("content"):
                        if self._attach_cache_control(target_msg):
                            breakpoints_used += 1
                        break

        return kwargs
