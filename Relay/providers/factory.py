"""Provider factory (Section 6)."""

from typing import Any, Dict, Optional
from Relay.config.schemas import ProviderConfig
from Relay.config.secrets import SecretManager
from Relay.providers.base import LLMProvider, ModelCapabilities
from Relay.providers.registry import ProviderRegistry


def create_provider(
    name: str,
    config: Optional[ProviderConfig] = None,
    api_key: Optional[str] = None,
    capability_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> LLMProvider:
    """Instantiate a provider adapter with configured secrets, base URL, and capability overrides."""
    provider_cls = ProviderRegistry.get(name)
    resolved_api_key = api_key

    # Retrieve secret from config credential_ref or SecretManager if not passed directly
    if not resolved_api_key:
        ref = config.credential_ref if config and config.credential_ref else f"relay/{name.lower()}"
        resolved_api_key = SecretManager.get_credential(ref)

    base_url = config.base_url if config and config.base_url else None
    timeout = config.timeout_seconds if config and config.timeout_seconds else 60.0

    provider = provider_cls(
        api_key=resolved_api_key,
        base_url=base_url,
        timeout=timeout,
    )
    if config and hasattr(provider, "prompt_caching"):
        provider.prompt_caching = config.prompt_caching
    if config and hasattr(provider, "text_tool_fallback"):
        provider.text_tool_fallback = config.text_tool_fallback

    reg = getattr(provider, "capabilities_registry", None)
    if reg is not None:
        if isinstance(capability_overrides, dict):
            for model_key, cap_dict in capability_overrides.items():
                if isinstance(cap_dict, dict):
                    reg._user_overrides[str(model_key).strip().lower()] = ModelCapabilities.model_validate(cap_dict)
        if config and isinstance(config.options, dict):
            raw_caps = config.options.get("model_capabilities")
            if isinstance(raw_caps, dict):
                for model_key, cap_dict in raw_caps.items():
                    if isinstance(cap_dict, dict):
                        reg._user_overrides[str(model_key).strip().lower()] = ModelCapabilities.model_validate(cap_dict)
    return provider
