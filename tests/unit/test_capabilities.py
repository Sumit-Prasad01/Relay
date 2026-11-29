from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from Relay.config.schemas import ProviderConfig
from Relay.providers.anthropic_adapter import AnthropicProvider
from Relay.providers.base import ModelCapabilities
from Relay.providers.capabilities import CapabilityRegistry
from Relay.providers.factory import create_provider
from Relay.providers.ollama_adapter import OllamaProvider
from Relay.providers.openrouter_adapter import OpenRouterProvider


def test_known_capabilities():
    registry = CapabilityRegistry()

    groq_caps = registry.get_capabilities("llama-3.3-70b-versatile")
    assert groq_caps.tool_calling is True
    assert groq_caps.streaming is True
    assert groq_caps.status_of("tool_calling") == "supported"
    assert groq_caps.status_of("vision") == "unsupported"
    assert groq_caps.max_context_tokens == 128000

    openai_caps = registry.get_capabilities("gpt-4o")
    assert openai_caps.tool_calling is True
    assert openai_caps.vision is True
    assert openai_caps.parallel_tool_calls is True

    anthropic_caps = registry.get_capabilities("claude-3-5-sonnet-20241022")
    assert anthropic_caps.tool_calling is True
    assert anthropic_caps.max_context_tokens == 200000

    ollama_caps = registry.get_capabilities("qwen2.5-coder")
    assert ollama_caps.tool_calling is True


def test_user_override_exact_and_glob():
    custom_override = {
        "custom-model": ModelCapabilities(
            tool_calling=True,
            streaming=True,
            max_context_tokens=65536,
        ),
        "openrouter/acme/*": ModelCapabilities(
            tool_calling=False,
            streaming=True,
        ),
    }
    registry = CapabilityRegistry(user_overrides=custom_override)

    caps = registry.get_capabilities("custom-model")
    assert caps.tool_calling is True
    assert caps.status_of("tool_calling") == "supported"
    assert caps.status_of("vision") == "unknown"
    assert caps.max_context_tokens == 65536
    assert caps.source == "user_override"

    glob_caps = registry.get_capabilities("acme/reasoner-v1", provider="openrouter")
    assert glob_caps.status_of("tool_calling") == "unsupported"
    assert glob_caps.source == "user_override"


def test_unknown_model_fallback_accurately_marks_unknown():
    registry = CapabilityRegistry()
    caps = registry.get_capabilities("unknown-future-model-v9")
    assert caps.tool_calling is None
    assert caps.status_of("tool_calling") == "unknown"
    assert caps.status_of("streaming") == "unknown"
    assert caps.status_of("vision") == "unknown"
    assert caps.max_context_tokens is None
    assert caps.source == "unknown"

    # With provider context, transport streaming is known while model-level tool support stays unknown
    p_caps = registry.get_capabilities("unknown-custom-gguf", provider="ollama")
    assert p_caps.status_of("streaming") == "supported"
    assert p_caps.status_of("tool_calling") == "unknown"
    assert p_caps.source == "provider_default"


def test_dynamic_family_rules_cover_unlisted_model_versions():
    registry = CapabilityRegistry()

    gpt41 = registry.get_capabilities("gpt-4.1-mini", provider="openai")
    assert gpt41.status_of("tool_calling") == "supported"
    assert gpt41.status_of("structured_output") == "supported"
    assert gpt41.status_of("vision") == "unknown"
    assert gpt41.source == "family_rule"

    o4 = registry.get_capabilities("o4-mini", provider="openai")
    assert o4.status_of("reasoning_controls") == "supported"
    assert o4.status_of("tool_calling") == "supported"

    claude4 = registry.get_capabilities("anthropic/claude-sonnet-4-5", provider="openrouter")
    assert claude4.status_of("tool_calling") == "supported"
    assert claude4.status_of("vision") == "supported"

    gemini25 = registry.get_capabilities("gemini-2.5-pro", provider="gemini")
    assert gemini25.status_of("tool_calling") == "supported"
    assert gemini25.status_of("structured_output") == "supported"

    qwen3 = registry.get_capabilities("qwen3-coder:30b", provider="ollama")
    assert qwen3.status_of("tool_calling") == "supported"

    ds_r1 = registry.get_capabilities("deepseek-r1:14b", provider="ollama")
    assert ds_r1.status_of("reasoning_controls") == "supported"
    assert ds_r1.status_of("tool_calling") == "unknown"


@pytest.mark.asyncio
async def test_openrouter_list_models_ingests_dynamic_capabilities():
    provider = OpenRouterProvider(api_key="sk-or-test")

    m_supported = SimpleNamespace(
        id="vendor/smart-coder",
        name="Smart Coder",
        model_extra={
            "context_length": 131072,
            "supported_parameters": ["tools", "structured_outputs", "reasoning"],
            "architecture": {"input_modalities": ["text", "image"]},
            "top_provider": {"max_completion_tokens": 16384},
        },
    )
    m_unsupported = SimpleNamespace(
        id="vendor/plain-base",
        name="Plain Base",
        model_extra={
            "context_length": 8192,
            "supported_parameters": ["temperature", "max_tokens"],
            "architecture": {"input_modalities": ["text"]},
        },
    )
    mock_client = AsyncMock()
    mock_client.models.list = AsyncMock(return_value=SimpleNamespace(data=[m_supported, m_unsupported]))

    with patch.object(provider, "_get_client", return_value=mock_client):
        models = await provider.list_models()

    assert len(models) == 2
    c1 = provider.get_capabilities("vendor/smart-coder")
    assert c1.status_of("tool_calling") == "supported"
    assert c1.status_of("vision") == "supported"
    assert c1.status_of("structured_output") == "supported"
    assert c1.status_of("reasoning_controls") == "supported"
    assert c1.max_context_tokens == 131072
    assert c1.max_output_tokens == 16384
    assert c1.source == "provider_metadata"

    c2 = provider.get_capabilities("vendor/plain-base")
    assert c2.status_of("tool_calling") == "unsupported"
    assert c2.status_of("vision") == "unsupported"
    assert c2.max_context_tokens == 8192


@pytest.mark.asyncio
async def test_ollama_list_models_uses_api_show_capabilities():
    provider = OllamaProvider(base_url="http://localhost:11434")

    tags_resp = MagicMock(spec=httpx.Response)
    tags_resp.status_code = 200
    tags_resp.json.return_value = {"models": [{"name": "custom-local:latest"}]}

    show_resp = MagicMock(spec=httpx.Response)
    show_resp.status_code = 200
    show_resp.json.return_value = {
        "capabilities": ["completion", "tools", "thinking"],
        "model_info": {"llama.context_length": 65536},
    }

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = None
    mock_client.get.return_value = tags_resp
    mock_client.post.return_value = show_resp

    with patch("httpx.AsyncClient", return_value=mock_client):
        models = await provider.list_models()

    assert len(models) == 1
    caps = provider.get_capabilities("custom-local:latest")
    assert caps.status_of("tool_calling") == "supported"
    assert caps.status_of("vision") == "unsupported"
    assert caps.status_of("reasoning_controls") == "supported"
    assert caps.max_context_tokens == 65536


@pytest.mark.asyncio
async def test_anthropic_list_models_discovers_live_models():
    provider = AnthropicProvider(api_key="sk-ant-test")

    models_resp = MagicMock(spec=httpx.Response)
    models_resp.status_code = 200
    models_resp.json.return_value = {
        "data": [
            {"id": "claude-sonnet-4-5-20260101", "display_name": "Claude Sonnet 4.5", "max_tokens": 16384}
        ]
    }
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = None
    mock_client.get.return_value = models_resp

    with patch("httpx.AsyncClient", return_value=mock_client):
        models = await provider.list_models()

    assert len(models) == 1
    assert models[0].id == "claude-sonnet-4-5-20260101"
    assert models[0].capabilities.status_of("tool_calling") == "supported"
    assert models[0].capabilities.max_output_tokens == 16384


def test_create_provider_applies_model_capability_overrides():
    cfg = ProviderConfig(
        enabled=True,
        model="custom-m",
        options={
            "model_capabilities": {
                "custom-m": {"tool_calling": True, "max_context_tokens": 90000}
            }
        },
    )
    provider = create_provider("openai", config=cfg, api_key="sk-test")
    caps = provider.get_capabilities("custom-m")
    assert caps.status_of("tool_calling") == "supported"
    assert caps.max_context_tokens == 90000
    assert caps.source == "user_override"
