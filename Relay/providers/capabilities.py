"""Dynamic model capability discovery and tri-state resolution (Section 6.3)."""

from __future__ import annotations

import fnmatch
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from Relay.providers.base import ModelCapabilities


@dataclass(frozen=True)
class FamilyCapabilityRule:
    """Regex-based capability rule for a model family when exact metadata is absent."""

    name: str
    pattern: re.Pattern[str]
    capabilities: ModelCapabilities


# Exact well-known overrides (used alongside dynamic metadata & family rules)
KNOWN_CAPABILITIES: Dict[str, ModelCapabilities] = {
    "llama-3.3-70b-versatile": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=False,
        parallel_tool_calls=True,
        max_context_tokens=128000,
        max_output_tokens=32768,
        structured_output=True,
        reasoning_controls=False,
        source="exact_registry",
    ),
    "llama-3.1-8b-instant": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=False,
        parallel_tool_calls=True,
        max_context_tokens=128000,
        max_output_tokens=8192,
        structured_output=True,
        reasoning_controls=False,
        source="exact_registry",
    ),
    "mixtral-8x7b-32768": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=False,
        parallel_tool_calls=False,
        max_context_tokens=32768,
        max_output_tokens=32768,
        reasoning_controls=False,
        source="exact_registry",
    ),
    "gpt-4o": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=True,
        structured_output=True,
        parallel_tool_calls=True,
        max_context_tokens=128000,
        max_output_tokens=16384,
        reasoning_controls=False,
        source="exact_registry",
    ),
    "gpt-4o-mini": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=True,
        structured_output=True,
        parallel_tool_calls=True,
        max_context_tokens=128000,
        max_output_tokens=16384,
        reasoning_controls=False,
        source="exact_registry",
    ),
    "o1": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=True,
        structured_output=True,
        max_context_tokens=200000,
        max_output_tokens=100000,
        reasoning_controls=True,
        source="exact_registry",
    ),
    "o3-mini": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=False,
        structured_output=True,
        max_context_tokens=200000,
        max_output_tokens=100000,
        reasoning_controls=True,
        source="exact_registry",
    ),
    "claude-3-5-sonnet-20241022": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=True,
        parallel_tool_calls=True,
        max_context_tokens=200000,
        max_output_tokens=8192,
        supports_prompt_caching=True,
        supports_prompt_caching_explicit=True,
        source="exact_registry",
    ),
    "claude-3-5-haiku-20241022": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=True,
        parallel_tool_calls=True,
        max_context_tokens=200000,
        max_output_tokens=8192,
        supports_prompt_caching=True,
        supports_prompt_caching_explicit=True,
        source="exact_registry",
    ),
    "claude-3-opus-20240229": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=True,
        max_context_tokens=200000,
        max_output_tokens=4096,
        supports_prompt_caching=True,
        supports_prompt_caching_explicit=True,
        source="exact_registry",
    ),
    "gemini-1.5-pro": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=True,
        structured_output=True,
        max_context_tokens=2000000,
        max_output_tokens=8192,
        source="exact_registry",
    ),
    "gemini-1.5-flash": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=True,
        structured_output=True,
        max_context_tokens=1000000,
        max_output_tokens=8192,
        source="exact_registry",
    ),
    "gemini-2.0-flash": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=True,
        structured_output=True,
        max_context_tokens=1000000,
        max_output_tokens=8192,
        source="exact_registry",
    ),
    "qwen2.5-coder": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=False,
        max_context_tokens=32768,
        max_output_tokens=8192,
        source="exact_registry",
    ),
    "llama3.1": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=False,
        max_context_tokens=128000,
        max_output_tokens=8192,
        source="exact_registry",
    ),
    "deepseek-coder-v2": ModelCapabilities(
        tool_calling=True,
        streaming=True,
        vision=False,
        max_context_tokens=64000,
        max_output_tokens=8192,
        source="exact_registry",
    ),
}


# Dynamic family inference rules for unseen versions/variants.
# Fields left as None remain accurately "unknown" unless supplied by provider metadata or user overrides.
FAMILY_RULES: List[FamilyCapabilityRule] = [
    FamilyCapabilityRule(
        name="openai_reasoning",
        pattern=re.compile(r"^(?:o1|o3|o4)(?:$|[-_.])", re.IGNORECASE),
        capabilities=ModelCapabilities(
            tool_calling=True,
            streaming=True,
            structured_output=True,
            reasoning_controls=True,
            source="family_rule",
        ),
    ),
    FamilyCapabilityRule(
        name="openai_gpt_modern",
        pattern=re.compile(r"^gpt-(?:4|5)(?:$|[-_.])", re.IGNORECASE),
        capabilities=ModelCapabilities(
            tool_calling=True,
            streaming=True,
            structured_output=True,
            parallel_tool_calls=True,
            source="family_rule",
        ),
    ),
    FamilyCapabilityRule(
        name="anthropic_claude",
        pattern=re.compile(r"^claude-(?:3|4|sonnet|opus|haiku)(?:$|[-_.])", re.IGNORECASE),
        capabilities=ModelCapabilities(
            tool_calling=True,
            streaming=True,
            vision=True,
            parallel_tool_calls=True,
            max_context_tokens=200000,
            supports_prompt_caching=True,
            supports_prompt_caching_explicit=True,
            source="family_rule",
        ),
    ),
    FamilyCapabilityRule(
        name="google_gemini",
        pattern=re.compile(r"^gemini-(?:1\.5|2|3|[0-9]+)(?:$|[-_.])", re.IGNORECASE),
        capabilities=ModelCapabilities(
            tool_calling=True,
            streaming=True,
            vision=True,
            structured_output=True,
            source="family_rule",
        ),
    ),
    FamilyCapabilityRule(
        name="meta_llama_3_4",
        pattern=re.compile(r"^llama[-_]?3\.[1-9]|^llama[-_]?4", re.IGNORECASE),
        capabilities=ModelCapabilities(
            tool_calling=True,
            streaming=True,
            parallel_tool_calls=True,
            source="family_rule",
        ),
    ),
    FamilyCapabilityRule(
        name="qwen_25_3",
        pattern=re.compile(r"^qwen[-_]?(?:2\.5|3)", re.IGNORECASE),
        capabilities=ModelCapabilities(
            tool_calling=True,
            streaming=True,
            source="family_rule",
        ),
    ),
    FamilyCapabilityRule(
        name="deepseek_r1",
        pattern=re.compile(r"^deepseek[-_]?r1", re.IGNORECASE),
        capabilities=ModelCapabilities(
            streaming=True,
            reasoning_controls=True,
            source="family_rule",
        ),
    ),
    FamilyCapabilityRule(
        name="deepseek_v_or_coder",
        pattern=re.compile(r"^deepseek[-_]?(?:v[23]|chat|coder)", re.IGNORECASE),
        capabilities=ModelCapabilities(
            tool_calling=True,
            streaming=True,
            source="family_rule",
        ),
    ),
    FamilyCapabilityRule(
        name="mistral_modern",
        pattern=re.compile(r"^(?:mistral|mixtral|codestral|devstral)", re.IGNORECASE),
        capabilities=ModelCapabilities(
            tool_calling=True,
            streaming=True,
            source="family_rule",
        ),
    ),
]


# Provider-level transport baselines (only fills fields still None/"unknown")
PROVIDER_DEFAULTS: Dict[str, ModelCapabilities] = {
    "openai": ModelCapabilities(streaming=True, supports_prompt_caching=True, supports_prompt_caching_explicit=False, source="provider_default"),
    "anthropic": ModelCapabilities(tool_calling=True, streaming=True, supports_prompt_caching=True, supports_prompt_caching_explicit=True, requires_strict_alternation=True, source="provider_default"),
    "groq": ModelCapabilities(streaming=True, supports_prompt_caching=True, supports_prompt_caching_explicit=False, source="provider_default"),
    "gemini": ModelCapabilities(streaming=True, supports_prompt_caching=True, supports_prompt_caching_explicit=False, source="provider_default"),
    "openrouter": ModelCapabilities(streaming=True, source="provider_default"),
    "ollama": ModelCapabilities(streaming=True, supports_prompt_caching=True, supports_prompt_caching_explicit=False, source="provider_default"),
}


def _load_bundled_capabilities_toml() -> None:
    """Populate bundled model and provider defaults from capabilities.toml if present."""
    toml_path = Path(__file__).resolve().parent / "capabilities.toml"
    if not toml_path.is_file():
        return
    try:
        raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except Exception:
        return

    providers_tbl = raw.get("providers")
    if isinstance(providers_tbl, dict):
        for name, data in providers_tbl.items():
            if isinstance(data, dict):
                entry = dict(data)
                entry.setdefault("source", "provider_default")
                PROVIDER_DEFAULTS[str(name).strip().lower()] = ModelCapabilities.model_validate(entry)

    models_tbl = raw.get("models")
    if isinstance(models_tbl, dict):
        for model_id, data in models_tbl.items():
            if isinstance(data, dict):
                entry = dict(data)
                entry.setdefault("source", "exact_registry")
                KNOWN_CAPABILITIES[str(model_id).strip().lower()] = ModelCapabilities.model_validate(entry)


_load_bundled_capabilities_toml()


def _normalize_model_id(model: str) -> Tuple[str, str]:
    """Return (lower_full, lower_short_without_tag_or_namespace)."""
    low = model.strip().lower()
    short = low.split("/")[-1] if "/" in low else low
    if ":" in short:
        short = short.split(":", 1)[0]
    return low, short


def parse_provider_model_metadata(
    provider: str,
    model_id: str,
    metadata: Dict[str, Any],
) -> ModelCapabilities:
    """Normalize provider API model metadata into tri-state ModelCapabilities."""
    p_key = (provider or "").strip().lower()
    kwargs: Dict[str, Any] = {"source": "provider_metadata"}

    # Context / output limits across OpenRouter, Groq, OpenAI-compat, Ollama, Anthropic
    ctx = (
        metadata.get("context_length")
        or metadata.get("context_window")
        or metadata.get("max_context_tokens")
    )
    top_provider = metadata.get("top_provider")
    if isinstance(top_provider, dict):
        ctx = ctx or top_provider.get("context_length")
        if top_provider.get("max_completion_tokens") is not None:
            kwargs["max_output_tokens"] = int(top_provider["max_completion_tokens"])

    max_out = (
        metadata.get("max_output_tokens")
        or metadata.get("max_completion_tokens")
        or metadata.get("max_tokens")
    )
    if max_out is not None and "max_output_tokens" not in kwargs:
        kwargs["max_output_tokens"] = int(max_out)
    if ctx is not None:
        kwargs["max_context_tokens"] = int(ctx)

    # OpenRouter supported_parameters
    supported_params = metadata.get("supported_parameters")
    if isinstance(supported_params, list):
        param_set = {str(p).lower() for p in supported_params}
        kwargs["tool_calling"] = "tools" in param_set or "tool_choice" in param_set
        kwargs["structured_output"] = (
            "structured_outputs" in param_set or "response_format" in param_set
        )
        if "reasoning" in param_set or "include_reasoning" in param_set:
            kwargs["reasoning_controls"] = True

    # OpenRouter architecture.input_modalities / modality
    arch = metadata.get("architecture")
    if isinstance(arch, dict):
        modalities = arch.get("input_modalities") or []
        modality_str = str(arch.get("modality", "")).lower()
        if isinstance(modalities, list) and modalities:
            mod_set = {str(m).lower() for m in modalities}
            kwargs["vision"] = "image" in mod_set
        elif "image" in modality_str:
            kwargs["vision"] = True

    # Ollama /api/show capabilities list & model_info context_length
    raw_caps = metadata.get("capabilities")
    if isinstance(raw_caps, list):
        cap_set = {str(c).lower() for c in raw_caps}
        kwargs["tool_calling"] = "tools" in cap_set
        kwargs["vision"] = "vision" in cap_set
        if "thinking" in cap_set:
            kwargs["reasoning_controls"] = True
        kwargs["streaming"] = True
    elif isinstance(raw_caps, dict):
        for field in (
            "tool_calling",
            "streaming",
            "vision",
            "structured_output",
            "parallel_tool_calls",
            "reasoning_controls",
        ):
            if field in raw_caps and raw_caps[field] is not None:
                kwargs[field] = bool(raw_caps[field])

    model_info = metadata.get("model_info")
    if isinstance(model_info, dict) and "max_context_tokens" not in kwargs:
        for k, v in model_info.items():
            if str(k).endswith("context_length") and isinstance(v, (int, float)):
                kwargs["max_context_tokens"] = int(v)
                break

    # Ollama /api/tags details.families
    details = metadata.get("details")
    if isinstance(details, dict) and "vision" not in kwargs:
        families = details.get("families") or []
        if isinstance(families, list) and any("clip" in str(f).lower() or "vision" in str(f).lower() for f in families):
            kwargs["vision"] = True

    # Provider transport guarantee for streaming when metadata omits it
    if "streaming" not in kwargs and p_key in PROVIDER_DEFAULTS:
        kwargs["streaming"] = PROVIDER_DEFAULTS[p_key].streaming

    return ModelCapabilities(**kwargs)


class CapabilityRegistry:
    """Dynamic capability resolver combining:
    1. User-supplied overrides (exact or glob)
    2. Runtime-discovered provider metadata (from API model endpoints)
    3. Maintained exact entries + dynamic family regex rules
    4. Provider transport defaults
    5. Explicit 'unknown' (None) for unverified capabilities
    """

    def __init__(self, user_overrides: Optional[Dict[str, ModelCapabilities]] = None):
        self._user_overrides: Dict[str, ModelCapabilities] = dict(user_overrides or {})
        self._discovered: Dict[str, ModelCapabilities] = {}

    def register_discovered(
        self,
        model: str,
        capabilities: ModelCapabilities,
        provider: Optional[str] = None,
    ) -> None:
        """Cache dynamically discovered capabilities for a model."""
        full, short = _normalize_model_id(model)
        if provider:
            self._discovered[f"{provider.strip().lower()}/{full}"] = capabilities
            self._discovered[f"{provider.strip().lower()}/{short}"] = capabilities
        self._discovered[full] = capabilities

    def register_from_metadata(
        self,
        provider: str,
        model_id: str,
        metadata: Dict[str, Any],
    ) -> ModelCapabilities:
        """Parse provider metadata, enrich with known/family rules for missing fields, and cache."""
        parsed = parse_provider_model_metadata(provider, model_id, metadata)
        fallback = self._resolve_static_and_family(model_id, provider=provider)
        if fallback is not None:
            resolved = parsed.merge_with(fallback, source="provider_metadata")
        else:
            resolved = parsed
        self.register_discovered(model_id, resolved, provider=provider)
        return resolved

    def _lookup_user_override(
        self,
        model: str,
        provider: Optional[str] = None,
    ) -> Optional[ModelCapabilities]:
        full, short = _normalize_model_id(model)
        candidates = []
        if provider:
            p = provider.strip().lower()
            candidates.extend([f"{p}/{full}", f"{p}/{short}"])
        candidates.extend([model, full, short])

        for cand in candidates:
            if cand in self._user_overrides:
                caps = self._user_overrides[cand]
                return caps.model_copy(update={"source": "user_override"})

        for pattern, caps in self._user_overrides.items():
            if any(fnmatch.fnmatch(cand, pattern.lower()) for cand in candidates):
                return caps.model_copy(update={"source": "user_override"})
        return None

    def _lookup_discovered(
        self,
        model: str,
        provider: Optional[str] = None,
    ) -> Optional[ModelCapabilities]:
        full, short = _normalize_model_id(model)
        if provider:
            p = provider.strip().lower()
            for key in (f"{p}/{full}", f"{p}/{short}"):
                if key in self._discovered:
                    return self._discovered[key]
        if full in self._discovered:
            return self._discovered[full]
        return None

    def _resolve_static_and_family(
        self,
        model: str,
        provider: Optional[str] = None,
    ) -> Optional[ModelCapabilities]:
        full, short = _normalize_model_id(model)

        # Exact known entry
        for key in (full, short):
            if key in KNOWN_CAPABILITIES:
                caps = KNOWN_CAPABILITIES[key]
                if provider and provider.strip().lower() in PROVIDER_DEFAULTS:
                    return caps.merge_with(PROVIDER_DEFAULTS[provider.strip().lower()], source=caps.source)
                return caps

        # Dynamic family regex match (prefer matching short model ID first, then full)
        for rule in FAMILY_RULES:
            if rule.pattern.search(short) or rule.pattern.search(full):
                caps = rule.capabilities
                if provider and provider.strip().lower() in PROVIDER_DEFAULTS:
                    return caps.merge_with(PROVIDER_DEFAULTS[provider.strip().lower()], source=caps.source)
                return caps

        # Substring fallback against exact keys only when clearly prefixed
        for known_key, caps in KNOWN_CAPABILITIES.items():
            if short.startswith(known_key):
                return caps

        if provider and provider.strip().lower() in PROVIDER_DEFAULTS:
            return PROVIDER_DEFAULTS[provider.strip().lower()]

        return None

    def get_capabilities(
        self,
        model: str,
        provider: Optional[str] = None,
    ) -> ModelCapabilities:
        """Resolve capabilities dynamically; uncertain attributes stay None ('unknown')."""
        user_caps = self._lookup_user_override(model, provider=provider)
        discovered_caps = self._lookup_discovered(model, provider=provider)
        inferred_caps = self._resolve_static_and_family(model, provider=provider)

        if user_caps is not None:
            base = discovered_caps or inferred_caps
            return user_caps.merge_with(base, source="user_override") if base else user_caps

        if discovered_caps is not None:
            return (
                discovered_caps.merge_with(inferred_caps, source="provider_metadata")
                if inferred_caps
                else discovered_caps
            )

        if inferred_caps is not None:
            return inferred_caps

        # Truly unknown model: do not fabricate unsupported/limits; mark unknown (None)
        return ModelCapabilities(source="unknown")
