"""LLM package and provider factory."""

from __future__ import annotations

from backend.config.settings import LLMConfig
from backend.llm.base import (
    GenerationResult,
    LLMError,
    LLMProvider,
    Message,
    messages_to_prompt,
)
from backend.llm.hosted import HostedChatProvider, hosted_api_key
from backend.llm.providers import (
    ExtractiveProvider,
    HFEndpointProvider,
    OllamaProvider,
    TransformersProvider,
)
from backend.utils.observability import get_logger

logger = get_logger(__name__)

__all__ = [
    "ExtractiveProvider",
    "GenerationResult",
    "HFEndpointProvider",
    "HostedChatProvider",
    "LLMError",
    "LLMProvider",
    "Message",
    "OllamaProvider",
    "TransformersProvider",
    "build_llm",
    "hosted_api_key",
    "messages_to_prompt",
]

_PROVIDERS = {
    "ollama": OllamaProvider,
    "transformers": TransformersProvider,
    "hosted": HostedChatProvider,
    "hf_endpoint": HFEndpointProvider,
    "extractive": ExtractiveProvider,
}

# Auto-detection order: a local chat model first (private, no quota), then a
# hosted API when a key is configured, then the small local seq2seq model.
# HF endpoint is opt-in only.
_AUTO_ORDER = ("ollama", "hosted", "transformers")


def build_llm(config: LLMConfig) -> LLMProvider:
    """Instantiate the configured provider, or auto-detect the best available.

    Explicitly requesting a provider returns it even if unavailable, so the
    resulting error is visible rather than silently masked by a fallback.
    """
    if config.provider != "auto":
        provider_cls = _PROVIDERS.get(config.provider)
        if provider_cls is None:
            raise ValueError(
                f"Unknown LLM provider '{config.provider}'. "
                f"Choose from: auto, {', '.join(_PROVIDERS)}"
            )
        provider = provider_cls(config)
        if not provider.is_available():
            logger.warning(
                "Provider '%s' was requested but reports unavailable; using it anyway.",
                config.provider,
            )
        return provider

    for name in _AUTO_ORDER:
        provider = _PROVIDERS[name](config)
        if provider.is_available():
            logger.info("Auto-selected LLM provider '%s' (model=%s)", name, provider.model)
            return provider

    logger.warning(
        "No LLM provider is available. Falling back to local transformers; "
        "generation will fail until a model is reachable."
    )
    return TransformersProvider(config)
