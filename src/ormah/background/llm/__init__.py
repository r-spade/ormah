"""LLM adapter package — pluggable backends for background jobs."""

from __future__ import annotations

from ormah.background.llm.base import LLMAdapter
from ormah.background.llm.normalize import normalize_conflict_type, normalize_link_type

__all__ = [
    "LLMAdapter",
    "get_adapter",
    "normalize_conflict_type",
    "normalize_link_type",
]


def get_adapter(settings, num_ctx: int | None = None) -> LLMAdapter | None:
    """Build an adapter from the application settings.

    Returns ``None`` when ``llm_provider`` is ``"none"``.

    ``num_ctx`` is a parameter rather than a settings read on purpose: this factory builds the
    adapter SHARED by every maintenance job, and wiring a large input window unconditionally
    would give small pair-judging calls a large KV cache for no benefit. Only the consolidation
    route opts in (#192).
    """
    provider = settings.llm_provider
    timeout = getattr(settings, "llm_timeout_seconds", 60)

    if provider == "ollama":
        from ormah.background.llm.ollama_adapter import OllamaAdapter

        return OllamaAdapter(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            timeout=timeout,
            num_predict=getattr(settings, "llm_num_predict", 4096),
            num_ctx=num_ctx,
        )

    if provider == "litellm":
        from ormah.background.llm.litellm_adapter import LiteLLMAdapter

        return LiteLLMAdapter(model=settings.llm_model, timeout=timeout, num_ctx=num_ctx)

    if provider == "none":
        return None

    raise NotImplementedError(f"LLM provider {provider!r} not implemented")
