"""Synthesis backends.

A provider turns a prompt into text. It never sees anything the caller did not
put in the prompt; consent for remote providers is enforced by the caller
(``transpiler.synthesize``) before any data leaves the machine.
"""

from __future__ import annotations

from .base import Provider, ProviderResult, ProviderError
from .claude_cli import ClaudeCLIProvider
from .anthropic_api import AnthropicAPIProvider
from .ollama import OllamaProvider
from .manual import ManualProvider

PROVIDERS = {
    "claude": ClaudeCLIProvider,
    "anthropic": AnthropicAPIProvider,
    "ollama": OllamaProvider,
    "manual": ManualProvider,
}


def get_provider(spec: str) -> Provider:
    """``name`` or ``name:arg`` (model name, or directory for ``manual``)."""
    name, _, arg = spec.partition(":")
    try:
        cls = PROVIDERS[name]
    except KeyError:
        raise ProviderError(f"unknown provider {name!r}; choose from {sorted(PROVIDERS)}") from None
    return cls(arg or None)


__all__ = ["Provider", "ProviderResult", "ProviderError", "get_provider", "PROVIDERS"]
