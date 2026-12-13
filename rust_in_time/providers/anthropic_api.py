"""Remote model via the Anthropic Messages API (requires ANTHROPIC_API_KEY)."""

from __future__ import annotations

import json
import os
import time
import urllib.request

from .base import Provider, ProviderError, ProviderResult

DEFAULT_MODEL = "claude-opus-5-5"


class AnthropicAPIProvider(Provider):
    name = "anthropic"
    remote = True

    def available(self):
        return (bool(os.environ.get("ANTHROPIC_API_KEY")), "ANTHROPIC_API_KEY is not set")

    def generate(self, system, prompt, *, context):
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ProviderError("ANTHROPIC_API_KEY is not set")
        model = self.arg or DEFAULT_MODEL
        body = json.dumps({
            "model": model, "max_tokens": 16000, "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages", data=body, method="POST",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                d = json.loads(r.read())
        except Exception as e:  # network / HTTP errors
            raise ProviderError(f"Anthropic API request failed: {e}") from None
        text = "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text")
        return ProviderResult(text=text, seconds=time.perf_counter() - t0, model=model, meta={"usage": d.get("usage")})
