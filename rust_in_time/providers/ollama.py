"""Local model served by Ollama (no data leaves the machine)."""

from __future__ import annotations

import json
import time
import urllib.request

from .base import Provider, ProviderError, ProviderResult

URL = "http://127.0.0.1:11434/api/generate"


class OllamaProvider(Provider):
    name = "ollama"
    remote = False

    def available(self):
        try:
            urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2).read()
            return (bool(self.arg), "pass a model: --provider ollama:<model>")
        except Exception:
            return (False, "ollama server not reachable on 127.0.0.1:11434")

    def generate(self, system, prompt, *, context):
        if not self.arg:
            raise ProviderError("ollama provider needs a model name: ollama:<model>")
        body = json.dumps({"model": self.arg, "system": system, "prompt": prompt, "stream": False,
                           "options": {"temperature": 0.1, "num_ctx": 16384}}).encode()
        req = urllib.request.Request(URL, data=body, headers={"content-type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                d = json.loads(r.read())
        except Exception as e:
            raise ProviderError(f"ollama request failed: {e}") from None
        return ProviderResult(text=d.get("response", ""), seconds=time.perf_counter() - t0, cost_usd=0.0, model=self.arg)
