"""Hand-written implementations: ``manual:<dir>`` reads ``<dir>/<qualname>.rs``
(optionally ``<qualname>.<strategy>.rs``). Used to validate the runtime
architecture independently of any model (milestone 1) and in tests."""

from __future__ import annotations

import time
from pathlib import Path

from .base import Provider, ProviderError, ProviderResult


class ManualProvider(Provider):
    name = "manual"
    remote = False

    def available(self):
        return (bool(self.arg) and Path(self.arg).is_dir(), "pass a directory: --provider manual:<dir>")

    def generate(self, system, prompt, *, context):
        d = Path(self.arg or ".")
        q, strategy = context["qualname"], context.get("strategy", "")
        if strategy == "cython":
            p = d / f"{q}.pyx"
            if p.exists():
                return ProviderResult(text=f"```cython\n{p.read_text()}\n```", seconds=0.0, cost_usd=0.0,
                                      model="manual")
            raise ProviderError(f"no manual Cython implementation for {q} in {d}")
        for p in (d / f"{q}.{strategy}.rs", d / f"{q}.rs"):
            if p.exists():
                text = p.read_text()
                return ProviderResult(text=f"```rust\n{text}\n```", seconds=0.0, cost_usd=0.0, model="manual")
        raise ProviderError(f"no manual implementation for {q} in {d}")
