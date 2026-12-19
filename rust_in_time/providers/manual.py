"""Hand-written implementations: ``manual:<dir>`` reads ``<dir>/<qualname>.rs``
(optionally ``<qualname>.<strategy>.rs``), ``<qualname>.pyx`` for Cython and ``<qualname>.py``
for `rit suggest` (a file holding ``NO_PYTHON_IMPROVEMENT ...`` declines). Used to validate the runtime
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
        if strategy == "python":
            p = d / f"{q}.py"
            if not p.exists():
                raise ProviderError(f"no manual Python suggestion for {q} in {d}")
            text = p.read_text()
            if text.startswith("NO_PYTHON_IMPROVEMENT"):
                return ProviderResult(text=text, seconds=0.0, cost_usd=0.0, model="manual")
            return ProviderResult(text=f"```python\n{text}\n```\nHand-written.", seconds=0.0, cost_usd=0.0,
                                  model="manual")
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
