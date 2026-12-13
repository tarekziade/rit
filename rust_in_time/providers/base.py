from __future__ import annotations

from dataclasses import dataclass, field


class ProviderError(RuntimeError):
    pass


@dataclass
class ProviderResult:
    text: str
    seconds: float
    cost_usd: float | None = None
    model: str | None = None
    meta: dict = field(default_factory=dict)


class Provider:
    name = "base"
    #: True if prompts leave the machine (requires explicit user consent).
    remote = False

    def __init__(self, arg: str | None = None):
        self.arg = arg

    def available(self) -> tuple[bool, str]:
        return True, ""

    def generate(self, system: str, prompt: str, *, context: dict) -> ProviderResult:
        raise NotImplementedError

    def describe(self) -> str:
        return f"{self.name}{':' + self.arg if self.arg else ''}"
