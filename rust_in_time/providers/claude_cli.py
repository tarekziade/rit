"""External coding agent: the Claude Code CLI in non-interactive mode, with all
tools disabled (pure text generation), no settings/plugins/MCP, run from an
empty temporary directory so no project files are visible to it."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time

from .base import Provider, ProviderError, ProviderResult


class ClaudeCLIProvider(Provider):
    name = "claude"
    remote = True

    def available(self):
        return (shutil.which("claude") is not None, "`claude` CLI not found on PATH")

    def generate(self, system, prompt, *, context):
        cmd = [
            "claude", "-p", "--output-format", "json", "--tools", "",
            "--no-session-persistence", "--setting-sources", "", "--strict-mcp-config",
            "--disable-slash-commands", "--system-prompt", system,
        ]
        if self.arg:
            cmd += ["--model", self.arg]
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="rit-agent-") as cwd:
            try:
                p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=cwd, timeout=900)
            except subprocess.TimeoutExpired:
                raise ProviderError("claude CLI timed out") from None
        dt = time.perf_counter() - t0
        try:
            d = json.loads(p.stdout)
        except json.JSONDecodeError:
            raise ProviderError(f"claude CLI failed (exit {p.returncode}): {p.stderr[-500:] or p.stdout[-500:]}") from None
        if d.get("is_error"):
            raise ProviderError(f"claude CLI error: {str(d.get('result'))[:500]}")
        models = list(d.get("modelUsage", {}).keys())
        return ProviderResult(text=d.get("result", ""), seconds=dt, cost_usd=d.get("total_cost_usd"),
                              model=models[0] if models else self.arg, meta={"usage": d.get("usage")})
