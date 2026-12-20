"""Paths, settings and environment fingerprints."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import sysconfig
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import __version__

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent


def rit_home() -> Path:
    home = Path(os.environ.get("RIT_HOME", "~/.cache/rit")).expanduser().resolve()
    home.mkdir(parents=True, exist_ok=True)
    return home


def runtime_crate_dir() -> Path:
    env = os.environ.get("RIT_RUNTIME_CRATE")
    if env:
        return Path(env).resolve()
    return REPO_DIR / "rust" / "rit_runtime"


def env_flag(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in ("", "0", "false", "no", "off")


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def log(msg: str) -> None:
    if not env_flag("RIT_QUIET"):
        print(f"[rit] {msg}", file=sys.stderr, flush=True)


def sha256(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def stable_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


@lru_cache(maxsize=1)
def abi_fingerprint() -> dict:
    """Everything that determines whether a compiled extension can be *loaded*."""
    return {
        "python": sys.implementation.cache_tag,
        "ext_suffix": sysconfig.get_config_var("EXT_SUFFIX"),
        "platform": sys.platform,
        "machine": platform.machine(),
        "gil_disabled": bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
    }


def abi_key() -> str:
    return sha256(stable_json(abi_fingerprint()))[:16]


@lru_cache(maxsize=1)
def build_fingerprint() -> dict:
    """Everything that determines what a build *produces* (part of cache keys)."""
    import subprocess

    try:
        rustc = subprocess.run(["rustc", "-V"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:  # pragma: no cover - toolchain missing
        rustc = "unknown"
    runtime_src = runtime_crate_dir() / "src" / "lib.rs"
    runtime_hash = sha256(runtime_src.read_bytes())[:16] if runtime_src.exists() else "missing"
    return {
        "rit": __version__,
        "rustc": rustc,
        "pyo3": "0.30.1",
        "profile": "release,opt3,lto-thin,cgu1,panic-unwind",
        "runtime": runtime_hash,
        "abi": abi_fingerprint(),
    }


@dataclass
class Settings:
    """Tunables; all overridable through environment variables."""

    # Recorder
    max_signature_calls: int = field(default_factory=lambda: env_int("RIT_MAX_SIG_CALLS", 256))
    max_samples: int = field(default_factory=lambda: env_int("RIT_MAX_SAMPLES", 24))
    max_sample_elements: int = field(default_factory=lambda: env_int("RIT_MAX_SAMPLE_ELEMS", 200_000))
    # Candidate selection
    min_exclusive_share: float = field(default_factory=lambda: env_float("RIT_MIN_SHARE", 0.02))
    min_exclusive_seconds: float = field(default_factory=lambda: env_float("RIT_MIN_SECONDS", 0.01))
    expected_future_runs: int = field(default_factory=lambda: env_int("RIT_FUTURE_RUNS", 50))
    max_candidates: int = field(default_factory=lambda: env_int("RIT_MAX_CANDIDATES", 5))
    validator_memory_mb: int = field(default_factory=lambda: env_int("RIT_VALIDATOR_MEMORY_MB", 4096))
    # Activation
    min_speedup: float = field(default_factory=lambda: env_float("RIT_MIN_SPEEDUP", 1.2))
    # Size tiers (rust_in_time.tiers): a split must save this share on the recorded inputs, or the
    # other candidate must be this many times faster on every scaled-up input.
    tier_min_gain: float = field(default_factory=lambda: env_float("RIT_TIER_MIN_GAIN", 0.05))
    tier_tail_ratio: float = field(default_factory=lambda: env_float("RIT_TIER_TAIL_RATIO", 1.5))
    # Runtime
    # Shadow execution is cost-bounded: the expected extra time spent re-running
    # Python is kept below `shadow_budget` (fraction of native time). The first
    # `shadow_first` calls are shadowed only for cheap functions.
    shadow_budget: float = field(default_factory=lambda: env_float("RIT_SHADOW_BUDGET", 0.01))
    shadow_first: int = field(default_factory=lambda: env_int("RIT_SHADOW_FIRST", 4))
    shadow_first_max_us: float = field(default_factory=lambda: env_float("RIT_SHADOW_FIRST_MAX_US", 50.0))


def settings() -> Settings:
    return Settings()
