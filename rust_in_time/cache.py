"""Persistent, content-addressed optimisation cache.

Layout (``$RIT_HOME``, default ``~/.cache/rit``)::

    index.json                 fast startup index: active entries by file / module
    entries/<key>/meta.json    identity, key material, status, measurements, provenance
    entries/<key>/<mod>.so     the selected native extension
    entries/<key>/generated.rs selected Rust source (inspectable, never maintained by users)
    entries/<key>/candidates/  every strategy/attempt: source, build log, validation report
    profiles/<target>/         profile.json, samples.json, optimize.json, runs.jsonl
    target/                    shared cargo target dir (dependency builds reused)

The key hashes everything that determines what a build produces: function
source (AST), dependency sources, captured constant values, the specialised
type signature, and the build fingerprint (RiT/runtime versions, rustc, pyo3,
compile profile, Python ABI, platform). A change to any of them yields a new
key, so stale entries are never matched; ``rit cache gc`` removes them.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from .config import abi_key, build_fingerprint, rit_home, sha256, stable_json

STATUSES = ("active", "rejected", "failed", "disabled", "deopt")


def entries_dir() -> Path:
    d = rit_home() / "entries"
    d.mkdir(parents=True, exist_ok=True)
    return d


def entry_dir(key: str) -> Path:
    return entries_dir() / key


def make_key(material: dict) -> str:
    return sha256(stable_json({"material": material, "build": build_fingerprint()}))[:20]


def load_meta(key: str) -> dict | None:
    p = entry_dir(key) / "meta.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return None


def save_meta(key: str, meta: dict) -> None:
    d = entry_dir(key)
    d.mkdir(parents=True, exist_ok=True)
    meta["updated"] = time.time()
    tmp = d / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1, default=str))
    tmp.replace(d / "meta.json")


def all_entries() -> list[dict]:
    out = []
    for d in sorted(entries_dir().iterdir()):
        m = load_meta(d.name) if d.is_dir() else None
        if m:
            m["key"] = d.name
            out.append(m)
    return out


def set_status(key: str, status: str, reason: str = "") -> bool:
    m = load_meta(key)
    if m is None:
        return False
    m["status"] = status
    m.setdefault("history", []).append({"t": time.time(), "status": status, "reason": reason})
    save_meta(key, m)
    rebuild_index()
    return True


def remove(key: str) -> bool:
    d = entry_dir(key)
    if not d.exists():
        return False
    shutil.rmtree(d)
    rebuild_index()
    return True


def clear() -> int:
    n = 0
    for d in entries_dir().iterdir():
        if d.is_dir():
            shutil.rmtree(d)
            n += 1
    rebuild_index()
    return n


def rebuild_index() -> dict:
    """Write the startup index: only active entries loadable by this interpreter."""
    idx: dict = {"abi": abi_key(), "files": {}, "modules": {}}
    newest: dict = {}
    for m in all_entries():
        if m.get("status") != "active" or m.get("abi") != abi_key():
            continue
        ident = (os.path.realpath(m["file"]), m["qualname"], tuple(m.get("signature", [])), m.get("source_hash"))
        if ident not in newest or m.get("updated", 0) > newest[ident].get("updated", 0):
            newest[ident] = m  # superseded builds (older RiT/rustc/runtime) are not loaded
    for m in newest.values():
        e = {k: m[k] for k in ("key", "qualname", "file", "module", "modname", "so", "so_sha256", "source_hash",
                               "deps", "deps_hash", "constants", "signature", "call_share", "speedup", "kind", "backend",
                               "specialized_from", "layers", "external", "bindings", "stored", "tiers", "projection")
             if k in m}
        e["per_call_python_us"] = (m.get("bench") or {}).get("per_call_python_us")
        idx["files"].setdefault(os.path.realpath(m["file"]), []).append(e)
        if m.get("module") and m["module"] != "__main__":
            idx["modules"][m["module"]] = m["file"]
    for lst in idx["files"].values():
        lst.sort(key=lambda e: -e.get("call_share", 0))
    p = rit_home() / "index.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(idx, indent=1))
    tmp.replace(p)
    return idx


def load_index() -> dict:
    p = rit_home() / "index.json"
    try:
        idx = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {"abi": abi_key(), "files": {}, "modules": {}}
    if idx.get("abi") != abi_key():
        return {"abi": abi_key(), "files": {}, "modules": {}}
    return idx


def gc_stale() -> int:
    """Remove entries whose source no longer matches the file on disk."""
    from .candidates import module_facts, node_hash

    n = 0
    for m in all_entries():
        facts = module_facts(m.get("file", ""))
        node = facts.functions.get(m.get("qualname")) if facts else None
        if node is None or node_hash(node) != m.get("source_hash"):
            shutil.rmtree(entry_dir(m["key"]), ignore_errors=True)
            n += 1
    rebuild_index()
    return n
