"""Synthesis loop for the Cython backend (prompt -> scan -> build -> validate -> repair).

Two validation paths share the loop:

* plain-data functions (Rust-compatible signature): the Cython candidate competes with the Rust
  strategies and is validated by the ordinary :mod:`rust_in_time.validator` (its dispatcher exposes
  the same interface), with the literal Rust translation as N-version oracle when available;
* object units (methods, functions taking objects): :mod:`rust_in_time.cython_validator` against
  the real original, on pickled recorded inputs, with purity checks.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

from . import cython_backend as cb
from . import cache, sandbox
from .config import log, settings, sha256


def synthesize_cython(req: cb.CythonRequest, defaults: dict, owner_guard: bool, provider, opts, workroot: Path,
                      validate: Callable[[Path, str, Path], dict], feedback: Callable[[dict], str],
                      stored: tuple = ()):
    """Return (result dict or None, attempt logs). ``validate(so, modname, workdir) -> result``."""
    from .optimizer import AttemptLog
    from .providers import ProviderError

    logs: list = []
    prompt = req.prompt()
    strategy = "cython"
    for attempt in range(1, opts.max_attempts + 1):
        wd = workroot / f"{strategy}-{attempt}"
        wd.mkdir(parents=True, exist_ok=True)
        (wd / "prompt.md").write_text(prompt)
        al = AttemptLog(strategy, attempt, "synthesize", False)
        logs.append(al)
        try:
            pr = provider.generate(cb.SYSTEM_PROMPT, prompt, context={"qualname": req.qualname, "strategy": strategy})
        except ProviderError as e:
            al.detail = str(e)
            log(f"  {strategy}#{attempt}: provider error: {e}")
            return None, logs
        al.synth_seconds, al.cost_usd = pr.seconds, pr.cost_usd
        (wd / "response.md").write_text(pr.text)
        src = cb.extract_cython(pr.text)
        if src is None:
            al.stage, al.detail = "static", "no ```cython code block in response"
            prompt = req.repair(pr.text[:4000], al.detail)
            continue
        (wd / "generated.pyx").write_text(src)
        problems = cb.scan(src)
        if problems:
            al.stage, al.detail = "static", "; ".join(problems)
            log(f"  {strategy}#{attempt}: scanner rejected: {al.detail[:200]}")
            prompt = req.repair(src, "The memory-safety/capability scanner rejected the file:\n" + "\n".join(problems))
            continue
        try:
            disp = cb.dispatcher_source(req.params, defaults, req.signature, owner_guard, stored)
        except ValueError as e:  # unsupported guard type: a RiT limitation, not the model's
            al.stage, al.detail = "build", f"dispatcher error (RiT): {e}"
            return None, logs
        modname = f"rit_cy_{sha256(src + ','.join(req.signature) + ','.join(stored))[:16]}"
        br = cb.build(src + disp, modname, wd / "out")
        al.build_seconds = br.seconds
        (wd / "build.log").write_text(br.log)
        if not br.ok:
            al.stage, al.detail = "build", br.log[-3000:]
            log(f"  {strategy}#{attempt}: build failed ({br.seconds:.1f}s)")
            prompt = req.repair(src, "Cython/C compiler errors (the RiT dispatcher appended after your code is "
                                     "correct; fix your part):\n" + br.log[-5000:])
            continue
        al.stage = "validate"
        res = validate(br.so_path, modname, wd)
        al.validate_seconds = res.get("seconds", 0.0)
        (wd / "validation.json").write_text(json.dumps(res, indent=1, default=str))
        if not res.get("correct"):
            al.detail = feedback(res)
            first = al.detail.splitlines()[1] if len(al.detail.splitlines()) > 1 else al.detail[:200]
            log(f"  {strategy}#{attempt}: validation failed: {first[:240]}")
            if res.get("impure"):
                return {"impure": res["impure"], "validation": res}, logs
            prompt = req.repair(src, al.detail)
            continue
        bench = res.get("bench", {})
        al.ok, al.stage, al.speedup = True, "ok", bench.get("speedup")
        log(f"  {strategy}#{attempt}: correct; speedup {bench.get('speedup', 0):.2f}x "
            f"(native fraction {bench.get('native_fraction', 0):.0%})")
        return {"strategy": strategy, "attempt": attempt, "src": src, "so": br.so_path, "modname": modname,
                "validation": res, "speedup": bench.get("speedup", 0.0), "workdir": str(wd), "backend": "cython"}, logs
    return None, logs


def validate_object_unit(so: Path, modname: str, unit, blobs_path: Path, workdir: Path, budget: float,
                         extra_paths: list[str]) -> dict:
    """Run the object validator in the sandbox."""
    job = {"file": unit.file, "module": unit.module, "qualname": unit.qualname, "kind": unit.kind,
           "so_path": str(so), "modname": modname, "signature": unit.signature,
           "samples_path": str(blobs_path), "hypothesis_budget": budget, "sys_path": extra_paths,
           "stored": getattr(unit, "stored", [])}
    idx = cache.load_index()
    if idx.get("files"):
        job["installed_index"] = idx
    jp, op = workdir / "validate_job.json", workdir / "validate_out.json"
    jp.write_text(json.dumps(job))
    if op.exists():
        op.unlink()
    env = {"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin", "HOME": str(workdir),
           "HYPOTHESIS_STORAGE_DIRECTORY": str(workdir / ".hypothesis"),
           "PYTHONPATH": os.pathsep.join(extra_paths)}
    readable = [blobs_path.parent] + [Path(p) for p in extra_paths if p]
    for path, es in (job.get("installed_index") or {}).get("files", {}).items():
        readable += [Path(path).parent] + [Path(e["so"]).parent for e in es if e.get("so")]
    try:
        p, mech = sandbox.run([sys.executable, "-m", "rust_in_time.cython_validator", str(jp), str(op)],
                              writable=[workdir], readable=readable, cwd=workdir, env=env,
                              timeout=budget * 6 + 300, memory_limit=settings().validator_memory_mb << 20)
    except subprocess.TimeoutExpired:
        return {"correct": False, "error": "validation timed out (possible native hang)", "failures": []}
    except sandbox.MemoryLimitExceeded as e:
        return {"correct": False, "failures": [], "error": f"validator {e}; avoid unbounded allocation."}
    if not op.exists():
        return {"correct": False, "failures": [],
                "error": f"validator crashed (exit {p.returncode}; a negative code is a signal, e.g. -11 = "
                         f"segfault): {p.stderr[-3000:]}"}
    res = json.loads(op.read_text())
    res["sandbox"] = mech
    return res
