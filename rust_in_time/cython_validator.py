"""Sandboxed validation of Cython units that take objects (methods, non-plain functions).

Run as ``python -m rust_in_time.cython_validator JOB.json OUT.json`` in a separate sandboxed
process. The reference is the real original (imported from its module; a ``__main__`` script is
loaded as a non-main module so its main block does not run). Inputs are recorded argument tuples
(pickled by the profiler; plain-data samples are accepted too).

Checks, for every input:

* the original and the candidate's ``raw`` entry point give strictly equal results (a candidate
  declining an input, i.e. falling back, is fine; returning a different value is not);
* **purity**: the pickled arguments (including ``self``) are byte-identical before and after the
  call, for the original (otherwise the unit is unsuitable) and for the candidate. One exception: a
  change the original makes on the first call only (a cache it fills, such as a
  ``functools.cached_property``) is accepted when a second call changes nothing more and the
  candidate leaves byte-identical state;

on recorded inputs, edge values and Hypothesis-generated values of the plain-typed parameters
(object parameters, ``self`` included, are taken from recorded inputs). Then the dispatcher is
benchmarked on the recorded inputs against the original as the application would run it: with
the other active cache entries installed (``speedup``), and against pure Python
(``speedup_vs_python``).
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

from . import rtypes
from .validator import _observed, call_with_timeout, edge_values, load_extension, repr_short, strategy, time_call


def resolve_reference(job: dict):
    """Return (reference function, owner class or None)."""
    mod_name, qual = job.get("module"), job["qualname"]
    for p in reversed(job.get("sys_path") or []):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    if not mod_name or mod_name == "__main__":
        path = job["file"]
        spec = importlib.util.spec_from_file_location("__rit_main__", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["__rit_main__"] = mod
        sys.modules["__main__"] = mod  # pickles of script classes refer to __main__.<name>
        sys.path.insert(0, str(Path(path).parent))
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(mod_name)
    if job["kind"] == "method":
        cls_name, meth = qual.split(".")
        cls = getattr(mod, cls_name)
        # A subclass specialisation validates against the inherited function, resolved like Python does.
        owner = next(k for k in cls.__mro__ if meth in k.__dict__)
        return owner.__dict__[meth], cls
    return getattr(mod, qual), None


class ObjValidator:
    def __init__(self, job: dict):
        self.job = job
        self.ref, self.owner = resolve_reference(job)
        self.mod = load_extension(job["so_path"], job["modname"])
        self.mod.set_fallback(self.ref)
        self.mod.set_comparator(rtypes.strict_equal)
        if self.owner is not None:
            self.mod.set_owner(self.owner)
        if job.get("stored"):
            from .cython_candidates import resolve_stored

            fns, problem = resolve_stored(job["stored"])
            if problem:
                raise RuntimeError(problem)
            self.mod.set_stored(fns)
        self.sig = job["signature"]
        self.plain_idx = [i for i, t in enumerate(self.sig) if t != "Any"]
        self.timeout = job.get("call_timeout", 2.0)
        self.failures: list = []
        self.impure: str | None = None
        self.counts = {"checked": 0, "native_fallback": 0, "skipped_timeout": 0, "python_exceptions": 0}

    def _fail(self, origin, args, what, expected=None, got=None) -> bool:
        if origin == "hypothesis":
            self.failures = [f for f in self.failures if f["origin"] != "hypothesis"]
        if len(self.failures) < 20:
            self.failures.append({"origin": origin, "what": what, "args_repr": repr_short(args, 300),
                                  "expected": expected, "got": got})
        return False

    def check(self, blob: bytes, origin: str) -> bool:
        a_py = pickle.loads(blob)
        before = pickle.dumps(a_py, protocol=5)
        kind, pv = call_with_timeout(self.ref, a_py, self.timeout)
        if kind == "timeout":
            self.counts["skipped_timeout"] += 1
            return True
        settled = None
        after = pickle.dumps(a_py, protocol=5)
        if after != before:
            # A first call may fill a cache on an argument (functools.cached_property, a memo dict):
            # accepted only if a second call changes nothing more, so re-running the call after a
            # fallback is harmless, and the candidate must then leave exactly the same state.
            k2, _ = call_with_timeout(self.ref, a_py, self.timeout)
            if k2 == "timeout" or pickle.dumps(a_py, protocol=5) != after:
                self.impure = "the original mutates its arguments or self (state differs after the call)"
                return self._fail(origin, a_py, self.impure)
            settled = after
            self.counts["idempotent_state_changes"] = self.counts.get("idempotent_state_changes", 0) + 1
        self.counts["checked"] += 1
        a_n = pickle.loads(blob)
        before_n = pickle.dumps(a_n, protocol=5)
        try:
            nv = self.mod.raw(*a_n)
            nk = "ok"
        except LookupError as e:
            if str(e).strip("'") in ("rit-fallback", "rit-guard"):
                self.counts["native_fallback"] += 1
                return True
            nk, nv = "exc", e
        except Exception as e:  # noqa: BLE001
            nk, nv = "exc", e
        after_n = pickle.dumps(a_n, protocol=5)
        if settled is None and after_n != before_n:
            return self._fail(origin, a_n, "candidate mutated its arguments or self")
        if settled is not None and after_n != settled:
            return self._fail(origin, a_n, "candidate left its arguments or self in a different state than the original")
        if kind == "exc":
            self.counts["python_exceptions"] += 1
            if nk == "ok":
                return self._fail(origin, a_py, "candidate returned a value where Python raises",
                                  f"raises {type(pv).__name__}: {pv}", repr_short(nv))
            return True
        if nk != "ok":
            return self._fail(origin, a_py, "candidate raised", repr_short(pv), f"{type(nv).__name__}: {nv}")
        if not rtypes.strict_equal(pv, nv):
            return self._fail(origin, a_py, "different result", repr_short(pv), repr_short(nv))
        return True

    def run(self, blobs: list[bytes], budget: float) -> dict:
        t0 = time.perf_counter()
        stages = {}
        for b in blobs:
            self.check(b, "recorded")
        stages["replay"] = {"n": len(blobs)}
        base = pickle.loads(blobs[0]) if blobs else None
        if base is not None and not self.impure:
            n = 0
            decoded = [pickle.loads(b) for b in blobs]
            for i in self.plain_idx:
                t = rtypes.parse(self.sig[i])
                # Object units often use an int argument as a size or order (n-gram order, max
                # length): edge ints like 2**63 would make the *reference* allocate without bound.
                # Keep int edge values within a margin of the observed magnitude.
                obs = [d[i] for d in decoded if type(d[i]) is int]
                bound = max(64, 8 * max((abs(x) for x in obs), default=0))
                for v in edge_values(t):
                    if t[0] == "int" and abs(v) > bound:
                        continue
                    args = pickle.loads(blobs[0])
                    args[i] = copy.deepcopy(v)
                    try:
                        blob = pickle.dumps(args, protocol=5)
                    except Exception:  # noqa: BLE001
                        continue
                    self.check(blob, "edge")
                    n += 1
            stages["edge"] = {"n": n}
        if base is not None and not self.impure and not self.failures and self.plain_idx:
            stages["hypothesis"] = self.hypothesis(blobs, budget)
        bench = self.benchmark(blobs) if not self.failures and not self.impure else {}
        return {"correct": not self.failures and not self.impure and bool(blobs), "failures": self.failures,
                "impure": self.impure, "counts": self.counts, "stages": stages, "bench": bench,
                "stats": dict(self.mod.stats()), "seconds": time.perf_counter() - t0}

    def hypothesis(self, blobs: list[bytes], budget: float) -> dict:
        from hypothesis import HealthCheck, Phase, given, settings
        from hypothesis import strategies as st

        decoded = [pickle.loads(b) for b in blobs]
        obs = []
        for i in self.plain_idx:
            o: dict = {}
            _observed(rtypes.parse(self.sig[i]), [d[i] for d in decoded], o)
            obs.append(o)
        strat = st.tuples(st.integers(0, len(blobs) - 1),
                          st.tuples(*[strategy(t, o, scale=2.0 if t[0] == "int" else 1.0)  # bounded ints, see edge stage
                                     for t, o in ((rtypes.parse(self.sig[i]), o)
                                                  for i, o in zip(self.plain_idx, obs))]))
        state = {"n": 0}
        deadline = time.perf_counter() + budget

        @settings(max_examples=400, deadline=None, database=None, derandomize=True,
                  suppress_health_check=list(HealthCheck), phases=[Phase.explicit, Phase.generate, Phase.shrink],
                  report_multiple_bugs=False)
        @given(strat)
        def prop(x):
            if time.perf_counter() > deadline:
                return
            k, vals = x
            args = pickle.loads(blobs[k])
            for i, v in zip(self.plain_idx, vals):
                args[i] = v
            state["n"] += 1
            if not self.check(pickle.dumps(args, protocol=5), "hypothesis"):
                raise AssertionError("mismatch")

        try:
            prop()
        except AssertionError:
            pass
        return {"n": state["n"]}

    def benchmark(self, blobs: list[bytes]) -> dict:
        if not blobs:
            return {}
        uniq = list(dict.fromkeys(blobs))[:12]
        self.mod.set_shadow(0, 0)
        before = dict(self.mod.stats())
        args = [pickle.loads(b) for b in uniq]
        py_t = sum(time_call(self.ref, a) for a in args)
        nat_t = sum(time_call(self.mod.dispatch, a) for a in args)
        after = dict(self.mod.stats())
        frac = (after["native_ok"] - before["native_ok"]) / max(1, after["calls"] - before["calls"])
        # The unit competes with what RiT already serves natively (e.g. helpers it calls), not
        # with pure Python: time the original again with the other active entries installed.
        base_t, installed = py_t, []
        if self.job.get("installed_index"):
            from . import runtime

            runtime._INDEX = self.job["installed_index"]
            undo, installed = runtime.install_loaded(exclude=(str(Path(self.job["file"]).resolve()),
                                                              self.job["qualname"]))
            try:
                if installed:
                    base_t = sum(time_call(self.ref, a) for a in args)
            finally:
                undo()
        return {"samples": len(uniq), "python_seconds": py_t, "native_seconds": nat_t,
                "baseline_seconds": base_t, "installed_baseline": installed,
                "speedup": base_t / nat_t if nat_t > 0 else 0.0,
                "speedup_vs_python": py_t / nat_t if nat_t > 0 else 0.0, "native_fraction": frac,
                "per_call_python_us": py_t / len(uniq) * 1e6, "per_call_native_us": nat_t / len(uniq) * 1e6}


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    job = json.loads(Path(argv[0]).read_text())
    blobs = pickle.loads(Path(job["samples_path"]).read_bytes())
    try:
        res = ObjValidator(job).run(blobs, job.get("hypothesis_budget", 20.0))
    except Exception as e:  # noqa: BLE001
        import traceback
        res = {"correct": False, "error": f"validator error: {e}\n{traceback.format_exc()[-2000:]}", "failures": []}
    Path(argv[1]).write_text(json.dumps(res, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
