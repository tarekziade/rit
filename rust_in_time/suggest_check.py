"""Check a suggested pure-Python rewrite against the original function, in a sandboxed process.

    python -m rust_in_time.suggest_check JOB.json OUT.json

The job names the original, the suggested source, the observed signature and the recorded
samples. The original is either a bundle (the function, its helpers and constants, as RiT bundles
them for Rust synthesis) or, for a Cython unit, the function in its real module: the suggestion is
then run in a copy of that module's namespace, so its imports and helpers resolve. The
suggestion must agree with the original on every recorded input, on edge values and on
Hypothesis-generated inputs: same result under ``strict_equal`` (or the same exception type), and
the same effect on its arguments (objects compared by pickled state). A method is checked as a
function of the recorded instance; objects in the signature are drawn from the recorded values. Then both are timed on the recorded inputs under CPython.
"""

from __future__ import annotations

import copy
import json
import pickle
import sys
import time
import traceback

from .rtypes import decode, parse, strict_equal
from .validator import call_with_timeout, edge_values, repr_short, strategy, time_call, _observed


def _load(src: str, name: str, label: str):
    g: dict = {"__name__": f"rit_suggest_{label}"}
    exec(compile(src, f"<{label}>", "exec"), g)  # noqa: S102 - runs inside the sandbox
    fn = g.get(name)
    if not callable(fn):
        raise ValueError(f"the {label} code does not define {name}()")
    return fn


def _load_in_module(job: dict):
    """(original, suggestion) for a function or method checked in its real module (Cython units).
    A method's suggestion is a plain function named like the method, taking `self` first: both are
    called with the recorded instance as their first argument."""
    from .cython_validator import resolve_reference

    kind = job.get("kind") or "function"
    orig, _ = resolve_reference({**job, "kind": kind})
    name = job["qualname"].rsplit(".", 1)[-1]
    g = dict(orig.__globals__)
    exec(compile(job["suggestion"], "<suggestion>", "exec"), g)  # noqa: S102 - runs inside the sandbox
    fn = g.get(name)
    if not callable(fn) or fn is orig:
        raise ValueError(f"the suggestion code does not define {name}()")
    return orig, fn


def same_state(a, b) -> bool:
    """Arguments left in the same state: strict equality for plain data, and for objects (whose ==
    is usually identity) the same pickled state."""
    if strict_equal(a, b):
        return True
    try:
        return pickle.dumps(a, protocol=5) == pickle.dumps(b, protocol=5)
    except Exception:  # noqa: BLE001 - unpicklable state cannot be compared: a difference
        return False


def load_samples(job: dict) -> list:
    if job.get("samples_format") == "pickle":  # the Cython path: a pickled list of pickled argument lists
        with open(job["samples_path"], "rb") as f:
            return [list(pickle.loads(b)) for b in pickle.load(f)]
    with open(job["samples_path"]) as f:
        return [list(decode(s)) for s in json.load(f)]


class Checker:
    def __init__(self, job: dict):
        self.name = job["qualname"]
        if job.get("module_ref"):
            self.orig, self.new = _load_in_module(job)
        else:
            self.orig = _load(job["bundle"], self.name, "original")
            self.new = _load(job["suggestion"], self.name, "suggestion")
        self.sig = [parse(t) for t in job["signature"]]
        # As in the validator: an input on which the original takes longer than this is skipped
        # (no reference); the suggestion may take up to 5x the original's time on it.
        self.timeout = float(job.get("call_timeout", 2.0))
        self.failures: list[dict] = []
        self.counts = {"recorded": 0, "edge": 0, "hypothesis": 0, "skipped_timeout": 0}
        self.timed: list = []  # recorded inputs both finished on: the benchmark set

    def check(self, args: list, origin: str) -> bool:
        a1, a2 = copy.deepcopy(args), copy.deepcopy(args)
        t0 = time.perf_counter()
        k1, v1 = call_with_timeout(self.orig, a1, self.timeout)
        dt = time.perf_counter() - t0
        if k1 == "timeout":
            self.counts["skipped_timeout"] += 1
            return True  # the original is too slow on it: no reference
        k2, v2 = call_with_timeout(self.new, a2, max(self.timeout, 5 * dt))
        self.counts[origin] += 1
        what = None
        if k2 == "timeout":
            what = "the suggestion timed out"
        elif k1 != k2:
            what = (f"original {'raised ' + type(v1).__name__ if k1 == 'exc' else 'returned'}, "
                    f"suggestion {'raised ' + type(v2).__name__ if k2 == 'exc' else 'returned'}")
        elif k1 == "exc" and type(v1) is not type(v2):
            what = f"exception type differs: {type(v1).__name__} vs {type(v2).__name__}"
        elif k1 == "ok" and not same_state(v1, v2):
            what = "result differs"
        elif not same_state(a1, a2):
            what = "arguments are left in a different state (mutation differs)"
        if what is None:
            if origin == "recorded":
                self.timed.append(args)
            return True
        self.failures.append({"origin": origin, "what": what, "args_repr": repr_short(args),
                              "expected": repr_short(v1), "got": repr_short(v2)})
        return False

    def run(self, samples: list, budget: float) -> None:
        for s in samples:
            if not self.check(s, "recorded") and len(self.failures) >= 6:
                return
        base = samples[0] if samples else None
        if base is not None:
            for i, t in enumerate(self.sig):
                for v in edge_values(t):
                    args = list(copy.deepcopy(base))
                    args[i] = v
                    if not self.check(args, "edge") and len(self.failures) >= 6:
                        return
        if not self.failures and samples:
            self.hypothesis(samples, budget)

    def hypothesis(self, samples: list, budget: float) -> None:
        from hypothesis import HealthCheck, Phase, given, settings
        from hypothesis import strategies as st

        strats = []
        for i, t in enumerate(self.sig):
            vals = [s[i] for s in samples]
            if t[0] == "Any":
                # An object (a method's `self`, a graph): no generator, so draw it from the recorded
                # values while the plain-data arguments around it are generated.
                uniq = list({pickle.dumps(v, protocol=5): v for v in vals}.values())[:20]
                strats.append(st.sampled_from(uniq))
                continue
            o: dict = {}
            _observed(t, vals, o)
            try:
                strats.append(strategy(t, o))
            except ValueError:
                return
        strat = st.tuples(*strats)
        deadline = time.perf_counter() + budget

        @settings(max_examples=300, deadline=None, database=None, derandomize=True,
                  suppress_health_check=list(HealthCheck), phases=[Phase.generate, Phase.shrink],
                  report_multiple_bugs=False)
        @given(strat)
        def prop(x):
            if time.perf_counter() > deadline:
                return
            if not self.check(list(x), "hypothesis"):
                raise AssertionError("mismatch")

        try:
            prop()
        except AssertionError:
            pass

    def benchmark(self, samples: list) -> dict:
        uniq = list({pickle.dumps(s, protocol=5): s for s in samples}.values())[:12]
        t_orig = t_new = 0.0
        per = []
        for s in uniq:
            a = time_call(self.orig, copy.deepcopy(s), target=0.05)
            b = time_call(self.new, copy.deepcopy(s), target=0.05)
            t_orig, t_new = t_orig + a, t_new + b
            per.append(a / b if b else 0.0)
        return {"python_seconds": t_orig, "suggestion_seconds": t_new,
                "speedup": t_orig / t_new if t_new else 0.0, "per_input": per, "n_inputs": len(uniq)}


def check(job: dict) -> dict:
    t0 = time.perf_counter()
    samples = load_samples(job)
    c = Checker(job)
    c.run(samples, float(job.get("hypothesis_budget", 20.0)))
    res = {"correct": not c.failures and c.counts["recorded"] > 0, "failures": c.failures, "counts": c.counts}
    if not c.counts["recorded"]:
        res["error"] = "no recorded input could be checked"
    if res["correct"]:
        res["bench"] = c.benchmark(c.timed)
    res["seconds"] = time.perf_counter() - t0
    return res


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    job = json.loads(open(argv[0]).read())
    try:
        res = check(job)
    except Exception:  # noqa: BLE001
        res = {"correct": False, "error": traceback.format_exc()[-3000:], "failures": []}
    with open(argv[1], "w") as f:
        json.dump(res, f, default=repr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
