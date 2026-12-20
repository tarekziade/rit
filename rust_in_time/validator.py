"""Differential validation and benchmarking of a native candidate.

Runs in a separate, sandboxed process (``python -m rust_in_time.validator job.json out.json``)
because the extension under test is untrusted code.

Layers:
1. replay of recorded inputs;
2. deterministic edge cases derived from the type signature;
3. property-based testing with Hypothesis (bounds informed by observed inputs);
4. guard tests: wrong types / subclasses must reach the Python fallback;
5. dynamic purity checks: the Python reference must not mutate its arguments,
   and its result must not alias them (native code returns fresh objects);
6. benchmark of the complete call path (guards + conversion + native body).

Passing all of this does NOT prove equivalence; it bounds the risk. The
dispatcher's shadow execution and deoptimisation are the runtime backstop.
"""

from __future__ import annotations

import copy
import enum
import importlib.machinery
import importlib.util
import json
import math
import signal
import sys
import time
import traceback

from . import rtypes
from .rtypes import decode, encode, parse, strict_equal, type_of


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def call_with_timeout(fn, args, seconds: float):
    """('ok', value) | ('exc', exception) | ('timeout', None)"""
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return ("ok", fn(*args))
    except _Timeout:
        return ("timeout", None)
    except RecursionError as e:
        return ("exc", e)
    except Exception as e:  # noqa: BLE001 - we compare exception types
        return ("exc", e)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def load_extension(path: str, modname: str):
    loader = importlib.machinery.ExtensionFileLoader(modname, path)
    spec = importlib.util.spec_from_file_location(modname, path, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _mutable_ids(x, acc: list):
    t = type(x)
    if t is list:
        acc.append(id(x))
        for y in x:
            _mutable_ids(y, acc)
    elif t is dict:
        acc.append(id(x))
        for y in x.values():
            _mutable_ids(y, acc)
    elif t is tuple:
        for y in x:
            _mutable_ids(y, acc)


def alias_problem(result, args) -> str | None:
    arg_ids: list = []
    for a in args:
        _mutable_ids(a, arg_ids)
    out_ids: list = []
    _mutable_ids(result, out_ids)
    s = set(arg_ids)
    if any(i in s for i in out_ids):
        return "result aliases a (part of an) argument; native code would return a copy"
    if len(out_ids) != len(set(out_ids)):
        return "result contains the same mutable object more than once; native code would return copies"
    return None


# ---------------------------------------------------------------------------
# Edge cases and strategies
# ---------------------------------------------------------------------------

EDGE_INTS = [0, 1, -1, 2, -2, 3, 7, -7, 10, 100, -100, 2**31, -(2**31), 2**53 + 1, 2**62, 2**63 - 1, -(2**63),
             2**63, -(2**63) - 1, 10**20]
EDGE_FLOATS = [0.0, -0.0, 1.0, -1.0, 0.5, -2.5, 0.1, 1e-310, 1e308, -1e308, 2.0**53, float("inf"), float("-inf"),
               float("nan")]
EDGE_STRS = ["", " ", "a", "A b", "ab ba", "\t\n x \x1c", "é", "日本語", "ß", "İ", "a" * 64, "1 2 3", "-5", "x y",
             "  lead", "trail  "]


def edge_values(t) -> list:
    k = t[0]
    if k == "int":
        return EDGE_INTS
    if k == "float":
        return EDGE_FLOATS
    if k == "str":
        return EDGE_STRS
    if k == "bool":
        return [True, False]
    if k == "opt":
        return [None] + edge_values(t[1])[:6]
    if k == "list":
        ev = edge_values(t[1])
        return [[], ev[:1], ev[:4], ev[:8], list(reversed(ev[:8])), ev[:1] * 5]
    if k == "tuple":
        evs = [edge_values(x) for x in t[1]]
        return [tuple(e[i % len(e)] for e in evs) for i in range(4)]
    if k == "dict":
        ks, vs = edge_values(t[1]), edge_values(t[2])
        return [{}, {ks[0]: vs[0]}, {ks[i]: vs[i % len(vs)] for i in range(min(4, len(ks)))}]
    return []


def _observed(t, vals, acc: dict):
    """Collect observed bounds per type kind (for strategy ranges)."""
    k = t[0]
    for v in vals:
        if v is None:
            continue
        if k == "int":
            acc.setdefault("ints", []).append(v)
        elif k == "float":
            if math.isfinite(v):
                acc.setdefault("floats", []).append(v)
        elif k == "str":
            acc.setdefault("strlen", []).append(len(v))
            acc["ascii"] = acc.get("ascii", True) and v.isascii()
        elif k == "list":
            acc.setdefault("lens", []).append(len(v))
            _observed(t[1], v[:2000], acc.setdefault("elem", {}))
        elif k == "dict":
            acc.setdefault("lens", []).append(len(v))
            _observed(t[1], list(v.keys())[:2000], acc.setdefault("key", {}))
            _observed(t[2], list(v.values())[:2000], acc.setdefault("val", {}))
        elif k == "tuple":
            for i, sub in enumerate(t[1]):
                _observed(sub, [v[i]], acc.setdefault(f"t{i}", {}))
        elif k == "opt":
            _observed(t[1], [v], acc.setdefault("inner", {}))


def strategy(t, obs: dict, scale: float = 1.0):
    """Hypothesis strategy for type tree `t`; `scale` widens observed bounds
    (used by the N-version oracle stage to go beyond what Python can check)."""
    from hypothesis import strategies as st

    k = t[0]
    if k == "int":
        ints = obs.get("ints") or [0, 100]
        lo, hi = min(ints), max(ints)
        if scale != 1.0:
            lo, hi = int(lo * scale) if lo < 0 else lo, int(hi * scale)
        span = max(abs(lo), abs(hi), 16)
        if scale != 1.0:
            # Oracle stage: stay within (scaled) observed magnitudes. Arbitrary 64-bit
            # ints are exercised against CPython in the hypothesis stage; here they would
            # only make the reference implementation allocate e.g. `[0] * 10**9`.
            return st.one_of(st.integers(min(lo, 0) - 2, hi + 2), st.sampled_from(EDGE_INTS[:8]))
        return st.one_of(
            st.integers(min(lo, 0) - 2, hi + 2),
            st.integers(-span * 2, span * 2),
            st.sampled_from(EDGE_INTS[:8]),
            st.integers(-(2**64), 2**64),
        )
    if k == "float":
        fl = obs.get("floats") or [0.0, 1.0]
        lo, hi = min(fl), max(fl)
        return st.one_of(st.floats(min(lo, 0.0) - 1, hi + 1), st.floats(), st.sampled_from(EDGE_FLOATS))
    if k == "bool":
        return st.booleans()
    if k == "str":
        mx = min(max(obs.get("strlen") or [16]) * 2, 400)
        ascii_txt = st.text(alphabet=st.characters(min_codepoint=9, max_codepoint=126), max_size=mx)
        uni = st.text(max_size=min(mx, 64))
        words = st.lists(st.sampled_from(["a", "the", "B", "42", "x-y", "é", " ", "\t", "\n", ".", ","]),
                         max_size=min(mx, 40)).map("".join)
        return st.one_of(ascii_txt, words, uni) if obs.get("ascii", True) else st.one_of(uni, ascii_txt, words)
    if k == "None":
        return st.none()
    if k == "opt":
        return st.one_of(st.none(), strategy(t[1], obs.get("inner", {}), scale))
    if k == "list":
        mx = min(int((max(obs.get("lens") or [8]) * 2 + 2) * min(scale, 10)), 600 if scale == 1.0 else 20000)
        return st.lists(strategy(t[1], obs.get("elem", {}), scale), max_size=mx)
    if k == "tuple":
        return st.tuples(*[strategy(sub, obs.get(f"t{i}", {}), scale) for i, sub in enumerate(t[1])])
    if k == "dict":
        mx = min(int((max(obs.get("lens") or [8]) * 2 + 2) * min(scale, 10)), 300 if scale == 1.0 else 5000)
        return st.dictionaries(strategy(t[1], obs.get("key", {}), scale), strategy(t[2], obs.get("val", {}), scale),
                               max_size=mx)
    raise ValueError(f"no strategy for {t}")


class _IntSub(int):
    pass


class _StrSub(str):
    pass


class _Color(enum.IntEnum):
    RED = 1


GUARD_PROBES = [True, 1.5, "s", None, [1], (1,), {1: 2}, _IntSub(3), _StrSub("q"), _Color.RED, 2**70, [True], [1.0], ["\ud800"]]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class Validator:
    def __init__(self, job: dict):
        self.job = job
        ns: dict = {"__name__": "rit_bundle"}
        exec(compile(job["bundle"], "<rit-bundle>", "exec"), ns)
        self.ns = ns
        self.py = ns[job["qualname"]]
        self.mod = load_extension(job["so_path"], job["modname"])
        self.mod.set_fallback(self.py)
        self.mod.set_comparator(strict_equal)
        self.sig = [parse(t) for t in job["signature"]]
        self.sig_str = job["signature"]
        self.timeout = job.get("call_timeout", 2.0)
        self.failures: list = []
        self.counts = {"checked": 0, "skipped_timeout": 0, "native_fallback": 0, "panics": 0, "exceptions_matched": 0}
        self.impure: str | None = None
        self.marker: str | None = job.get("marker")

    # One differential check of the raw native body against Python.
    def check(self, args: list, origin: str) -> bool:
        self._mark(origin, args)
        a_py = copy.deepcopy(args)
        pristine = copy.deepcopy(args)
        kind, py_val = call_with_timeout(self.py, a_py, self.timeout)
        if kind == "timeout":
            self.counts["skipped_timeout"] += 1
            return True
        if not strict_equal(a_py, pristine):
            self.impure = "the Python function mutates its arguments"
            return self._fail(origin, args, "Python reference mutated its arguments (impure)", None, None)
        if kind == "ok":
            ap = alias_problem(py_val, a_py)
            if ap:
                self.impure = ap
                return self._fail(origin, args, ap, None, None)
        self.counts["checked"] += 1
        try:
            n_val = ("ok", self.mod.raw(*copy.deepcopy(args)))
        except LookupError as e:
            if str(e).strip("'") in ("rit-fallback", "rit-guard"):
                self.counts["native_fallback"] += 1
                return True
            n_val = ("exc", e)
        except Exception as e:  # noqa: BLE001
            n_val = ("exc", e)
        except BaseException as e:  # pyo3 PanicException derives from BaseException
            if type(e).__name__ == "PanicException":
                self.counts["panics"] += 1
                return True  # contained: the dispatcher falls back to Python on panics
            raise
        if kind == "ok" and n_val[0] == "ok":
            if strict_equal(py_val, n_val[1]):
                return True
            return self._fail(origin, args, "different result", repr_short(py_val), repr_short(n_val[1]))
        if kind == "exc" and n_val[0] == "exc":
            if type(py_val) is type(n_val[1]):
                self.counts["exceptions_matched"] += 1
                return True
            return self._fail(origin, args, "different exception type",
                              type(py_val).__name__, type(n_val[1]).__name__)
        py_desc = repr_short(py_val) if kind == "ok" else f"raises {type(py_val).__name__}: {py_val}"
        n_desc = repr_short(n_val[1]) if n_val[0] == "ok" else f"raises {type(n_val[1]).__name__}: {n_val[1]}"
        return self._fail(origin, args, "result vs exception mismatch", py_desc, n_desc)

    def _mark(self, origin, args) -> None:
        """Record the input under test, so that if the parent kills this process
        (memory limit, hang) the failure can be attributed to an input."""
        if self.marker:
            try:
                with open(self.marker, "w") as f:
                    f.write(f"[{origin}] input {repr_short(args, 400)}")
            except OSError:
                pass

    def _fail(self, origin, args, what, expected, got) -> bool:
        if origin == "hypothesis":  # shrinking replays failures: keep only the latest (minimal) one
            self.failures = [f for f in self.failures if f["origin"] != "hypothesis"]
        if len(self.failures) < 20:
            try:
                enc = encode(list(args))
            except TypeError:
                enc = None
            self.failures.append({"origin": origin, "what": what, "args": enc, "args_repr": repr_short(args),
                                  "expected": expected, "got": got})
        return False

    def matches_signature(self, args) -> bool:
        if len(args) != len(self.sig_str):
            return False
        for a, t in zip(args, self.sig_str):
            at = type_of(a)
            if at != t and rtypes.unify(at, t) != t:
                return False
        return True

    def replay(self, samples: list) -> dict:
        n = 0
        for s in samples:
            self.check(s, "recorded")
            n += 1
        return {"n": n}

    def edges(self, base: list | None, samples: list) -> dict:
        n = 0
        base = base or [edge_values(t)[1 if len(edge_values(t)) > 1 else 0] for t in self.sig]
        for i, t in enumerate(self.sig):
            obs: dict = {}
            _observed(t, [s[i] for s in samples], obs)
            max_int = max((abs(x) for x in obs.get("ints", [])), default=0)
            for v in edge_values(t):
                # Mid-range ints are dangerous when they act as sizes ([0] * n):
                # keep them only near observed magnitudes. Overflow-boundary values
                # (>= 2**53) stay: allocations that large fail immediately.
                if type(v) is int and 10**7 < abs(v) < 2**40 and abs(v) > 4 * max_int:
                    continue
                args = list(base)
                args[i] = copy.deepcopy(v)
                self.check(args, "edge")
                n += 1
        return {"n": n}

    def hypothesis(self, samples: list, budget: float, seed: int) -> dict:
        from hypothesis import HealthCheck, Phase, given, settings
        from hypothesis import strategies as st

        obs = [dict() for _ in self.sig]
        for i, t in enumerate(self.sig):
            _observed(t, [s[i] for s in samples], obs[i])
        strat = st.tuples(*[strategy(t, o) for t, o in zip(self.sig, obs)])
        # Size the run from the cost of one Python call on representative inputs.
        t_call = 0.001
        if samples:
            t0 = time.perf_counter()
            for s in samples[:5]:
                call_with_timeout(self.py, copy.deepcopy(s), self.timeout)
            t_call = max((time.perf_counter() - t0) / min(5, len(samples)), 1e-5)
        n_examples = int(max(40, min(500, budget / (3 * t_call))))
        state = {"n": 0, "failed": False}
        deadline = time.perf_counter() + budget * 2

        @settings(max_examples=n_examples, deadline=None, database=None, derandomize=True,
                  suppress_health_check=list(HealthCheck), phases=[Phase.explicit, Phase.generate, Phase.shrink],
                  report_multiple_bugs=False)
        @given(strat)
        def prop(args):
            if time.perf_counter() > deadline and not state["failed"]:
                return
            state["n"] += 1
            if not self.check(list(args), "hypothesis"):
                state["failed"] = True
                raise AssertionError("mismatch")

        try:
            prop()
        except AssertionError:
            pass
        return {"n": state["n"], "max_examples": n_examples, "seed": seed}

    def oracle(self, samples: list, oracle_mod, budget: float) -> dict:
        """N-version differential testing: compare this (optimised) candidate with
        an independently synthesised implementation that already passed validation
        against CPython (the literal translation), on inputs up to 100x larger than
        observed — sizes where the Python reference is too slow to be the oracle."""
        from hypothesis import HealthCheck, Phase, given, settings
        from hypothesis import strategies as st

        obs = [dict() for _ in self.sig]
        for i, t in enumerate(self.sig):
            _observed(t, [s[i] for s in samples], obs[i])
        strat = st.tuples(*[strategy(t, o, scale=100.0) for t, o in zip(self.sig, obs)])
        state = {"n": 0, "skipped": 0}
        deadline = time.perf_counter() + budget

        def raw(mod, args):
            try:
                return ("ok", mod.raw(*copy.deepcopy(args)))
            except LookupError as e:
                if str(e).strip("'") in ("rit-fallback", "rit-guard"):
                    return ("fallback", None)
                return ("exc", e)
            except Exception as e:  # noqa: BLE001
                return ("exc", e)
            except BaseException as e:
                if type(e).__name__ == "PanicException":
                    return ("fallback", None)
                raise

        @settings(max_examples=300, deadline=None, database=None, derandomize=True,
                  suppress_health_check=list(HealthCheck), phases=[Phase.generate, Phase.shrink],
                  report_multiple_bugs=False)
        @given(strat)
        def prop(args):
            if time.perf_counter() > deadline:
                return
            args = list(args)
            self._mark("oracle", args)
            a = raw(oracle_mod, args)
            b = raw(self.mod, args)
            if a[0] == "fallback" or b[0] == "fallback":
                state["skipped"] += 1
                return
            state["n"] += 1
            same = (a[0] == b[0] == "ok" and strict_equal(a[1], b[1])) or \
                   (a[0] == b[0] == "exc" and type(a[1]) is type(b[1]))
            if not same:
                self._fail("hypothesis", args, "differs from the validated literal implementation (oracle)",
                           repr_short(a[1]), repr_short(b[1]))
                raise AssertionError("oracle mismatch")

        try:
            prop()
        except AssertionError:
            pass
        for f in self.failures:
            if f["origin"] == "hypothesis" and "oracle" in f["what"]:
                f["origin"] = "oracle"
        return {"n": state["n"], "skipped_fallback": state["skipped"]}

    def guard_tests(self, base: list | None) -> dict:
        """Wrong-typed arguments must produce exactly what Python produces."""
        if base is None:
            return {"n": 0}
        n = bad = 0
        for i in range(len(self.sig)):
            for probe in GUARD_PROBES:
                args = list(base)
                args[i] = probe
                if self.matches_signature(args):
                    continue
                n += 1
                pk, pv = call_with_timeout(self.py, copy.deepcopy(args), self.timeout)
                if pk == "timeout":
                    continue
                try:
                    nk, nv = "ok", self.mod.dispatch(*copy.deepcopy(args))
                except Exception as e:  # noqa: BLE001
                    nk, nv = "exc", e
                same = (pk == nk == "ok" and strict_equal(pv, nv)) or \
                       (pk == nk == "exc" and type(pv) is type(nv))
                if not same:
                    bad += 1
                    self._fail("guard", args, "guard did not preserve Python behaviour",
                               repr_short(pv), repr_short(nv))
        return {"n": n, "bad": bad}

    def benchmark(self, samples: list) -> dict:
        if not samples:
            return {}
        uniq = []
        seen = set()
        for s in samples:
            k = repr(s)[:2000]
            if k not in seen:
                seen.add(k)
                uniq.append(s)
        uniq = uniq[:12]
        self.mod.set_shadow(0, 0)
        before = dict(self.mod.stats())
        py_t = sum(time_call(self.py, s) for s in uniq)
        nat_t = sum(time_call(self.mod.dispatch, s) for s in uniq)
        after = dict(self.mod.stats())
        # Baseline as the application runs it: helpers RiT already serves natively installed.
        base_t, installed = py_t, []
        if self.job.get("installed"):
            from . import runtime

            runtime._INDEX = {"files": {"<bundle>": self.job["installed_entries"]}, "modules": {}}
            saved = {q: self.ns[q] for q in self.job["installed"] if q in self.ns}
            for q, keys in self.job["installed"].items():
                if q in saved:
                    new = runtime.install(saved[q], keys)
                    if new is not saved[q]:
                        self.ns[q] = new
                        installed.append(q)
            for _k, _q, m in runtime.ACTIVE:
                m.set_shadow(0, 0)
            try:
                if installed:
                    base_t = sum(time_call(self.py, s) for s in uniq)
            finally:
                self.ns.update(saved)
        native_frac = (after["native_ok"] - before["native_ok"]) / max(1, after["calls"] - before["calls"])
        self.mod.set_disabled(True)
        fb_t = time_call(self.mod.dispatch, uniq[0])
        py0 = time_call(self.py, uniq[0])
        self.mod.set_disabled(False)
        return {
            "samples": len(uniq),
            "python_seconds": py_t,
            "native_seconds": nat_t,
            "baseline_seconds": base_t,
            "installed_baseline": installed,
            "speedup": base_t / nat_t if nat_t > 0 else 0.0,
            "speedup_vs_python": py_t / nat_t if nat_t > 0 else 0.0,
            "native_fraction": native_frac,
            "fallback_overhead_ns": (fb_t - py0) * 1e9,
            "per_call_python_us": py_t / len(uniq) * 1e6,
            "per_call_native_us": nat_t / len(uniq) * 1e6,
        }


def time_call(fn, args, target: float = 0.02, repeats: int = 5) -> float:
    """Min-of-repeats per-call time with auto-ranged loop count."""
    n = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(n):
            fn(*args)
        dt = time.perf_counter() - t0
        if dt >= target or n >= 1 << 20:
            break
        n *= 4 if dt < target / 8 else 2
    best = dt / n
    for _ in range(repeats - 1):
        t0 = time.perf_counter()
        for _ in range(n):
            fn(*args)
        best = min(best, (time.perf_counter() - t0) / n)
    return best


def repr_short(v, limit: int = 300) -> str:
    try:
        r = repr(v)
    except Exception:  # noqa: BLE001
        r = f"<{type(v).__name__}>"
    return r if len(r) <= limit else r[:limit] + "...(truncated)"


def validate(job: dict) -> dict:
    t0 = time.perf_counter()
    v = Validator(job)
    raw = job.get("samples")
    if raw is None and job.get("samples_path"):
        with open(job["samples_path"]) as f:
            raw = json.load(f)
    samples = [decode(s) for s in raw or []]
    samples = [s for s in samples if v.matches_signature(s)]
    res: dict = {"stages": {}}
    res["stages"]["replay"] = v.replay(samples)
    base = samples[0] if samples else None
    res["stages"]["edge"] = v.edges(base, samples)
    if not v.impure:
        res["stages"]["hypothesis"] = v.hypothesis(samples, job.get("hypothesis_budget", 20.0), job.get("seed", 0))
    res["stages"]["guard"] = v.guard_tests(base)
    if job.get("oracle") and not v.failures:
        omod = load_extension(job["oracle"]["so_path"], job["oracle"]["modname"])
        res["stages"]["oracle"] = v.oracle(samples, omod, job.get("oracle_budget", 15.0))
    correct = not v.failures
    res["counts"] = v.counts
    res["failures"] = v.failures
    res["impure"] = v.impure
    res["correct"] = correct
    if correct:
        res["bench"] = v.benchmark(samples or ([base] if base else []))
    res["stats"] = dict(v.mod.stats())
    res["seconds"] = time.perf_counter() - t0
    return res


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    job = json.loads(open(argv[0]).read())
    try:
        if job.get("mode") == "tiers":
            from . import tiers

            with open(job["samples_path"]) as f:
                res = tiers.measure(job, [decode(s) for s in json.load(f)])
        else:
            res = validate(job)
    except Exception:  # noqa: BLE001
        res = {"correct": False, "error": traceback.format_exc()[-4000:], "failures": []}
    with open(argv[1], "w") as f:
        json.dump(res, f, default=repr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
