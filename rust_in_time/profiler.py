"""Profile a target run: exclusive/inclusive times (cProfile), runtime types
and representative inputs (Recorder), native-vs-Python time split.

cProfile in CPython >= 3.12 is driven by sys.monitoring and records C calls
(``{built-in method ...}``, ``{method 'matmul' of 'torch._C...'}``) as separate
entries. A Python function's ``tottime`` therefore *excludes* time spent in
native callees: it is the function's own interpreter overhead, which is what
RiT can hope to remove. Inclusive time is reported but never used for ranking.

cProfile's monitoring callbacks fire on every thread but keep a single call stack, so when
other threads run Python (autograd hooks, loader pools, ``threading`` workers) the times of
functions on both sides are mixed up: an autograd hook can show seconds of "self time" that
the main thread spent waiting. The recorder notes which functions ran off the profiled
thread; selection rejects them, and the report warns.
"""

from __future__ import annotations

import cProfile
import gc
import json
import math
import pstats
import time
import types
from pathlib import Path

from .candidates import is_wait
from .config import settings, sha256
from .recorder import Recorder
from .rtypes import encode

_PLAIN_CONST = (int, float, str, bool, type(None))
_PKG_DIR = str(Path(__file__).resolve().parent)


def _const_value(v):
    if type(v) in _PLAIN_CONST:
        return True
    if type(v) is tuple:
        return all(_const_value(x) for x in v)
    return False


class Profile:
    def __init__(self):
        s = settings()
        self.recorder = Recorder(s.max_signature_calls, s.max_samples, s.max_sample_elements)
        self.cprofile = cProfile.Profile()
        self.t0 = 0.0
        self.wall = 0.0
        self.types_enabled = False

    def __enter__(self):
        self.types_enabled = self.recorder.start()
        self.t0 = time.perf_counter()
        self.cprofile.enable()
        return self

    def __exit__(self, *exc):
        self.cprofile.disable()
        self.wall = time.perf_counter() - self.t0
        self.recorder.stop()
        return False

    # ------------------------------------------------------------------
    def collect(self, target: dict, top: int = 150) -> tuple[dict, dict]:
        """Return (profile_json, samples_by_function_id)."""
        st = pstats.Stats(self.cprofile).stats  # (file, line, name) -> (cc, nc, tt, ct, callers)
        py_entries, native_entries = [], []
        for (fname, line, name), (cc, nc, tt, ct, callers) in st.items():
            row = {"file": fname, "line": line, "name": name, "ncalls": nc, "primcalls": cc,
                   "tottime": tt, "cumtime": ct,
                   "callers": sorted(([f, ln, n, cnt[0]] for (f, ln, n), cnt in callers.items()),
                                     key=lambda x: -x[3])[:8]}
            if fname.startswith(_PKG_DIR):
                continue  # RiT's own launcher frames
            (native_entries if fname == "~" else py_entries).append(row)
        python_tt = sum(r["tottime"] for r in py_entries)
        native_tt = sum(r["tottime"] for r in native_entries)
        py_entries.sort(key=lambda r: r["tottime"], reverse=True)
        native_entries.sort(key=lambda r: r["tottime"], reverse=True)

        by_loc = {}
        for code, cs in self.recorder.stats.items():
            by_loc[(code.co_filename, code.co_firstlineno, code.co_name)] = (code, cs)

        funcs, samples, obj_samples = [], {}, {}
        for row in py_entries[:top]:
            key = (row["file"], row["line"], row["name"])
            code, cs = by_loc.get(key, (None, None))
            fid = sha256(f"{row['file']}:{row['line']}:{row['name']}")[:16]
            row["id"] = fid
            if code is not None:
                row["qualname"] = code.co_qualname
                row["argnames"] = list(cs.argnames)
                row["has_varargs"] = cs.has_varargs
                row["signatures"] = [{"sig": list(sig), "count": n} for sig, n in cs.signatures.most_common(8)]
                row["return_types"] = dict(cs.return_types.most_common(8))
                row["observed_calls"] = cs.calls
                if cs.other_thread_calls:
                    row["other_thread_calls"] = cs.other_thread_calls
                row["unsampled_calls"] = cs.unsampled
                if cs.self_attrs is not None:
                    row["self_types"] = dict(cs.self_types.most_common(4))
                    row["self_attrs"] = {k: dict(v.most_common(4)) for k, v in cs.self_attrs.items()}
                    row["self_mro"] = {t: cs.self_mro[t] for t in row["self_types"] if t in (cs.self_mro or {})}
                if cs.obj_samples:
                    obj_samples[fid] = list(cs.obj_samples)
                    row["n_obj_samples"] = len(cs.obj_samples)
                if cs.samples:
                    try:
                        samples[fid] = [encode(s) for s in cs.samples]
                        row["n_samples"] = len(cs.samples)
                    except TypeError:
                        pass
                fn = _function_for(code)
                if fn is not None:
                    row["module"] = getattr(fn, "__module__", None)
                    row["globals"] = _referenced_globals(fn)
            funcs.append(row)

        tot = python_tt + native_tt
        prof = {
            "version": 1,
            "target": target,
            "created": time.time(),
            "wall_time": self.wall,
            "types_recorded": self.types_enabled,
            "python_tottime": python_tt,
            "native_tottime": native_tt,
            "wait_tottime": sum(r["tottime"] for r in native_entries if is_wait(r["name"])),
            "python_share": python_tt / tot if tot else 0.0,
            # cProfile (3.12+) keeps one call stack for every thread: when other threads run Python,
            # self times are mixed across threads.
            "other_threads": len(self.recorder.other_threads),
            "functions": funcs,
            "native_top": native_entries[:25],
        }
        self.obj_samples = obj_samples
        return prof, samples


def _function_for(code):
    for ref in gc.get_referrers(code):
        if isinstance(ref, types.FunctionType) and ref.__code__ is code:
            return ref
    return None


def _referenced_globals(fn) -> dict:
    """Snapshot the values of plain constant globals a function reads."""
    out = {}
    g = fn.__globals__
    for name in _all_names(fn.__code__):
        if name in g:
            v = g[name]
            if _const_value(v):
                try:
                    out[name] = {"value": encode(v), "kind": "const"}
                except TypeError:
                    pass
            elif isinstance(v, types.FunctionType):
                out[name] = {"kind": "function", "module": v.__module__, "qualname": v.__qualname__,
                             "file": v.__code__.co_filename}
            elif isinstance(v, types.ModuleType):
                out[name] = {"kind": "module", "module": v.__name__}
            elif _is_plain_namedtuple(v):
                out[name] = {"kind": "namedtuple", "type": v.__name__}
            else:
                out[name] = {"kind": "other", "type": type(v).__name__}
    return out


def _is_plain_namedtuple(v) -> bool:
    """A class made by collections.namedtuple and not subclassed: calling it only builds a tuple."""
    return (isinstance(v, type) and v.__bases__ == (tuple,) and isinstance(getattr(v, "_fields", None), tuple)
            and hasattr(v, "_make") and type(v) is type)


def _all_names(code) -> set:
    names = set(code.co_names)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            names |= _all_names(c)
    return names


def save_profile(prof: dict, samples: dict, path: Path, obj_samples: dict | None = None) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "profile.json").write_text(json.dumps(prof, indent=1, default=_json_default))
    (path / "samples.json").write_text(json.dumps(samples))
    if obj_samples:
        import pickle

        # Pickled argument tuples of non-plain calls (Cython units). Written and read only by RiT,
        # in RIT_HOME; loading them unpickles the application's own objects.
        (path / "samples_obj.pkl").write_bytes(pickle.dumps(obj_samples, protocol=5))


def load_obj_samples(path: Path) -> dict:
    p = path / "samples_obj.pkl"
    if not p.exists():
        return {}
    import pickle

    return pickle.loads(p.read_bytes())


def _json_default(o):
    if isinstance(o, float) and not math.isfinite(o):
        return repr(o)
    return str(o)


def load_profile(path: Path) -> tuple[dict, dict]:
    prof = json.loads((path / "profile.json").read_text())
    sp = path / "samples.json"
    samples = json.loads(sp.read_text()) if sp.exists() else {}
    return prof, samples
