"""Runtime type and input capture via ``sys.monitoring`` (PEP 669).

Design: a PY_START callback records the argument type signature of the first
``max_signature_calls`` calls of every Python function, and deep-copies up to
``max_samples`` argument tuples when they are bounded plain data. After that
budget the callback returns ``sys.monitoring.DISABLE`` so the location is never
reported again: steady-state overhead is zero for that function. PY_RETURN is
handled the same way to observe return types.

Limitation (documented): signatures are observed from the *first* calls of a
function only. Later calls with other types are still safe because native
guards re-check every argument, but they may not be specialised.
"""

from __future__ import annotations

import copy
import sys
import threading
import types
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .rtypes import plain_size, type_of

TOOL_ID = 5  # sys.monitoring.OPTIMIZER_ID
_SKIP_FLAGS = 0x20 | 0x80 | 0x100 | 0x200  # generator, coroutine, iterable coroutine, async generator
_PKG_DIR = str(Path(__file__).resolve().parent)


@dataclass
class CodeStats:
    argnames: tuple[str, ...]
    has_varargs: bool
    calls: int = 0
    returns: int = 0
    other_thread_calls: int = 0  # observed calls made on a thread other than the profiled one
    signatures: Counter = field(default_factory=Counter)
    return_types: Counter = field(default_factory=Counter)
    samples: list = field(default_factory=list)
    large: int = 0      # number of samples above the regular size cap
    unsampled: int = 0  # calls whose inputs were not plain data / too large
    # Methods only (first parameter named ``self``): exact receiver types, and how
    # each attribute name used by the code resolves on the receiver. Used by the
    # method what-if analysis (methods.py); not needed to optimise functions.
    self_types: Counter | None = None
    obj_samples: list = field(default_factory=list)  # pickled argument tuples (non-plain inputs)
    obj_attempts: int = 0
    self_attrs: dict | None = None   # name -> Counter of kinds (a type, "class:<type>", "method", ...)
    # receiver type name -> its MRO as [module, qualname, file or None] (object excluded), recorded
    # once per type: lets the Cython backend specialise a base-class method for an observed subclass.
    self_mro: dict | None = None


_MISSING = object()
MAX_OBJ_SAMPLES = 12
MAX_OBJ_BYTES = 2 << 20
_SKIP_OBJ_MODULES = ("torch", "numpy", "tensorflow", "jax", "pandas", "pyarrow")


class _Full(Exception):
    pass


class _BoundedWriter:
    def __init__(self, limit: int):
        self.buf, self.n, self.limit = [], 0, limit

    def write(self, b) -> int:
        self.n += len(b)
        if self.n > self.limit:
            raise _Full
        self.buf.append(bytes(b))
        return len(b)


_IN_PICKLE = False


def _default_reduce(cls) -> bool:
    return (cls.__reduce_ex__ is object.__reduce_ex__ and cls.__reduce__ is object.__reduce__
            and getattr(cls, "__getstate__", object.__getstate__) is object.__getstate__)


def pickle_bounded(args: list) -> bytes | None:
    """Pickle a call's arguments for later validation of Cython units, or None when they are
    unpicklable, larger than MAX_OBJ_BYTES, hold tensors/arrays (expensive and out of scope), or
    when a top-level argument customises pickling (that would run application code, possibly on a
    half-initialised object, inside the monitoring callback).

    Pickling can still call application code for nested objects; ``_IN_PICKLE`` stops the
    recorder from observing (and recursively pickling) those calls."""
    global _IN_PICKLE
    import pickle

    for a in args:
        cls = type(a)
        if cls.__module__.split(".")[0] in _SKIP_OBJ_MODULES:
            return None
        if cls.__module__ != "builtins" and not _default_reduce(cls):
            return None
    w = _BoundedWriter(MAX_OBJ_BYTES)
    _IN_PICKLE = True
    try:
        pickle.Pickler(w, protocol=5).dump(list(args))
    except BaseException:  # noqa: BLE001 - unpicklable, too large, RecursionError, failing __reduce__
        return None
    finally:
        _IN_PICKLE = False
    return b"".join(w.buf)


def _static_lookup(cls: type, name: str):
    for k in cls.__mro__:
        d = k.__dict__
        if name in d:
            return d[name]
    return _MISSING


def attr_kind(obj, name: str) -> str | None:
    """How ``obj.name`` resolves, without running any attribute code.

    Returns a plain-data type (instance attribute), ``class:<type>`` (plain value
    found on the class), ``method``, ``descriptor`` (property, staticmethod, slots,
    any object with ``__get__``), ``dynamic`` (custom ``__getattribute__``), or
    None when the name is not an attribute of ``obj`` at all.
    """
    cls = type(obj)
    if cls.__getattribute__ is not object.__getattribute__:
        return "dynamic"
    v = _static_lookup(cls, name)
    if v is not _MISSING and (hasattr(type(v), "__set__") or hasattr(type(v), "__delete__")):
        return "descriptor"  # data descriptors win over the instance dict
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict) and name in d:
        v = d[name]
        if isinstance(v, types.FunctionType) and "<" not in v.__qualname__:
            # A function stored on the instance (``self.key = key_func``): which one, so a native
            # version can be specialised for it behind an identity guard.
            return f"func:{v.__module__}|{v.__qualname__}|{v.__code__.co_firstlineno}|{v.__code__.co_filename}"
        return type_of(v)
    if v is _MISSING:
        return None
    if isinstance(v, types.FunctionType):
        return "method"
    if hasattr(type(v), "__get__"):
        return "descriptor"
    return "class:" + type_of(v)


def _record_self(st: CodeStats, code, obj) -> None:
    cls = type(obj)
    tname = f"{cls.__module__}.{cls.__qualname__}"
    st.self_types[tname] += 1
    if st.self_mro is not None and tname not in st.self_mro and len(st.self_mro) < 8:
        st.self_mro[tname] = [[k.__module__, k.__qualname__, getattr(sys.modules.get(k.__module__), "__file__", None)]
                              for k in cls.__mro__ if k is not object]
    for name in code.co_names:  # every attribute/global name the code uses
        kind = attr_kind(obj, name)
        if kind is not None:
            st.self_attrs.setdefault(name, Counter())[kind] += 1


class Recorder:
    def __init__(self, max_signature_calls: int = 256, max_samples: int = 24, max_sample_elements: int = 200_000,
                 max_large_samples: int = 1, max_large_elements: int = 3_000_000):
        self.max_calls = max_signature_calls
        self.max_samples = max_samples
        self.max_elems = max_sample_elements
        # Hot functions are often called once or twice with a very large input;
        # keep a couple of those so validation and benchmarking use realistic sizes.
        self.max_large = max_large_samples
        self.max_large_elems = max_large_elements
        self.stats: dict = {}  # code -> CodeStats
        self._skip: set = set()
        self.main = threading.get_ident()
        self.other_threads: set = set()  # idents of other threads seen running Python
        self._active = False

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> bool:
        self.main = threading.get_ident()
        mon = sys.monitoring
        try:
            mon.use_tool_id(TOOL_ID, "rust-in-time")
        except ValueError:
            return False  # another optimizer tool is registered; profile without types
        mon.register_callback(TOOL_ID, mon.events.PY_START, self._on_start)
        mon.register_callback(TOOL_ID, mon.events.PY_RETURN, self._on_return)
        mon.set_events(TOOL_ID, mon.events.PY_START | mon.events.PY_RETURN)
        self._active = True
        return True

    def stop(self) -> None:
        if not self._active:
            return
        mon = sys.monitoring
        mon.set_events(TOOL_ID, 0)
        mon.register_callback(TOOL_ID, mon.events.PY_START, None)
        mon.register_callback(TOOL_ID, mon.events.PY_RETURN, None)
        mon.free_tool_id(TOOL_ID)
        self._active = False

    # -- callbacks -----------------------------------------------------------
    def _new_stats(self, code) -> CodeStats | None:
        if code.co_flags & _SKIP_FLAGS:
            return None
        name = code.co_name
        if name.startswith("<"):
            return None
        fn = code.co_filename
        if fn.startswith("<") or fn.startswith(_PKG_DIR):
            return None
        n = code.co_argcount + code.co_kwonlyargcount
        has_var = bool(code.co_flags & 0x0C)
        st = CodeStats(argnames=tuple(code.co_varnames[:n]), has_varargs=has_var)
        if n and code.co_varnames[0] == "self" and "." in code.co_qualname:
            st.self_types, st.self_attrs, st.self_mro = Counter(), {}, {}
        return st

    def _on_start(self, code, offset):
        if _IN_PICKLE:  # application code run by pickling a sample: not observed
            return None
        tid = threading.get_ident()
        if tid != self.main:
            self.other_threads.add(tid)
        st = self.stats.get(code)
        if st is None:
            if code in self._skip:
                return sys.monitoring.DISABLE
            st = self._new_stats(code)
            if st is None:
                self._skip.add(code)
                return sys.monitoring.DISABLE
            self.stats[code] = st
        st.calls += 1
        if tid != self.main:
            st.other_thread_calls += 1
        try:
            frame = sys._getframe(1)
            loc = frame.f_locals
            args = [loc[a] for a in st.argnames]
        except Exception:
            return sys.monitoring.DISABLE
        st.signatures[tuple(type_of(a) for a in args)] += 1
        if st.self_attrs is not None and args:
            try:
                _record_self(st, code, args[0])
            except Exception:
                st.self_attrs = st.self_types = st.self_mro = None
        if len(st.samples) < self.max_samples:
            total = 0
            ok = True
            # Only walk past the regular cap while large-sample quota remains.
            cap = self.max_large_elems if st.large < self.max_large else self.max_elems
            for a in args:
                n = plain_size(a, cap - total)
                if n < 0 or total + n > cap:
                    ok = False
                    break
                total += n
            if ok and total > self.max_elems:
                ok = st.large < self.max_large
                st.large += ok
            if ok:
                st.samples.append(copy.deepcopy(args))
            else:
                st.unsampled += 1
                if (st.obj_attempts < 3 * MAX_OBJ_SAMPLES and len(st.obj_samples) < MAX_OBJ_SAMPLES
                        and not (code.co_name.startswith("__") and code.co_name.endswith("__"))):
                    st.obj_attempts += 1
                    blob = pickle_bounded(args)
                    if blob is not None:
                        st.obj_samples.append(blob)
        if st.calls >= self.max_calls:
            return sys.monitoring.DISABLE
        return None

    def _on_return(self, code, offset, retval):
        if _IN_PICKLE:
            return None
        st = self.stats.get(code)
        if st is None:
            return sys.monitoring.DISABLE
        st.returns += 1
        st.return_types[type_of(retval)] += 1
        if st.returns >= self.max_calls:
            return sys.monitoring.DISABLE
        return None
