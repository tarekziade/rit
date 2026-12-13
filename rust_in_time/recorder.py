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
    signatures: Counter = field(default_factory=Counter)
    return_types: Counter = field(default_factory=Counter)
    samples: list = field(default_factory=list)
    large: int = 0      # number of samples above the regular size cap
    unsampled: int = 0  # calls whose inputs were not plain data / too large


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
        self._active = False

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> bool:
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
        return CodeStats(argnames=tuple(code.co_varnames[:n]), has_varargs=has_var)

    def _on_start(self, code, offset):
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
        try:
            frame = sys._getframe(1)
            loc = frame.f_locals
            args = [loc[a] for a in st.argnames]
        except Exception:
            return sys.monitoring.DISABLE
        st.signatures[tuple(type_of(a) for a in args)] += 1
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
        if st.calls >= self.max_calls:
            return sys.monitoring.DISABLE
        return None

    def _on_return(self, code, offset, retval):
        st = self.stats.get(code)
        if st is None:
            return sys.monitoring.DISABLE
        st.returns += 1
        st.return_types[type_of(retval)] += 1
        if st.returns >= self.max_calls:
            return sys.monitoring.DISABLE
        return None
