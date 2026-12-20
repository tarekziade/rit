"""Cython backend: synthesis prompts, safe-subset scanner, fixed dispatcher template, build.

RiT is hybrid (RESEARCH.md section 4.9): Rust for plain-data functions, Cython where Rust cannot
go (methods, object state, callbacks) and as a competing strategy for plain-data functions.

Trust boundary, mirroring the Rust side:

* the model writes only ``rit_impl`` (plus helpers) in a restricted, memory-safe Cython subset,
  enforced by :func:`scan` and by compiler directives forced at build time (bounds, wraparound,
  overflow and initialisation checks on, C division off);
* RiT appends a fixed dispatcher (:func:`dispatcher_source`) exposing the same interface as the
  Rust ``rit_runtime`` dispatcher (``dispatch``, ``raw``, ``set_fallback``, ``set_shadow``,
  ``stats``, ...), so validation, installation, shadow execution and deoptimisation are shared;
* units are pure, so *any* exception raised by ``rit_impl`` means "re-run the original Python":
  out-of-range indexing, C integer overflow and type errors all become fallbacks, the role panics
  play in Rust. Exact-type guards keep subclasses (and, for methods, subclass overrides) on the
  original path.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from . import rtypes, sandbox
from .transpiler import TECHNIQUES

FORCED_DIRECTIVES = ["language_level=3", "binding=True", "boundscheck=True", "wraparound=True",
                     "overflowcheck=True", "initializedcheck=True", "cdivision=False", "embedsignature=False"]
RESERVED = {"dispatch", "raw", "stats", "set_fallback", "set_comparator", "set_event_handler", "set_shadow",
            "set_disabled", "set_owner", "set_max_size", "set_reference", "set_stored"}

SYSTEM_PROMPT = """You are the code-synthesis backend of Rust in Time, a runtime that replaces hot, pure Python code with native code.
You write one Cython 3 source file (.pyx) defining a function `rit_impl` that must be observably equivalent to the given Python code for every input it can receive.
Your output is scanned, compiled, differentially tested against CPython (recorded inputs, edge cases, property-based testing, purity checks), then benchmarked. Wrong or slower code is discarded.
Reply with a single ```cython fenced code block and nothing else."""

SAFE_POLICY = """Memory-safe Cython subset (enforced by a scanner; violations are rejected before compilation):
- no pointer types, address-of (&x) or pointer casts; no PyMem_*/malloc/calloc/realloc/free;
- no cimport of cpython or libc, except `from libc.math cimport ...`;
- no `noexcept`, no `nogil`, no `cdef extern`, no `include`;
- no directive that disables boundscheck, wraparound, initializedcheck or overflowcheck, or enables cdivision.
The build forces boundscheck, wraparound, overflowcheck and initializedcheck on and cdivision off.
Allowed: C scalar types (int, long, long long, double, Py_ssize_t, bint, Py_UCS4), typed Python containers
(list, dict, str, tuple, set, frozenset), typed memoryviews over array.array or cython.view.array, cdef
functions and cdef classes, and ordinary Python objects and calls."""

COMMON_RULES = """Rules (CPython 3.13 is the specification):
- Define `def rit_impl({params})` with exactly these positional parameters. Helper cdef functions, cdef
  classes and module-level constants are fine. Do not define names starting with `_rit` or named
  dispatch, raw, stats, set_fallback, set_comparator, set_event_handler, set_shadow, set_disabled, set_owner,
  set_max_size, set_reference, set_stored.
- Fallback: if `rit_impl` raises ANY exception, the runtime re-runs the original Python code, which is
  always correct (it is pure) but slower. So you never need to reproduce Python's exceptions: raising
  (IndexError from a bounds check, OverflowError from a C integer, TypeError, ...) is how you decline an
  input. Make it rare on typical inputs, and never return a wrong value instead.
- Python ints are arbitrary precision: a C integer must never silently produce a wrong value
  (overflowcheck raises OverflowError, which is a fallback).
- Python `//` and `%` floor towards negative infinity; floats are IEEE double like Python; keep the
  floating-point operation order identical (results are compared bit-for-bit) unless a reordering is exact.
  builtin sum() over floats uses compensated summation in CPython 3.12+.
- str is a sequence of Unicode code points (Py_UCS4 for characters); str.split()/strip() without
  arguments use Python's Unicode whitespace set.
- Return exactly the values and types Python returns (int vs float vs bool, list vs tuple, dict order,
  same container types such as Counter), as new objects.
- No unbounded recursion in native code (it could overflow the C stack): use loops, or recursion
  whose depth is bounded by a small constant.
- Purity: never mutate the arguments, `self`, attributes of any object, or global state; no I/O,
  printing, files, os/sys/subprocess/socket/ctypes, eval/exec, getattr/setattr, threads, and no caching of
  results across calls (precomputed constant tables are fine)."""

STRATEGY = ("Strategy: OPTIMIZED. You are free to change the algorithm and data structures (e.g. replace a "
            "quadratic algorithm, precompute constant tables, avoid allocations, use C-typed loops) as long as "
            "the result is identical for EVERY possible input, including edge cases (empty inputs, negatives, "
            "zero, huge values, NaN/inf, non-ASCII text). Correctness beats speed: when unsure, stay literal. "
            "The input profile describes typical calls; optimize for it but stay correct for all inputs.\n\n"
            + TECHNIQUES.format(fallback="raise any exception; the runtime then re-runs the call in Python")
            .replace("Vec<Vec<_>>", "nested lists").replace("u64 word", "64-bit word"))


@dataclass
class CythonRequest:
    qualname: str          # "f" or "Class.method"
    kind: str              # "function" | "method"
    context: str           # Python source shown to the model (bundle or class + helpers)
    params: list           # including self for methods
    signature: list        # observed type strings, aligned with params ("Any" for objects)
    return_type: str | None
    input_profile: str = ""
    examples: str = ""

    def prompt(self) -> str:
        if self.kind == "method":
            cls, meth = self.qualname.split(".")
            what = (f"Method to implement: `{self.qualname}`. `rit_impl` replaces `{cls}.{meth}`; it receives the "
                    f"instance as its first argument `{self.params[0]}` and is only called when "
                    f"`type({self.params[0]}) is {cls}` exactly (subclasses run the original). Read instance and "
                    "class attributes through it as needed; inline or reimplement the other methods it calls.")
        else:
            what = f"Function to implement: `{self.qualname}`."
        sig = "\n".join(f"  {p}: {t}" for p, t in zip(self.params, self.signature))
        parts = [
            what,
            "Python source (the class or function, plus the module-level helpers, constants and imports it uses; "
            "helpers may come from several modules, shown under `# ---- module` headers: reimplement or inline "
            "them in your file, never import the application's own modules):",
            "```python\n" + self.context.rstrip() + "\n```",
            "Observed argument types (`Any` = an arbitrary Python object; plain types are guaranteed exact):\n" + sig
            + (f"\n  return: {self.return_type}" if self.return_type else ""),
            COMMON_RULES.replace("{params}", ", ".join(self.params)),
            SAFE_POLICY,
            STRATEGY,
        ]
        if self.input_profile:
            parts.append("Observed input profile (aggregate statistics only):\n" + self.input_profile)
        if self.examples:
            parts.append("Representative inputs (shared with user consent):\n" + self.examples)
        return "\n\n".join(parts)

    def repair(self, previous: str, problem: str) -> str:
        return (self.prompt() + "\n\nYour previous attempt:\n```cython\n" + previous.strip() + "\n```\n\n"
                "It was rejected:\n" + problem.strip()[:6000]
                + "\n\nFix the problem and reply with the complete corrected file in a single ```cython block.")


def extract_cython(text: str) -> str | None:
    """The last fenced block defining rit_impl (models sometimes post a corrected file after a
    false start), else the first block."""
    blocks = re.findall(r"```(?:cython|pyx|python)?[ \t]*\n(.*?)```", text, re.S)
    with_impl = [b for b in blocks if re.search(r"\bdef\s+([\w\[\]]+\s+)?rit_impl\s*\(", b)]
    return with_impl[-1] if with_impl else (blocks[0] if blocks else None)


# ---------------------------------------------------------------------------
# Scanner (memory-safe subset + capability restrictions)
# ---------------------------------------------------------------------------

_FORBIDDEN = [
    (r"\bcdef\s+extern\b|\bextern\s+from\b", "cdef extern"),
    (r"^\s*(import|from|cimport)\s+(os|sys|subprocess|socket|shutil|pathlib|ctypes|cffi|importlib|builtins|io|"
     r"posix|threading|multiprocessing|signal|pickle|marshal|gc|inspect)\b", "forbidden module"),
    (r"\bopen\s*\(|\bprint\s*\(|\binput\s*\(", "I/O"),
    (r"\b(eval|exec|compile|__import__|globals|locals|getattr|setattr|delattr|vars)\s*\(", "reflection/dynamic evaluation"),
    (r"^\s*include\s+['\"]", "include"),
    (r"libc\.stdio|libc\.signal|libc\.setjmp|cython\.parallel|\bprange\b|openmp", "forbidden C library / parallelism"),
    (r"\b(lru_cache|functools\.cache)\b", "caching"),
    (r"PyMem_|\bmalloc\b|\bcalloc\b|\brealloc\b|\bfree\s*\(", "manual memory"),
    (r"cimport\s+cpython|from\s+cpython|from\s+libc\.(?!math\b)\w+\s+cimport|cimport\s+libc\.(?!math\b)",
     "cimport outside libc.math"),
    (r"\bnoexcept\b", "noexcept"),
    (r"\bnogil\b", "nogil"),
    (r"(boundscheck|wraparound|initializedcheck|overflowcheck|nonecheck)\s*[=(]\s*False", "disables a safety check"),
    (r"cdivision\s*[=(]\s*True", "cdivision"),
    (r"<[^<>()\n]*\*\s*>", "pointer cast"),
    (r"(^|[=(,\[:>]\s*|\breturn\s+)&\s*[A-Za-z_]", "address-of"),
]


def _strip(src: str) -> str:
    src = re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', '""', src)
    src = re.sub(r"'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\"", '""', src)
    return "\n".join(line.split("#", 1)[0] if not line.lstrip().startswith("# cython:") else line
                     for line in src.splitlines())


def scan(src: str) -> list[str]:
    code = _strip(src)
    out = []
    for pat, why in _FORBIDDEN:
        m = re.search(pat, code, re.M)
        if m:
            out.append(f"{why}: `{m.group(0).strip()}`")
    # Pointer declarations: a `*` in the declaration part of a cdef/ctypedef/cpdef line (before any
    # `=` initialiser), e.g. `cdef int* p`, `cdef int f(double *x)`. `cdef x = a * b` is fine.
    for line in code.splitlines():
        s = line.strip()
        if re.match(r"(cdef|ctypedef|cpdef)\b", s) and "*" in s.split("=", 1)[0]:
            out.append(f"pointer type: `{s[:80]}`")
            break
    for name in sorted(RESERVED):
        if re.search(rf"^\s*(c?p?def|cdef\s+\w+)\s+{name}\s*\(|^\s*{name}\s*=", code, re.M):
            out.append(f"defines reserved name `{name}`")
    if not re.search(r"^\s*(c?p?def)\s+([\w\[\]]+\s+)?rit_impl\s*\(", code, re.M):
        out.append("no `def rit_impl(...)` found")
    return out


# ---------------------------------------------------------------------------
# Fixed dispatcher (RiT-written, appended to the model's module)
# ---------------------------------------------------------------------------

def _guard_lines(t, var: str, out: list, indent: str, ctr: list) -> None:
    k = t[0]
    if k in ("?", "Any"):
        return
    if k == "None":
        out.append(f"{indent}if {var} is not None: return False")
        return
    if k == "opt":
        out.append(f"{indent}if {var} is not None:")
        inner: list = []
        _guard_lines(t[1], var, inner, indent + "    ", ctr)
        out.extend(inner or [f"{indent}    pass"])
        return
    if k in ("int", "float", "bool", "str"):
        out.append(f"{indent}if type({var}) is not {k}: return False")
        return
    if k == "list":
        out.append(f"{indent}if type({var}) is not list: return False")
        if t[1][0] not in ("?", "Any"):
            ctr[0] += 1
            x = f"_rit_x{ctr[0]}"
            out.append(f"{indent}for {x} in {var}:")
            _guard_lines(t[1], x, out, indent + "    ", ctr)
        return
    if k == "dict":
        out.append(f"{indent}if type({var}) is not dict: return False")
        if t[1][0] not in ("?", "Any") or t[2][0] not in ("?", "Any"):
            ctr[0] += 1
            a, b = f"_rit_k{ctr[0]}", f"_rit_v{ctr[0]}"
            out.append(f"{indent}for {a}, {b} in {var}.items():")
            body: list = []
            _guard_lines(t[1], a, body, indent + "    ", ctr)
            _guard_lines(t[2], b, body, indent + "    ", ctr)
            out.extend(body or [f"{indent}    pass"])
        return
    if k == "tuple":
        out.append(f"{indent}if type({var}) is not tuple or len({var}) != {len(t[1])}: return False")
        for i, sub in enumerate(t[1]):
            _guard_lines(sub, f"{var}[{i}]", out, indent, ctr)
        return
    raise ValueError(f"unsupported guard type {t!r}")


def dispatcher_source(params: list, defaults: dict, signature: list, owner_guard: bool, stored: tuple = ()) -> str:
    """Cython source of the fixed dispatcher for ``rit_impl(params)``.

    ``defaults``: param -> Python literal source of a constant default. ``signature``: observed
    type per param ("Any" = unguarded object). ``owner_guard``: first param must be exactly the
    class given to ``set_owner`` (methods). ``stored``: attributes of ``self`` that must hold, in its
    instance dict, exactly the functions given to ``set_stored`` (the ones the native code assumes)."""
    plist = ", ".join(p + (f"={defaults[p]}" if p in defaults else "") for p in params)
    args = ", ".join(params)
    argtuple = f"({args},)" if params else "()"
    guard: list = []
    ctr = [0]
    if owner_guard:
        guard.append(f"    if type({params[0]}) is not _rit_owner: return False")
    if stored:
        guard.append("    if _rit_stored is None: return False")
        guard.append(f"    _rit_d = {params[0]}.__dict__")
        for a in stored:
            guard.append(f"    if _rit_d.get({a!r}) is not _rit_stored.get({a!r}, _rit_missing): return False")
    for p, t in zip(params[1:] if owner_guard else params, signature[1:] if owner_guard else signature):
        _guard_lines(rtypes.parse(t), p, guard, "    ", ctr)
    guard.append("    return True")
    return f'''

# ---------------------------------------------------------------------------
# RiT fixed dispatcher (generated by Rust in Time, not model-written)
# ---------------------------------------------------------------------------
cdef object _rit_fallback = None
cdef object _rit_reference = None
cdef object _rit_cmp = None
cdef object _rit_event = None
cdef object _rit_owner = None
cdef object _rit_stored = None
cdef object _rit_missing = object()
cdef long long _rit_calls = 0
cdef long long _rit_native_ok = 0
cdef long long _rit_guard_fb = 0
cdef long long _rit_runtime_fb = 0
cdef long long _rit_shadow_n = 0
cdef long long _rit_mismatch = 0
cdef long long _rit_first = 0
cdef long long _rit_every = 0
cdef bint _rit_disabled = False
cdef long long _rit_max_size = -1
cdef long long _rit_size_decl = 0


def set_max_size(n=None):
    """Decline inputs larger than n (sum of len() over sized arguments) to the fallback, the next tier."""
    global _rit_max_size
    _rit_max_size = -1 if n is None else n


cdef long long _rit_input_size(tuple a):
    # Exact built-in containers only: never call a user-defined __len__.
    cdef long long n = 0
    for x in a:
        if type(x) in (str, bytes, list, tuple, dict, set, frozenset):
            n += len(x)
    return n


def set_fallback(f):
    global _rit_fallback
    _rit_fallback = f


def set_reference(f):
    """The original Python function, when it is not the fallback (a size-tier chain)."""
    global _rit_reference
    _rit_reference = f


def set_comparator(f):
    global _rit_cmp
    _rit_cmp = f


def set_event_handler(f):
    global _rit_event
    _rit_event = f


def set_owner(c):
    global _rit_owner
    _rit_owner = c


def set_stored(d):
    """attribute -> the function the native code assumes ``self.<attribute>`` holds."""
    global _rit_stored
    _rit_stored = dict(d)


def set_shadow(first, every):
    global _rit_first, _rit_every
    _rit_first = first
    _rit_every = every


def set_disabled(d):
    global _rit_disabled
    _rit_disabled = bool(d)


def stats():
    return {{"calls": _rit_calls, "native_ok": _rit_native_ok, "guard_fallbacks": _rit_guard_fb,
            "runtime_fallbacks": _rit_runtime_fb, "panics": 0, "shadow_checks": _rit_shadow_n,
            "shadow_mismatches": _rit_mismatch, "disabled": _rit_disabled, "size_declines": _rit_size_decl}}


cdef bint _rit_guard({args}) except -1:
{chr(10).join(guard)}


def raw({args}):
    if not _rit_guard({args}):
        raise LookupError("rit-guard")
    try:
        return rit_impl({args})
    except Exception:
        raise LookupError("rit-fallback")


def dispatch({plist}):
    global _rit_calls, _rit_native_ok, _rit_guard_fb, _rit_runtime_fb, _rit_shadow_n, _rit_mismatch, _rit_disabled
    global _rit_size_decl
    _rit_calls += 1
    if _rit_max_size >= 0 and _rit_input_size({argtuple}) > _rit_max_size:
        _rit_size_decl += 1
        return _rit_fallback({args})
    if _rit_disabled or not _rit_guard({args}):
        _rit_guard_fb += 1
        return _rit_fallback({args})
    try:
        r = rit_impl({args})
    except Exception:
        _rit_runtime_fb += 1
        return _rit_fallback({args})
    _rit_native_ok += 1
    if _rit_every > 0 and (_rit_native_ok <= _rit_first or _rit_native_ok % _rit_every == 0):
        _rit_shadow_n += 1
        p = (_rit_fallback if _rit_reference is None else _rit_reference)({args})
        if not _rit_cmp(p, r):
            _rit_mismatch += 1
            _rit_disabled = True
            if _rit_event is not None:
                _rit_event("deopt", "shadow mismatch: native result differs from Python")
            return p
    return r
'''


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

@dataclass
class BuildResult:
    ok: bool
    so_path: Path | None
    seconds: float
    log: str
    mechanism: str = ""


def build(pyx_src: str, modname: str, out_dir: Path, timeout: float = 600) -> BuildResult:
    """Compile model code + dispatcher into ``modname`` in a sandbox, with forced directives."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(modname + ".*"):
        old.unlink()
    pyx = out_dir / f"{modname}.pyx"
    pyx.write_text(pyx_src)
    t0 = time.perf_counter()
    cmd = [sys.executable, "-m", "Cython.Build.Cythonize", "-i", "-q", "-X", ",".join(FORCED_DIRECTIVES), pyx.name]
    try:
        p, mech = sandbox.run(cmd, writable=[out_dir], cwd=out_dir, timeout=timeout)
    except subprocess.TimeoutExpired:
        return BuildResult(False, None, time.perf_counter() - t0, "build timed out")
    so = next(out_dir.glob(modname + ".*.so"), None)
    log = (p.stdout + p.stderr)[-6000:]
    if p.returncode != 0 or so is None:
        return BuildResult(False, None, time.perf_counter() - t0, log, mech)
    return BuildResult(True, so, time.perf_counter() - t0, log, mech)


def cython_version() -> str:
    try:
        import Cython
        return Cython.__version__
    except ImportError:
        return ""
