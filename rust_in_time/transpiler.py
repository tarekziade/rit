"""Python -> Rust synthesis: prompts, strategies, extraction and static checks.

The synthesis backend writes *only* ``generated.rs``: a pure function
``rit_impl`` over plain Rust values. Everything that touches Python objects
(guards, conversion, fallback, shadowing) is fixed code in ``rit_runtime``.

Strategies (each produces an independent candidate; the runtime keeps the
fastest one that passes validation, never trusting the agent's claims):

* ``literal``   — faithful translation, same algorithm and control flow.
* ``optimized`` — any algorithm / data structure that is observably equivalent
  for every input of the specialised types, informed by aggregate statistics
  of the observed inputs (sizes and value ranges).
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass

from . import rtypes

RUST_KEYWORDS = {
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern", "false",
    "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
    "self", "Self", "static", "struct", "super", "trait", "true", "type", "unsafe", "use", "where", "while",
    "abstract", "become", "box", "do", "final", "macro", "override", "priv", "typeof", "unsized", "virtual",
    "yield", "try", "gen",
}

STRATEGIES = ("literal", "optimized")

# Measured on RiT's benchmarks and real metrics (RESEARCH §4.15-§4.17). Shown to the OPTIMIZED
# strategy as options, not instructions: validation and measurement decide what is kept.
TECHNIQUES = """Techniques that paid off on similar functions (use one only where it applies; results must stay identical):
- A better algorithm first: changing the complexity class (sorting instead of comparing all pairs, a sieve,
  a sliding window) beat every low-level trick whenever it was possible.
- Bit-parallel dynamic programs over sequences (LCS, edit distance): 64 cells per u64 word operation, after
  mapping tokens to small integers. They win on long inputs (dozens of times faster at thousands of tokens)
  but their setup can lose on short ones; if the input profile shows short inputs, branch on the input size
  inside the function and keep the plain loop for small sizes.
- Loops the compiler can vectorize: give each iteration of the innermost loop its own output (for example
  i-k-j order for matrix products, so the inner loop runs along one output row), iterate over contiguous
  slices with iterators or zip instead of indexing, and flatten Vec<Vec<_>> into one contiguous buffer.
- Narrow integer types when values provably fit, checking the range first and falling back otherwise
  ({fallback}): 32-bit integers double the values per SIMD register compared with 64-bit.
- Floats: keep Python's exact order of operations. Do not reorder or regroup additions or multiplications,
  split one sum across lanes or partial sums, or use fused multiply-add: any of these changes the last bits.
- Converting arguments and results is often most of the cost: do not build large intermediate structures
  you then return, and avoid copying inputs you only read."""

SYSTEM_PROMPT = """You are the code-synthesis backend of Rust in Time, a runtime that replaces hot, pure Python functions with native Rust.
You write one Rust source file containing a pure function `rit_impl` that must be observably equivalent to the given Python function for every input of the stated types.
Your output is compiled, then differentially tested against CPython (recorded inputs, edge cases, property-based testing), then benchmarked. Wrong or slower code is discarded.
Reply with a single ```rust fenced code block and nothing else."""

PRELUDE_DOC = """Available API (already in scope via `use rit_runtime::*;`):
  type RitResult<T> = Result<T, RitError>;
  enum RitError { Fallback, ZeroDivision(String), Index(String), Key(String), Value(String), Overflow(String), Type(String) }
  IndexMap<K, V>            // insertion-ordered map: use it for every Python dict (never HashMap for dict results)
  ck_add, ck_sub, ck_mul (i64, i64) -> RitResult<i64>; ck_neg, ck_abs (i64) -> RitResult<i64>; ck_pow(i64, i64) -> RitResult<i64>
  py_floordiv(i64, i64), py_mod(i64, i64) -> RitResult<i64>        // Python // and % (floor semantics, ZeroDivisionError)
  py_int_truediv(i64, i64) -> RitResult<f64>                        // Python int / int
  py_truediv(f64, f64), py_mod_f(f64, f64), py_floordiv_f(f64, f64), py_pow_f(f64, f64) -> RitResult<f64>
  py_int_from_float(f64) -> RitResult<i64> // int(x);   py_round(f64) -> RitResult<i64> // round(x), banker's rounding
  py_float_from_int(i64) -> f64;  py_float_repr(f64) -> String       // str(x)/repr(x) of a float
  py_sum_f64(iter of f64) -> f64   // builtin sum() of floats (CPython uses compensated summation!)
  py_sum_i64(iter of i64) -> RitResult<i64>
  py_max(a, b), py_min(a, b)       // Python max/min tie & NaN behaviour (first wins)
  py_isspace_char(char) -> bool; py_split_whitespace(&str) -> Vec<String>; py_strip/py_lstrip/py_rstrip(&str) -> String; py_isspace(&str) -> bool
  py_index(i: i64, len: usize, what: &str) -> RitResult<usize>     // negative indices + IndexError
  py_slice_bounds(start: Option<i64>, stop: Option<i64>, len: usize) -> (usize, usize)"""

RULES = """Semantic rules (CPython 3.13 is the specification):
- Python ints are arbitrary precision; yours are i64. Use the ck_* helpers (or checked_* ops) for EVERY int operation that could overflow, and return Err(RitError::Fallback) on overflow. Fallback re-runs the call in Python, so it is always safe; silently wrapping is a correctness bug.
- Never panic on reachable paths: no unwrap()/expect() on fallible values, no unchecked slice indexing that Python would turn into an IndexError. Return the matching RitError so the same Python exception type is raised (ZeroDivision, Index, Key, Value, ...).
- If Python would raise an exception you cannot represent, or behaviour depends on something you cannot reproduce exactly, return Err(RitError::Fallback).
- Floats are IEEE f64 like Python, but `x / 0.0` raises ZeroDivisionError in Python; use the py_* helpers for /, //, %, ** and conversions. Keep the floating-point operation order identical to the Python code (results are compared bit-for-bit) unless you can prove the reordering is exact.
- builtin sum() over floats must use py_sum_f64; a manual `for x in xs: total += x` loop must stay a plain left-to-right addition.
- str is a sequence of Unicode code points: len(), indexing and slicing count chars, not bytes. str.split()/strip() without arguments use Python's whitespace set (use the helpers). str(x) of a float uses py_float_repr.
- dict preserves insertion order: use IndexMap and `shift_remove` (never `swap_remove`/`remove`) for deletion.
- Returned lists/dicts/tuples must contain exactly the values (and exact types: int vs float vs bool) Python returns.
- Forbidden: `unsafe`, I/O, printing, files, env, network, processes, threads, `static mut`, macros that include files, external crates other than std, rit_runtime and indexmap (via rit_runtime). Do not declare modules. Helper functions are fine.
- Start the file with `use rit_runtime::*;` and define exactly: {signature}"""


@dataclass
class SynthesisRequest:
    qualname: str
    bundle: str              # self-contained Python source (constants, deps, root)
    params: list
    signature: list          # Python type strings per param
    return_type: str
    strategy: str
    input_profile: str = ""  # aggregate statistics of observed inputs (sizes/ranges)
    examples: str = ""       # sample inputs; only with explicit --share-inputs consent

    def rust_params(self) -> list[tuple[str, str]]:
        return [(rust_ident(p), rtypes.rust_type(t)) for p, t in zip(self.params, self.signature)]

    def rust_signature(self) -> str:
        args = ", ".join(f"{n}: {t}" for n, t in self.rust_params())
        return f"pub fn rit_impl({args}) -> RitResult<{rtypes.rust_type(self.return_type)}>"


def rust_ident(name: str) -> str:
    return f"p_{name}" if name in RUST_KEYWORDS or name.startswith("__") else name


def build_prompt(req: SynthesisRequest) -> str:
    sig_lines = "\n".join(f"  {p}: {t}  ->  Rust `{rtypes.rust_type(t)}`" for p, t in zip(req.params, req.signature))
    parts = [
        f"Python function to implement: `{req.qualname}` (module-level constants and helper functions it uses are included).",
        "```python\n" + req.bundle.rstrip() + "\n```",
        "Observed runtime specialization (the native code is only called when the arguments have exactly these types; "
        "anything else, including bool where int is expected or int where float is expected, never reaches your code):\n"
        + sig_lines + f"\n  return: {req.return_type}  ->  Rust `{rtypes.rust_type(req.return_type)}`",
        PRELUDE_DOC,
        RULES.replace("{signature}", "`" + req.rust_signature() + "`"),
    ]
    if req.strategy == "literal":
        parts.append(
            "Strategy: LITERAL. Translate the Python code faithfully: same algorithm, same control flow, same order of "
            "operations. Use idiomatic, efficient Rust for the same algorithm (avoid needless clones/allocations)."
        )
    else:
        parts.append(
            "Strategy: OPTIMIZED. You are free to change the algorithm and data structures (e.g. replace a quadratic "
            "algorithm, precompute, avoid allocations, iterate over bytes when the text is provably ASCII-only for the "
            "operation, use better containers) as long as the result is identical for EVERY possible input of the "
            "specialised types, including edge cases (empty inputs, negatives, zero, huge values, NaN/inf, non-ASCII "
            "text) and including which exception is raised. Correctness beats speed: when unsure, stay literal. "
            "The input profile below describes typical calls; optimize for it but stay correct for all inputs.\n\n"
            + TECHNIQUES.format(fallback="return Err(RitError::Fallback)")
        )
    if req.input_profile:
        parts.append("Observed input profile (aggregate statistics only):\n" + req.input_profile)
    if req.examples:
        parts.append("Representative inputs (shared with user consent):\n" + req.examples)
    return "\n\n".join(parts)


def repair_prompt(req: SynthesisRequest, previous: str, problem: str) -> str:
    return (
        build_prompt(req)
        + "\n\nYour previous attempt:\n```rust\n" + previous.strip() + "\n```\n\n"
        + "It was rejected:\n" + problem.strip()[:6000]
        + "\n\nFix the problem and reply with the complete corrected file in a single ```rust block."
    )


def input_profile(params: list, samples: list) -> str:
    """Aggregate, non-identifying statistics of observed argument values."""
    if not samples:
        return ""
    lines = []
    for i, p in enumerate(params):
        vals = [s[i] for s in samples if i < len(s)]
        lines.append(f"  {p}: {_describe(vals)}")
    lines.append(f"  ({len(samples)} sampled calls)")
    return "\n".join(lines)


def _describe(vals: list) -> str:
    if not vals:
        return "no data"
    t = type(vals[0])
    if t is int or t is float:
        return f"{t.__name__} in [{min(vals)}, {max(vals)}]" if all(type(v) is t for v in vals) else "mixed"
    if t in (list, tuple, dict, str):
        lens = [len(v) for v in vals]
        d = f"length min={min(lens)} median={statistics.median(lens):g} max={max(lens)}"
        if t is str:
            ascii_ = all(v.isascii() for v in vals)
            d += f", {'all ASCII' if ascii_ else 'contains non-ASCII'}"
        elif t is list:
            flat = [x for v in vals for x in v[:1000]]
            if flat and all(type(x) is int for x in flat):
                d += f", elements int in [{min(flat)}, {max(flat)}]"
            elif flat and all(type(x) is float for x in flat):
                d += f", elements float in [{min(flat):.3g}, {max(flat):.3g}]"
            elif flat and all(type(x) is str for x in flat):
                el = [len(x) for x in flat]
                d += f", element str length median={statistics.median(el):g} max={max(el)}"
        return d
    if t is bool:
        return f"bool ({sum(vals)} True / {len(vals)})"
    return t.__name__


# ---------------------------------------------------------------------------
# Extraction and static capability checks
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:rust|rs)?\s*\n(.*?)```", re.S)

FORBIDDEN_PATTERNS = [
    (r"\bunsafe\b", "unsafe code"),
    (r"\b(std|core)\s*::\s*(fs|net|process|env|os|ptr|thread|io|ffi|arch|alloc|panic)\b", "forbidden std module"),
    (r"\b(std|core|alloc)\s+as\b", "renamed crate root"),
    (r"\bmem\s*::\s*(transmute|forget|zeroed|uninitialized)", "forbidden std::mem function"),
    (r"\b(include|include_str|include_bytes|env|option_env|asm|global_asm|concat_idents)\s*!", "forbidden macro"),
    (r"\b(print|println|eprint|eprintln|dbg)\s*!", "printing"),
    (r"\bextern\b", "extern declarations"),
    (r"#\s*!?\s*\[\s*(link|no_mangle|export_name|link_section|used|path)\b", "forbidden attribute"),
    (r"#\s*!\s*\[", "crate/module-level inner attribute"),
    (r"\bstatic\s+mut\b", "mutable static"),
    (r"\bmod\s+\w+", "module declaration"),
    (r"\bpyo3\b|\bPython\s*<", "direct Python API usage"),
]
_ALLOWED_USE = re.compile(r"^\s*use\s+(std|core|rit_runtime|indexmap|crate|super|self)\b")


def extract_rust(text: str) -> str | None:
    blocks = _FENCE.findall(text)
    if not blocks:
        return text if "fn rit_impl" in text else None
    blocks = [b for b in blocks if "fn rit_impl" in b] or blocks
    return max(blocks, key=len).strip() + "\n"


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


_FORBIDDEN_MODULES = {"fs", "net", "process", "env", "os", "ptr", "thread", "io", "ffi", "arch", "alloc", "panic"}


def static_check(src: str, req: SynthesisRequest) -> list[str]:
    """Best-effort capability scan of generated Rust. A heuristic, not a security
    boundary: it rejects the obvious routes to I/O, processes and unsafe code."""
    problems = []
    code = _strip_comments(src)
    for pat, what in FORBIDDEN_PATTERNS:
        m = re.search(pat, code)
        if m:
            problems.append(f"{what}: `{m.group(0)}`")
    # Grouped imports (`use std::{fs, io};`) escape the path regexes above: check every
    # identifier of every `use` tree rooted at std/core.
    for tree in re.findall(r"\buse\s+([^;]+);", code, flags=re.S):
        idents = re.findall(r"[A-Za-z_]\w*", tree)
        if idents and idents[0] in ("std", "core") and _FORBIDDEN_MODULES & set(idents[1:]):
            problems.append(f"forbidden std module in import: `use {' '.join(tree.split())};`")
    for line in code.splitlines():
        if line.strip().startswith("use ") and not _ALLOWED_USE.match(line):
            problems.append(f"disallowed import: `{line.strip()}`")
    if not re.search(r"pub\s+fn\s+rit_impl\s*\(", code):
        problems.append("missing `pub fn rit_impl`")
    return problems
