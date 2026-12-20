# RiT architecture

```text
rit app.py
  │
  ├─ first run ──► rust_in_time.profiler  (cProfile + sys.monitoring recorder)
  │                   profile.json  : self/inclusive time, calls, callers, native-vs-Python split,
  │                                   observed argument/return types, captured constants
  │                   samples.json  : bounded representative inputs (plain data)
  │                   samples_obj.pkl: pickled inputs of non-plain calls (Cython units)
  │
  ├─ background ──► rust_in_time.optimizer
  │                   candidates.py : static eligibility (restricted pure subset), dependencies,
  │                                   recursion, aliasing/mutation analysis, cost model
  │                   transpiler.py : prompt per strategy (literal / optimized), static capability scan
  │                   providers/    : claude CLI | Anthropic API | ollama | manual
  │                   compiler.py   : fixed crate scaffold + maturin build (offline, sandboxed)
  │                   validator.py  : sandboxed differential testing + benchmark (separate process)
  │                   cython_*.py   : Cython backend: purity eligibility, safe-subset scanner,
  │                                   fixed dispatcher, sandboxed build, object validator
  │                   cache.py      : content-addressed entries, startup index
  │
  └─ later runs ──► rust_in_time.runtime
                      import hook / __main__ compiler: AST rewrite inserts install() after defs
                      install(): integrity check, constants check, load extension, wire fallback chain,
                                 shadow policy, torch.compile polyfill
                      install_method(): same for a method, replaced on its class (Cython)
                      native dispatcher (rit_runtime in Rust, or RiT's fixed Cython dispatcher):
                                 guard → body, fallback, panic/exception containment,
                                 shadow execution, deoptimisation
```

## Components

| module | responsibility |
|---|---|
| `cli.py` | `rit app.py`, `rit -m mod`, `run`, `profile`, `optimize`, `report`, `cache`, `config`, `providers` |
| `profiler.py` | cProfile (exclusive/inclusive time, callers); native entries (`~`) separated from Python |
| `recorder.py` | `sys.monitoring` (tool id 5) PY_START/PY_RETURN; per-location `DISABLE` after a budget |
| `rtypes.py` | type signatures (`list[int]`, `dict[str, float]`, `int\|None`), Rust mapping, exact JSON codec, strict equality |
| `candidates.py` | eligibility analysis, bundles (self-contained reference source), economics |
| `transpiler.py` | prompts, strategies, Rust extraction, forbidden-capability scan |
| `compiler.py` | crate scaffold (only `generated.rs` is model-written), offline maturin build |
| `sandbox.py` | `sandbox-exec` / `bwrap` / `unshare`; parent-side RSS limit |
| `validator.py` | replay, edge cases, Hypothesis, guard probes, purity/aliasing, N-version oracle, benchmark |
| `optimizer.py` | lifecycle orchestration, repair loop, selection, cost accounting |
| `projections.py` | call-site projections: finds `f(...)[i][j]` uses of a hot function's result, adds a synthetic function to optimize, rewrites the call sites at import (guarded by `f is` the original) |
| `tiers.py` | size tiers: side-by-side timing of validated candidates by input size (recorded and scaled-up inputs, sandboxed), two-tier plan |
| `cli.py` `tune` | rounds of profile → optimise in fresh interpreters, natives warmed first; cached functions don't count against `--max-candidates`; per-round summary in `tune.json` |
| `cache.py` | `$RIT_HOME/entries/<key>/`, startup `index.json`, status management, gc |
| `runtime.py` | interception, installation, torch.compile interop, run records |
| `rust/rit_runtime` | strict conversions, Python-semantics helpers, `rit_module!` dispatcher |
| `cython_candidates.py` | purity-based eligibility for functions and methods of any types, unit bundling, subsumption |
| `cython_backend.py` | Cython prompt, memory-safe-subset scanner, fixed dispatcher template, sandboxed build |
| `cython_optimize.py` | Cython synthesis/repair loop; sandboxed object-unit validation |
| `cython_validator.py` | object units: pickled replay, edge/Hypothesis on plain args, purity (pickled state before/after) |
| `methods.py` | tier-1 method what-if analysis for `rit report` (diagnostic only) |

## Trust boundary

The model writes exactly one file, `generated.rs`, containing `pub fn rit_impl(...) -> RitResult<T>`
over plain Rust values. Everything that touches Python objects is fixed, reviewed code in
`rit_runtime`:

* `FromPy` — exact-type extraction (`type(x) is int`, i64 range, exact `list`/`dict`/`tuple`/`str`,
  no surrogates). Anything else fails the guard and the original Python function runs.
* `ToPy` — result conversion (fresh objects; `()` → `None`; `IndexMap` → insertion-ordered `dict`).
* `Dispatcher::dispatch` — arity/keyword guard, `catch_unwind` around the body (a panic is a
  fallback, never a crash), `RitError::Fallback` (e.g. i64 overflow) → Python, other `RitError`s →
  the corresponding Python exception.

Generated code is scanned for forbidden capabilities (`unsafe`, `std::{fs,net,process,env,os,ptr,
thread,io,ffi}`, `extern`, file-including macros, printing, module declarations, foreign crates),
compiled offline with a fixed manifest (pyo3 + rit_runtime only, no build scripts), and executed for
validation in a separate sandboxed process (no network, no writes outside its work dir, no reads of
`$HOME` except toolchain/interpreter paths, RSS-limited). The `.so` hash is recorded and re-checked
before every load.

**Cython backend.** The model writes the module body defining `rit_impl`; RiT appends a fixed
dispatcher (guards, fallback, shadow, deopt, `stats()`) with the same interface as the Rust one.
The source is scanned for a memory-safe subset (no pointer types, address-of or pointer casts,
no `PyMem_*`/`malloc`, no `cpython`/`libc` cimports except `libc.math`, no `noexcept`, `nogil`,
`extern`, `include`, no directive disabling checks) and compiled with `boundscheck`,
`wraparound`, `overflowcheck`, `initializedcheck` forced on and `cdivision` off. Units are pure,
so any exception from `rit_impl` (an `IndexError` from a bounds check, an `OverflowError` from a C
integer...) re-runs the original Python. Because Cython code works on Python objects, it can
call into application objects; purity is checked statically (no writes to `self`, arguments or
globals, no calls of methods on objects held by `self`) and dynamically during validation.

This bounds what a malicious or broken generation can do *during optimisation*. It does **not**
make the extension safe inside the application process: once loaded it runs with the
application's privileges. The static scan (no `unsafe`, no I/O APIs, std-only) is the in-process
defence; it is a heuristic, not a proof. See RESEARCH.md, "Trust model".

## Interception

At load time of a module with active entries, RiT compiles the module's source with one
statement inserted after each optimised `def` (after its dependencies and the constants it reads
are bound):

```python
f = __import__('rust_in_time.runtime', fromlist=['install']).install(f, ('<key>', ...))
```

* `__main__` scripts are compiled by RiT's launcher; imported modules through a `sys.meta_path`
  finder that only reacts to module names present in the index (zero cost for other imports).
* The rewritten bytecode is cached in `$RIT_HOME/bytecode`, never in `__pycache__`; source files
  are never touched.
* Because the binding is replaced before any other code of the module runs, later
  `from m import f`, callbacks and recursion through the global name all see the native.
* `install()` re-verifies the source hash (AST), the dependency hash, the captured constant
  values, and the artifact hash; any mismatch keeps the Python function.

Limitations: functions of modules imported before RiT starts (stdlib imported by `site`) cannot
be intercepted; methods, closures and dynamically created functions are not candidates; code
that introspects the function object (`__code__`, `inspect.signature`, pickling by value) sees a
builtin. Alternatives considered (PEP 523 frame evaluation, `__code__` swapping, `sys.monitoring`
call interception) are compared in RESEARCH.md.

## Specialisation, guards and deoptimisation

* A function can have several entries, one per observed signature (up to two). They are chained:
  the most frequent signature's guard runs first, each entry's fallback is the next entry, the
  last fallback is the original Python function.
* Guards are evaluated natively during argument conversion (exact types, ranges, element types).
* `RitError::Fallback` covers values the native representation cannot hold (i64 overflow,
  int/int division beyond 2^53, ...). Because candidates are pure, re-running in Python after a
  fallback is unobservable.
* Shadow execution re-runs the Python original on selected calls and compares (strict equality,
  same exception type). Policy is cost-bounded: every `ceil(speedup / budget)`-th call (default
  budget 1 % of native time), plus the first calls of each process for cheap functions. A mismatch
  returns the Python result, disables the native for the rest of the process and marks the cache
  entry `deopt` so later processes do not load it.

## torch.compile

An opaque native called inside a `torch.compile`d region makes TorchDynamo graph-break (and
`fullgraph=True` fail). RiT registers the original Python function as the native's Dynamo
polyfill (`torch._dynamo.substitute_in_graph`), deferred until the application imports
`torch._dynamo`. Compiled regions trace the Python source; eager code runs the native.

## Cache keys and invalidation

`key = sha256(function AST, dependency ASTs, captured constants, specialised signature, return
type, build fingerprint)`, where the build fingerprint covers RiT and `rit_runtime` versions,
rustc, pyo3, the compile profile, and the Python ABI/platform. Any change produces a new key;
the startup index keeps only the newest active entry per (file, function, signature, source).
`rit cache gc` removes entries whose source no longer matches the file on disk.

## Repository layout

```
rust_in_time/   cli, profiler, recorder, candidates, transpiler, providers/, compiler,
                sandbox, validator, optimizer, cache, runtime, report, methods (what-if),
                cython_backend, cython_candidates, cython_optimize, cython_validator
rust/rit_runtime/  Rust support crate: strict conversion, Python-semantics helpers, dispatcher
benchmarks/     python/, pytorch/, transformers/, ml/ (ROUGE, MT metrics), datatrove/,
                cython_porter/, backend_compare/, run.py, baselines.py, results/
examples/       primes.py (+ manual Rust), generate.py (SmolLM2)
tests/          pytest suite
docs/           architecture.md, prior-art.md
```
