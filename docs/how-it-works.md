# How RiT works

The pipeline, step by step. Module-level detail is in [architecture.md](architecture.md).

The backend is **hybrid**: Rust (PyO3) for functions over plain data, and memory-safe
**Cython** for what Rust cannot reach (methods, object state, callbacks, `Counter`/`set`...).
On plain-data functions both compete and the fastest validated candidate wins, or two of them when
one is faster on short inputs and another on long ones ([below](#how-a-backend-is-picked)). The generated
code is an implementation detail: you never write, read or maintain it (it is kept for
inspection in the cache).

1. **Profile** (cProfile + `sys.monitoring`): self vs inclusive time, native-extension time
   separated, argument/return types and bounded representative inputs of hot functions.
2. **Select**: for Rust, static eligibility for a restricted pure subset (ints/floats/bools/strs,
   lists/tuples/dicts, loops, comprehensions, calls to eligible helpers, module constants; no
   side effects, aliasing mutation, recursion, generators...). For Cython, a purity analysis
   over any types: module-level functions and methods of module-level classes that read but
   never write `self`, arguments or globals. Objects they create themselves (`[]`, `set()`,
   `collections.Counter()`, `dict.fromkeys(...)`, ...) may be mutated, and module-level
   namedtuple classes may be called. When every recorded call passes `None` for an
   argument, the guard requires `None` and branches such as `if stemmer:` are skipped by the
   analysis, since a call with a real value falls back to Python; the same holds for a module
   constant recorded as `None` (`numpy = None` after a failed import). A function called with
   several signatures gets one native with `Any` where they differ, if it stays pure with every
   branch live. A method may call a function stored on `self` (`self.test_func = test_func or
   self._ident`) when the profile saw one function there on at least 80% of calls: that function
   is analysed with the method, and the dispatcher checks at each call that `self` still holds
   it. Plus a cost model
   (`expected runs × saving − optimisation cost`, the cost being the provider's measured median
   per attempt, 45 s before any measurement).
3. **Synthesise** one candidate per strategy (`literal`, `optimized` in Rust; `cython`); the
   model writes only a pure `rit_impl`. For Rust it works over Rust values and all
   Python-object handling is fixed RiT code; for Cython a scanner enforces a memory-safe subset
   (no pointers, no manual memory, bounds/overflow checks forced on) and RiT appends a fixed
   dispatcher.
4. **Build** offline in a sandbox; **validate** in a separate sandboxed process: recorded-input
   replay, edge cases, Hypothesis, guard probes, purity/aliasing checks (a cache the original fills on its first call is accepted if
   the candidate leaves the same state), N-version oracle
   (methods and object units: pickled recorded inputs, checked against the real original);
   **benchmark** the full call path. Keep the fastest correct candidate above 1.2×. When two
   correct candidates win at different input sizes (a table DP on short inputs, a bit-parallel
   algorithm on long ones), keep both as **size tiers**: the first declines inputs above a
   measured threshold to the second before converting them, in native code. Sizes beyond the
   recorded ones are judged on scaled-up inputs, which also cross-check the candidates.
   **Call-site projections**: when a caller reads only part of a hot function's result
   (`t = f(a, b)` then `n = t[-1][-1]`), RiT optimizes that part as a function of its own,
   `f__rit_at_m1_m1(a, b)`, which allows a different algorithm (ROUGE-L's LCS length without
   building the table: 29.7× against 9.7× for the table). The import hook adds it to the module
   and rewrites the call site, guarded so that a rebound `f` keeps the original code.
5. **Install** on later runs by wiring the native in at module load time (no source edits),
   with exact-type guards (for methods, `type(self) is Class`), fallback (a Rust panic or any
   Cython exception re-runs Python), cost-bounded shadow execution and persistent
   deoptimisation; methods are replaced on their class; `torch.compile` regions trace the
   original Python.
6. **Repeat** (`rit tune`): once the first hotspots are native, others dominate what is left.
   Each round profiles again in a fresh interpreter with the natives installed (each new
   library is loaded once beforehand, so a first load's one-time cost doesn't distort the
   profile), skips functions already cached, and optimises the next ones the cost model accepts.

## How a backend is picked

Each hot function goes through the same funnel. The cost model decides whether it is worth trying,
the shape of the function decides which backends may try, and measurement decides what is kept,
possibly two candidates split by input size:

```mermaid
flowchart TD
    P["Profile: hot function, observed types, recorded inputs"] --> W{"Worth it?<br/>expected runs x saving<br/>minus synthesis cost"}
    W -- no --> PY["Stay Python"]
    W -- yes --> R{"Plain data and pure,<br/>inside the Rust subset?"}
    R -- yes --> ALL["One candidate per strategy, per observed signature:<br/>Rust literal, Rust optimized, Cython<br/>(also for each call-site projection f(...)[i][j])"]
    R -- no --> C{"Pure function or method<br/>over any types?"}
    C -- yes --> CY["Cython only"]
    C -- no --> PY
    ALL --> V["Build and validate each, sandboxed:<br/>replay, edge cases, Hypothesis, guards, purity;<br/>failures go back to the model up to 3 times"]
    CY --> V
    V --> B{"Best correct candidate<br/>at least 1.2x faster?"}
    B -- no --> PY
    B -- yes --> T{"Another correct candidate wins<br/>at other input sizes?<br/>recorded + 4x and 16x scaled inputs"}
    T -- no --> ONE["Install the single best"]
    T -- yes --> TWO["Install two size tiers:<br/>A up to the measured size, B above"]
```

At run time, each call walks a chain of native dispatchers, one per installed signature or size
tier, most frequent first. Anything a dispatcher cannot handle goes to the next one, and the end
of the chain is your original Python:

```mermaid
flowchart LR
    CALL["call"] --> G{"exact types match<br/>this dispatcher?"}
    G -- no --> NEXT["next dispatcher<br/>in the chain"]
    G -- yes --> S{"input size within<br/>this tier's limit?"}
    S -- no --> NEXT
    S -- yes --> N["native code"]
    N -- "result" --> OUT["return"]
    N -- "overflow, panic<br/>or exception" --> NEXT
    NEXT -. "end of chain" .-> ORIG["original Python"]
    ORIG --> OUT
    N -. "shadow check<br/>mismatch" .-> D["dispatcher disabled<br/>for good"]
```

`rit suggest` is a separate path: when the `optimized` candidate's gain comes from a better
algorithm, it is written back as plain Python for you to review ([usage](usage.md#python-improvements-rit-suggest)).

