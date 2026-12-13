# Rust in Time (RiT)

**Write Python. Run Rust.** — *Optimize the execution, not the expression.*

RiT is an experimental adaptive runtime layer on top of CPython. It runs your unmodified
program, finds hot pure-Python functions, has an LLM (or any provider) synthesise Rust
implementations specialised for the types it actually observed, builds and validates them in a
sandbox against CPython, and transparently substitutes them on later runs — behind per-call
guards that fall back to the original Python whenever anything is unexpected.

Rust is an implementation detail: you never write, read or maintain it (it is kept for
inspection in the cache).

> Status: research prototype. Read [RESEARCH.md](RESEARCH.md) for what works, what does not,
> measured results (including negative ones) and how RiT relates to prior art
> (fast-anything, Rust Anything, Numba, Codeflash, ...). RiT does **not** prove equivalence.

## Results at a glance

Measured on an Apple M5 with CPython 3.13 and Claude Opus 5.5 as the synthesis backend. Full
data and methodology are in [RESEARCH.md](RESEARCH.md).

| | result |
|---|---|
| pure-Python workloads (6) | **3.1×–35.9× end to end**, identical output, 13/13 selected hotspots validated and active |
| cost per workload | $0.09–$0.25 and 50–285 s of machine time; break-even after 65–567 runs |
| agentic "optimized" vs literal translation | 56.3× vs 16.3× geomean per call; the agent replaced the algorithm in 7 of 13 functions |
| vs mypyc (deterministic, observed types) | mypyc 2.5× geomean; literal Rust wins on 12/13 |
| ROUGE eval of CNN/DailyMail (`datasets` + `rouge_score`, unmodified) | **2.48× end to end** (7.42 s → 3.00 s), identical scores; 2 natives found inside `rouge_score`; $0.15, break-even 15 runs |
| Transformers SmolLM2-135M | runs unmodified with identical tokens; one native inside the library (`import transformers` −57 ms); **generation speed unchanged** |
| `torch.compile` | coexists (fullgraph, identical tokens); no additional gain |
| PyTorch workloads | no speedup: hotspots take tensors, or conversion costs exceed savings (correctly rejected) |

## Install

Requirements: CPython ≥ 3.12 (developed on 3.13), a Rust toolchain (`rustup`), macOS or Linux.

```bash
git clone <this repo> rit && cd rit
uv venv --python 3.13 .venv && source .venv/bin/activate
uv pip install -e '.[dev]'          # add ',ml' for torch + transformers
rit providers                       # which synthesis backends are available
```

The first build downloads/compiles PyO3 once (~20 s); later builds take ~2 s per candidate.

## Quick start (no LLM needed)

```bash
python examples/primes.py                    # ~1.1 s
rit profile examples/primes.py               # run + profile + record types/inputs
rit report examples/primes.py                # hotspots, eligibility, cost model
rit optimize examples/primes.py --provider manual:examples/manual --strategies literal
rit examples/primes.py                       # ~0.05 s, same output, native count_primes
RIT_STATS=1 rit examples/primes.py           # show native/fallback/shadow counters
```

## With an LLM backend

```bash
rit config set provider claude               # Claude Code CLI (`claude -p`, tools disabled)
rit config set allow_remote true             # explicit consent: function source leaves the machine
rit app.py                                   # 1st run: profile, optimise in the background
rit app.py                                   # later runs: cached natives
rit -m my_package                            # same for modules
```

Providers: `claude[:model]` (Claude Code CLI), `anthropic[:model]` (API, `ANTHROPIC_API_KEY`),
`ollama:<model>` (local), `manual:<dir>` (hand-written `<function>.rs`). Recorded input
*values* are never sent unless `--share-inputs` is passed.

## Commands

| command | |
|---|---|
| `rit app.py [args]` / `rit -m mod` | adaptive lifecycle (profile → background optimise → cached natives) |
| `rit run app.py` | run with cached natives only |
| `rit profile app.py` | profile: self/inclusive time, native vs Python, types, inputs |
| `rit optimize [app.py]` | synthesise (strategies `literal,optimized`), build, validate, cache |
| `rit report [app.py]` | hotspots, eligibility reasons, economics, cache entries, runs |
| `rit cache list / show KEY / disable KEY / enable KEY / rm KEY / clear / gc` | manage optimisations |
| `rit config get / set KEY VALUE` | persistent settings |

Useful environment variables: `RIT_HOME` (cache dir, default `~/.cache/rit`), `RIT_DISABLE=1`
(run pure Python), `RIT_STATS=1`, `RIT_SHADOW_BUDGET` (default 0.01), `RIT_MIN_SPEEDUP`
(default 1.2), `RIT_FUTURE_RUNS` (cost model horizon, default 50), `RIT_REPROFILE=1`.

## How it works

See [docs/architecture.md](docs/architecture.md). In short:

1. **Profile** (cProfile + `sys.monitoring`): self vs inclusive time, native-extension time
   separated, argument/return types and bounded representative inputs of hot functions.
2. **Select**: static eligibility for a restricted pure subset (ints/floats/bools/strs,
   lists/tuples/dicts, loops, comprehensions, calls to eligible helpers, module constants; no
   side effects, aliasing mutation, recursion, generators...), plus a cost model
   (`expected runs × saving − optimisation cost`).
3. **Synthesise** one candidate per strategy (`literal`, `optimized`); the model writes only a
   pure `rit_impl` over Rust values; all Python-object handling is fixed RiT code.
4. **Build** offline in a sandbox; **validate** in a separate sandboxed process: recorded-input
   replay, edge cases, Hypothesis, guard probes, purity/aliasing checks, N-version oracle;
   **benchmark** the full call path. Keep the fastest correct candidate above 1.2×.
5. **Install** on later runs by wiring the native in at module load time (no source edits),
   with exact-type guards, fallback, panic containment, cost-bounded shadow execution and
   persistent deoptimisation; `torch.compile` regions trace the original Python.

## Known limitations

* Only module-level functions over ints, floats, bools, strs, and lists/tuples/dicts of those.
  No methods, objects, tensors, generators or closures. This is why LLM decoding is not
  accelerated: its Python overhead lives in `nn.Module` methods.
* Validation is testing, not proof. Expensive natives that are called rarely get almost no
  runtime shadow checks (≤ 1 % overhead budget).
* Interception happens at import time and needs Python source. Modules imported before RiT
  starts, and C-implemented callers, are not covered.
* First-run profiling with cProfile can slow call-heavy programs 3–6×.
* Generated extensions run with the application's privileges. The sandbox protects the build
  and validation steps, not the process that loads the result.
* Tested on macOS (arm64). The Linux sandbox paths (bwrap/unshare) are implemented but untested
  here.

## Tests

```bash
pytest -q          # unit + end-to-end (builds small extensions with hand-written Rust; no LLM)
```

## Layout

```
rust_in_time/   cli, profiler, recorder, candidates, transpiler, providers/, compiler,
                sandbox, validator, optimizer, cache, runtime, report
rust/rit_runtime/  Rust support crate: strict conversion, Python-semantics helpers, dispatcher
benchmarks/     python/, pytorch/, transformers/, run.py, baselines.py, dispatch_overhead.py, results/
examples/       primes.py (+ manual Rust), generate.py (SmolLM2)
tests/          pytest suite
docs/           architecture.md, prior-art.md
```

## License

Apache-2.0
