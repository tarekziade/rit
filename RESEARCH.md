# Rust in Time — research notes

*Optimize the execution, not the expression.*

This document is the running research log of RiT: what exists already, what we hypothesised,
how we measured, what we found (including negative results), and what to do next. All numbers
come from scripts in `benchmarks/` (raw JSON in `benchmarks/results/`); nothing is estimated
unless explicitly labelled as such.

Environment for every result below unless stated otherwise: Apple M5 (10 cores, 32 GB), macOS
26, CPython 3.13.11, PyTorch 2.15.0, Transformers 5.26.0, rustc 1.98.0, PyO3 0.30.1. Synthesis
backend: Claude Code CLI (`claude -p`, tools disabled), model `claude-opus-5-5`.

## Summary of findings (2026-12-13)

* **The mechanism works end to end on unmodified programs.** On 6 pure-Python workloads, RiT
  automatically selected 13 hot functions, and Claude-synthesized Rust passed validation for all
  13. The first synthesis pass lost 5 of them to RiT bugs (missing benchmark samples, an
  unbounded validator), which were fixed before the reruns. Subsequent runs used the natives
  automatically and produced byte-identical output, at **3.1×–35.9× end-to-end** (median of 7,
  interleaved). Measured cost: **$0.09–$0.25 and 50–285 s of machine time per workload**, with a
  break-even of **65–567 runs**.
* **Asking for a better algorithm beats asking for a translation** (H2 supported). On the same
  recorded inputs, the geometric-mean per-call speedup over CPython is 16.3× for literal
  translation and 56.3× for the "optimized" strategy. On 7 of 13 functions the agent changed the
  algorithm (O(n²)→O(n log n) inversions, O(n²)→O(n) pair counting, a segmented sieve, a
  loop-interchanged matmul), and the N-version oracle checked those changes at sizes where CPython
  is too slow to serve as the reference.
* **The LLM-written Rust beats a deterministic type-specialized compiler.** With observed types
  as annotations, mypyc gives a 2.5× geomean; literal Rust beats mypyc on 12 of 13 functions
  (6.5× geomean ratio). mypyc wins on `run_length` (3.8× vs 3.0×).
* **Transformers: no meaningful acceleration of generation** (H6 falsified for decoding). RiT
  found exactly one eligible function in Transformers, `fetch__all__`, which runs at import time.
  It went native inside the unmodified library: 3,421/3,421 calls, identical output, and
  `import transformers` became **57 ms (6.5 %) faster**. End-to-end `generate.py` and
  per-token latency did not change within noise, on CPU or MPS, with or without `torch.compile`.
  During decoding, Python overhead is real (25 % of CPU time on CPU, 46 % of wall time on MPS),
  but it all sits in `nn.Module` dispatch and `forward` methods that operate on tensors. That is
  outside RiT's function model and is exactly what `torch.compile` removes (MPS batch 1:
  0.605 s → 0.447 s).
* **A real ML evaluation pipeline does speed up** (experiment 1 of §10, run 2026-12-13). An
  unmodified ROUGE evaluation of the Lead-3 baseline on the full CNN/DailyMail test set
  (`datasets` + Google's `rouge_score`) ran **2.48× faster end to end** (7.42 s → 3.00 s).
  With stemming on it ran 1.42× faster (14.1 s → 9.9 s). All four ROUGE scores were identical,
  RiT found the two hotspots inside `rouge_score` on its own, and they cost $0.15 and 64 s,
  paying back after 15 runs at the *default* cost-model settings.
* **RiT and `torch.compile` coexist** (no graph breaks, identical outputs; the native is used
  eagerly while Dynamo traces the Python original), but they add nothing to each other on these
  workloads.
* **The gates rejected what they should.** Tensor-typed and method hot spots were never
  selected. Of the three preprocessing helpers in the PyTorch workload, all were synthesized
  correctly, and all were rejected by the measured speedup gate (0.57×, 0.81×, 0.85×): converting
  each list element across the boundary (≈2 ns/element) costs as much as the C-level work
  CPython already does on it.

## 1. Prior art and where RiT stands

Full review with URLs and verification notes: [`docs/prior-art.md`](docs/prior-art.md)
(accessed 2026-12-12). Summary:

| system | what it actually does | relation to RiT |
|---|---|---|
| **fast-anything** (EL4CTEO, 2026-11) | cProfile → purity check → record ≤500 real calls → coding agent writes PyO3 crate → replay + edge cases + held-out calls → benchmark gate → **edits the source file** with `f = _load() or f` | Same core loop. Already solved: agent porting, differential replay, gates. Verified in `src/python.rs::shim`: no per-call guard, import-time fallback only, skips `site-packages`. |
| **Rust Anything** (erkamyaman, 2026-11) | record / agent-port / diff / gate / fuzz / shadow, migration-oriented, edits files | Already solved for record/replay validation. Python evidence: CPython `colorsys`. |
| **Codeflash** | LLM rewrites *Python* source (algorithmic), validated by generated/replay tests, delivered as PRs | Already solved: LLM-found algorithmic improvements validated by tests. |
| **Rextio** | deterministic AOT typed-Python → Rust/PyO3, runtime fallback/demotion, no LLM | Deterministic baseline idea; reports ~1.02× on a PyTorch MLP. |
| **Imre** (Astral) | AOT typed-Python → LLVM standalone binaries, no fallback | Not a runtime. |
| **agentic-compiler** (PyPI) | advertises runtime profile→compile→hot-swap; Rust path is a stub, Numba path real, no LLM | Concept advertised before; not implemented for Rust. |
| Numba / PyPy / CPython JIT / Dynamo+Inductor | guarded type specialisation, deopt, persistent compile caches | Already solved for deterministic compilation. RiT reuses the guard/dispatch/cache-key vocabulary. |
| PIE, AlphaDev, STOKE, Souper, VERT, Syzygy | LLM/search-based optimisation and translation, testing then verification | Methodological prior art; VERT (Kani bounded model checking) is the obvious next validation tier. |

**Claims RiT does not make**: first LLM Python→Rust porting; first differential validation of
LLM ports; proof of equivalence; being a JIT; general PyTorch/Transformers speedups; novel
persistent compile caching.

**Candidate differentiators** (to our knowledge as of 2026-12-12, each tested below):

1. Transparent installation into an *unmodified* process — including third-party
   `site-packages` code — with no source edits (import-time AST wiring, §5).
2. Per-call exact-type guards in native code with Python fallback, runtime fallback on
   representation limits (i64 overflow), panic containment (§5).
3. Cost-bounded shadow execution with persistent deoptimisation (§5).
4. Multi-strategy synthesis selected by measurement, with an **N-version oracle**: a validated
   literal translation is used as the reference for an algorithmically different candidate on
   inputs too large for CPython to check (§4).
5. Interoperability with `torch.compile` (Dynamo polyfill registration) (§6).
6. An honest measurement of where Python overhead actually is in PyTorch/Transformers
   workloads (§6).

## 2. Hypotheses (falsifiable)

| id | hypothesis | falsified if |
|---|---|---|
| H1 | Profiling + static analysis automatically finds eligible hotspots in unmodified programs | no eligible candidate is found in a workload whose hotspot is a pure function |
| H2 | Agentic synthesis with an *optimized* strategy beats literal translation | optimized ≤ literal on most functions, or optimized candidates fail validation more often |
| H3 | Agentic synthesis beats a deterministic type-specialised compiler (mypyc with observed types) | mypyc ≥ RiT-literal on most functions |
| H4 | Observed runtime information (types, sizes) is sufficient to specialise correctly | validated natives produce wrong results on unseen inputs (shadow mismatches, deopts) |
| H5 | Persistent compilation amortises expensive (LLM) optimisation | break-even > 100 runs for typical hotspots |
| H6 | RiT accelerates unmodified real-world ML programs | no measurable end-to-end change on Transformers/PyTorch workloads |
| H7 | RiT adds value beyond `torch.compile` | RiT+compile ≤ compile alone, or RiT breaks compiled graphs |
| H8 | Guards, dispatch and shadow execution keep correctness at acceptable overhead | dispatch overhead erases gains for small functions, or a wrong native escapes |

## 3. Methodology

* **End-to-end**: `benchmarks/run.py` runs each workload as a separate process in interleaved
  configurations (`python`, `rit-off` = launcher with natives disabled, `rit`, cold first load)
  with N repeats; reports median/min/stdev, and checks byte-identical stdout across all
  configurations. Profiling overhead = `rit profile` wall / `python` wall.
* **Per-function**: the validator benchmarks the complete call path (guard + conversion + native
  body + result conversion) on recorded inputs, min-of-5 with auto-ranged loop counts.
  `benchmarks/baselines.py` re-times Python, mypyc, RiT-literal and RiT-optimized on the same
  recorded inputs and checks strict equality.
* **Correctness**: every activated native passed replay of recorded inputs, deterministic edge
  cases, Hypothesis property tests, guard probes (bool/float/subclass/huge-int/surrogate inputs
  must reach Python), dynamic purity and aliasing checks, and (for non-literal strategies) the
  N-version oracle. Failures are recorded, never hidden.
* **Costs**: synthesis wall time and USD (reported by the CLI), build time, validation time,
  per entry in the cache metadata.
* **Transformers**: `bench_generate.py` (load time separate; TTFT, ITL, tok/s; SHA-256 of the
  generated token ids) and `overhead.py` (generation-only cProfile + torch.profiler).

## 4. Results

Raw data: `benchmarks/results/*.json`. The generated Rust, prompts' outputs and validation
reports for every synthesized function are in `benchmarks/results/synthesized/<file>.<function>/`.

### 4.1 End to end, pure Python and PyTorch (`results/pure_python.json`, `results/economics.json`)

Median of 7 interleaved runs per configuration. `rit-off` = RiT launcher with natives disabled
(launcher + import-hook overhead). `cold` = first run right after the natives were (re)written
(median of 3). `profile` = `rit profile` wall / `python` wall. Costs are machine seconds
(synthesis + build + validation) and USD reported by the provider for the final synthesis run of
each function (superseded attempts are not counted, so these are lower bounds). Break-even =
optimization machine-seconds / seconds saved per run.

| workload | python | rit-off | rit | speedup | cold | profile overhead | natives | cost | break-even |
|---|---|---|---|---|---|---|---|---|---|
| primes | 1.169 s | 1.177 | 0.033 | **35.9×** | 0.171 | 1.13× | 1 | 93 s, $0.09 | 82 runs |
| inversions | 1.161 | 1.180 | 0.036 | **32.3×** | 0.263 | 1.09× | 2 | 73 s, $0.14 | 65 |
| strings | 0.622 | 0.643 | 0.042 | **14.9×** | 0.271 | 6.40× | 2 | 50 s, $0.15 | 87 |
| nested_loops | 0.529 | 0.545 | 0.087 | **6.1×** | 0.323 | 6.34× | 2 | 66 s, $0.16 | 150 |
| dicts | 0.762 | 0.802 | 0.217 | **3.5×** | 0.460 | 3.55× | 2 | 132 s, $0.13 | 242 |
| lists | 0.737 | 0.746 | 0.234 | **3.1×** | 0.707 | 5.81× | 4 | 285 s, $0.25 | 567 |
| json_transform | 0.463 | 0.469 | 0.465 | 1.00× | — | 2.00× | 0 (all `dict[str, Any]`) | 0 | — |
| torch small_ops | 0.705 | 0.706 | 0.692 | 1.02× | — | 2.21× | 0 (tensor args) | 0 | — |
| torch preprocess | 0.621 | 0.625 | 0.622 | 1.00× | — | 3.00× | 0 (3 rejected < 1.2×) | 73 s, $0.20 | never |
| torch orchestration | 0.528 | 0.536 | 0.543 | 0.97× | — | 2.70× | 0 (helpers < 2 % share) | 0 | — |

All 10 workloads produced byte-identical stdout in every configuration. The launcher costs
0–5 % (`rit-off` vs `python`, mostly within noise; up to 40 ms on `dicts`).

Observations:
* **Profiling overhead is the weakest part of the lifecycle**: cProfile inflates call-heavy
  programs 3–6×. For `strings`, `caesar`'s profiled inclusive time (1.9 s) exceeds the whole
  unprofiled program (0.58 s). It is paid once per program version, but a sampling profiler is
  needed before the first run can be "ordinary".
* **Cold starts.** The first run after new natives are written is 0.17–0.71 s, versus
  0.03–0.23 s warm. Our hypothesis, not yet isolated, is macOS code-signature checks on the
  first `dlopen` of a new binary. It occurs once per artifact.
* **Shadow execution rarely fires in these workloads.** These hotspots are called 1–5 times
  per run with expensive arguments. Cost-bounded shadowing (≤ 1 % overhead) then checks one in
  every ⌈speedup/0.01⌉ calls, and the first-N rule applies only to calls under 50 µs. So
  expensive, rarely-called natives get *no runtime cross-check*, and their correctness rests
  entirely on pre-activation validation (see §8).

### 4.2 Literal vs optimized vs deterministic compilation (`results/baselines.json`)

Per-call time on the same recorded inputs (up to 12 per function), through each variant's normal
Python entry point, conversions included. Every variant matched CPython (strict equality) on
every input.

| function | mypyc | RiT literal | RiT optimized | what "optimized" changed (from the code) |
|---|---|---|---|---|
| pairs_with_sum | 10.8× | 77.3× | **9452×** | O(n²) → O(n): dense counting array if value range ≤ 4M, else hash map |
| count_primes | 1.6× | 52.5× | **3794×** | trial division → segmented sieve; Fallback above 10¹² |
| count_inversions | 11.9× | 355× | **3151×** | O(n²) → O(n log n) merge sort with insertion-sort runs |
| unique_in_order | — | 657× | **1702×** | (first-pass measurement; not in baseline run) |
| caesar | 1.5× | 58.3× | **164.9×** | 256-entry byte translation table (only ASCII letters change, so UTF-8 stays valid); `shift.rem_euclid(26)` avoids overflow |
| matmul | 2.9× | 24.9× | **117.2×** | i-k-j loop order with row accumulators, bit-identical float sums |
| cooccurrence | 2.0× | 15.0× | **58.2×** | dense `span²` count table when the id span ≤ 2048 (≤ 16 MB), insertion order tracked separately to reproduce dict order; hash path otherwise |
| word_lengths | 0.8× | 19.1× | **43.5×** | fuses `normalize` + `split` + count into one pass over ASCII bytes; non-ASCII input → Python fallback (Unicode `lower`/`isalnum`) |
| histogram | 4.0× | 22.2× | 23.6× | — |
| blur | 3.3× | 5.9× | 6.5× | — |
| moving_average | 4.0× | 4.8× | 4.8× | — |
| run_length | **3.8×** | 2.9× | 3.0× | — (mypyc wins) |
| bigram_counts | 1.4× | 2.7× | 2.6× | — |
| fetch__all__ (Transformers) | 0.44× | **1.98×** | 1.80× | — (literal kept) |
| **geomean (13 fns)** | **2.5×** | **16.3×** | **56.3×** | |

Note that the agent's algorithmic choices carry data-dependent resource costs that validation does
not bound: `pairs_with_sum` allocates up to 32 MB and `cooccurrence` up to 16 MB for dense
tables. Both are bounded by the model's own size checks, which RiT checked only by reading them.

mypyc compiled the original source annotated with the observed argument types, with no other
changes. Unannotated empty containers were allowed to become `dict[Any, Any]`; without that,
mypyc refused 3 of 13 functions. mypyc is not the strongest deterministic baseline: Numba could
not be installed (the disk was full), and Cython with annotations is untested. These comparisons
are per call on recorded inputs; end-to-end effects are in §4.1.

### 4.3 Transformers (`results/transformers_*.json*`)

SmolLM2-135M, greedy, 128 new tokens, model loading excluded.

**Discovery.** `rit profile examples/generate.py`: 150 hot functions, 17 analyzed, **1
eligible**: `transformers.utils.import_utils.fetch__all__(str) -> list[str]`, which parses
`__all__` from module source text and runs 3,421 times during `import transformers`.
Everything in the decode loop was ineligible: methods, `nn.Module.__call__`, tensor arguments.

**Effect** (interleaved, 7 rounds, `results/transformers_fetch_all.json`):

| | python | rit-off | rit |
|---|---|---|---|
| `import transformers` + Auto classes | 886.7 ms (sd 12.3) | 876.5 (8.6) | **819.9** (24.6) |
| `examples/generate.py` wall | 3.022 s | 3.003 | 2.982 |

Generation (interleaved A/B, 6 rounds × 3 repeats, CPU batch 1, `results/transformers_ab_interleaved.json`):

| | total (median) | inter-token latency | token digest |
|---|---|---|---|
| python | 1.145 s | 8.67 ms | 072f0ffd… |
| rit | 1.134 s | 8.64 ms | 072f0ffd… |
| python + compile | 0.948 s | 7.29 ms | 4a65ce7e… |
| rit + compile | 0.937 s | 7.23 ms | 4a65ce7e… |

Token IDs are identical between python and rit in every configuration measured (CPU/MPS ×
batch 1/8 × eager/compile; `results/transformers_generate.jsonl`). Compiled and eager runs
produce different (but each deterministic) tokens; that is a property of `torch.compile`, not of
RiT.

*Methodology failure, kept as a finding:* the first sweep (`transformers_generate.jsonl`) ran
configurations back to back and showed rit 14–24 % *slower* on CPU (e.g. ITL 7.70 → 9.52 ms
with compile). An interleaved rerun showed no difference. The sweep is kept for its
digests and its MPS/batch coverage, but its timings cannot support comparisons of a few percent.

**Where decode-time Python overhead is** (`results/transformers_overhead.jsonl`, batch 1):

| | CPU | MPS |
|---|---|---|
| ms / token | 9.09 | 4.15 |
| Python self-time share (cProfile) | 25 % | 56 % |
| time outside torch operators (torch.profiler) | 20 % | 46 % |
| top Python self-time | `Module._call_impl` (58k calls), `Module.__getattr__` (117k), `LlamaRMSNorm.forward`, `LlamaAttention.forward`, `apply_rotary_pos_emb`, `rotate_half` | same set |

On MPS, about half of decode time is Python, so a Python-overhead tool has a real target there.
But all of it is tensor-manipulating methods and module dispatch. Removing it requires either
graph capture (`torch.compile`: −26 % at MPS batch 1) or a native implementation of the
`nn.Module` call protocol over opaque tensors, which RiT does not attempt.

### 4.4 Dispatch overhead (`results/dispatch.json`, H8)

| path | ns / call |
|---|---|
| Python `add(a, b)` | 18.1 |
| RiT native (guards + conversion + body) | 20.9 |
| trampoline (Python function calling the native, as a `__code__` swap would) | 35.8 |
| guard miss → Python fallback | 31.1 |
| deoptimized native → Python | 27.2 |
| shadowed call (native + Python + compare) | 38.1 |

`sum(list[int])`: the native is 0.82–0.97× the speed of CPython's `sum` for 10–100,000 elements.
Strict element conversion costs about 2 ns/element, the same as CPython's own C loop over the
list. **Natives only pay off when each element gets non-trivial Python-level work**, which is
what the speedup gate measured for the PyTorch preprocessing helpers.

### 4.5 Correctness evidence

Each of the 14 active natives passed: replay of recorded inputs (47–560 checks per function),
deterministic edge cases, Hypothesis, guard probes, purity and aliasing checks, and (for
non-literal strategies) the N-version oracle at up to 100× the observed sizes. Exception
behavior was matched where it occurred (e.g. 125 IndexError/ZeroDivisionError cases for
`blur`, 29 for `matmul`). Across the measured end-to-end runs, no guard fallback, runtime
fallback, panic or shadow mismatch occurred. The test suite also checks the negative cases: a
subtly wrong `fsum` (naive summation, and a float `0.0` where Python returns the int `0` for
an empty list) is rejected by validation. A planted `if n == 77777: return 42` bug that
validation cannot see is caught by shadow execution, which deoptimizes the native persistently,
**but only when shadowing is forced on every call** (`tests/test_pipeline.py` sets
`RIT_SHADOW_FIRST=100000`).

**Correction (2026-12-13): under the default shadow policy the planted bug goes undetected.**
Rerunning `tests/data/shadow.py` with default settings printed `683041750 42` instead of
`683041750 3024591976` on three consecutive runs. 4 of 301 calls were shadowed (the first
four, since each Python call costs under 50 µs), and the buggy input is the last call. The
1 % budget gives `every = ⌈446.28/0.01⌉ = 44,628`, so periodic shadowing never fires in a
301-call program.

What this is *not*: a proof of equivalence. The planted-bug result shows the limit concretely:
a discrepancy on an input that neither validation nor sampled shadowing reaches produces a
**silently wrong result**.

### 4.6 An ML evaluation pipeline: ROUGE on CNN/DailyMail (`results/rouge_lead3.json`)

The question: is there a real ML workload whose Python overhead is *eligible*? Decoding is not
(§4.3), and Transformers' n-gram blocking helpers take `torch.Tensor` arguments. Evaluation is:
ROUGE, the standard summarization metric, is computed by Google's `rouge_score` package in pure
Python. It is used directly, through `evaluate.load("rouge")`, and in Transformers' summarization
examples.

**Program** (`benchmarks/ml/rouge_lead3.py`, written like an ordinary eval script, nothing
RiT-specific): load the CNN/DailyMail 3.0.0 test split with `datasets` (11,490 articles), predict
the first three sentences (the classic Lead-3 baseline), and score with
`RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"])`. Our Lead-3 scores (R1 38.55 / R2
16.97 / RLsum 35.15) are a little below the published ~40.3 / 17.7 / 36.6 because of the simple
regex sentence splitter. This does not affect the comparison: every configuration scores the
same predictions.

**Discovery** (`rit profile`, no hints). Under cProfile, `rouge_scorer._lcs_table(list[str],
list[str]) -> list[list[int]]` accounts for 11.8 s of 16 s, including 97M calls to `max`, and
`lcs_ind` (LCS + backtrack, used by `rougeLsum`) for 6.4 s. Both are eligible. The callers are
not: `_score_lcs` builds a `Score` namedtuple, `RougeScorer.score` is a method, and the
stemmer/tokenizer use methods and regexes.

**Synthesis** (Claude, default settings, `RIT_FUTURE_RUNS` *not* raised):

| function | literal | optimized | kept | cost |
|---|---|---|---|---|
| `_lcs_table` | **10.1×** | 9.0× | literal | 32 s, $0.069 |
| `lcs_ind` | **16.8×** | 14.7× | literal | 32 s, $0.082 |

The "optimized" strategy lost both times: the LCS dynamic program is already the right
algorithm, and measurement-based selection kept the translation. `_lcs_table` gains less than
`lcs_ind` because it must return the whole (rows+1)×(cols+1) table to Python, even though
`rougeL` reads only the last cell. That function boundary was chosen by the library author, and
RiT cannot move it because the caller is ineligible.

**End to end** (interleaved, 7 rounds):

| configuration | python | rit-off | rit | speedup |
|---|---|---|---|---|
| default (`use_stemmer=False`, as in `evaluate`) | 7.423 s (sd 0.40) | 7.271 | **2.997** (sd 0.19) | **2.48×** |
| `use_stemmer=True` (as in Transformers' `run_summarization`) | 14.120 s (sd 0.68) | 14.279 | **9.921** (sd 0.28) | **1.42×** |

The ROUGE scores were identical to 4 decimals across all configurations. One run made 145,424
native calls (11,573 `_lcs_table`, 133,851 `lcs_ind`) with 0 guard fallbacks, 0 runtime
fallbacks, 0 panics, and 98 shadow checks with no mismatch. Because these natives are cheap per
call, cost-bounded shadowing does sample them, unlike the single-call hotspots of §4.1.

**Economics**: 64 s of machine time and $0.15 against a saving of 4.2–4.4 s per run, so
break-even comes after **15 runs**. With stemming on, the remaining time is dominated by NLTK's
Porter stemmer (class methods, ineligible), which is the next limit of the function model.

### 4.7 Would method support help? A what-if over four profiles (`rust_in_time/methods.py`)

Every negative result so far ended with "the hot code is a method". Before building method
support, we measured what it would unlock. "Tier 1" = methods that only *read* plain-data state
from `self`: such a method is a pure function of `(self.a, self.b, ..., args)`, so RiT's model
(exact-type guards, fallback, shadowing) would carry over unchanged, with one extra guard on
`type(self)`. The recorder now notes how every attribute a method uses resolves on its receiver
(instance data and its type, class constant, method, descriptor, dynamic), without running
attribute code. `rit report` lifts each hot method into a function and runs the regular
eligibility checker on it, classifying rejections. The runtime does not implement tier 1.

| target | hot-method share of Python self time | tier-1 eligible | dominant blocker |
|---|---|---|---|
| datatrove FineWeb stage 1 (2,000 CC pages) | 50 % | 0.3 % (`Counter.__missing__`) | non-plain state, 38.8 %: `Language.make_doc` calls spaCy's Cython tokenizer |
| ROUGE, `use_stemmer=False` | 5 % | 0.9 % (`Counter.__missing__`) | `RougeScorer.score` reads `self._tokenizer` |
| ROUGE, `use_stemmer=True` | 60 % | 0.3 % (`Counter.__missing__`) | non-plain state, 57.1 %: NLTK `PorterStemmer` |
| mlinter on transformers | 7 % | 0 | `ast.NodeVisitor` passes `self` along |
| SmolLM2 `generate` | 23 % | 0 | `*args/**kwargs`, tensors, decorated `forward` |

`Counter.__missing__` qualifies but saves nothing (3M calls of nanoseconds each). Writes to
`self` (tier 2) would add at most 3.4 %. **The method form is not the limit; the state is.** Hot
methods hold objects (tokenizers, models, stemmers, tensors), and lifting them changes nothing.
The Porter stemmer, named in §10 as the next target, is the closest miss. Its first blocker is
`self.vowels`, a `frozenset`, which is outside the type model. Behind it,
`_apply_rule_list` (7.1 s) and the `_step*` methods iterate rule tables whose conditions are
lambdas, i.e. calls back into Python. With set support, only the per-character helpers
(`_is_consonant`, `_measure`) would qualify, and they are too cheap per call to win. Decision:
do not build tier-1 method support; keep the what-if in the report as a diagnostic
(`RIT_METHOD_WHATIF=0` disables it).

The datatrove port (`benchmarks/datatrove/fineweb_local.py`) runs `examples/fineweb.py`'s stage 1
unmodified except for a single in-process executor, local paths and the `fork` start method.
Plain Python: 55 s, of which Trafilatura 69 % (in a child process, out of reach), the Gopher
repetition filter 24 %, mostly spaCy word splitting. Its module-level n-gram helpers are eligible
but total ~1.6 s (~3 %), and the cost model correctly calls them below threshold.

### 4.8 A CPython-native backend? Typed Cython for the Porter stemmer (`results/cython_porter/`)

§4.7 showed that the blocker is object state, not the method form. Rust/PyO3 converts arguments
into Rust values, so it cannot touch objects at all. Code generated against the CPython C API
can: it reads attributes, calls methods and lambdas, and walks objects in place. We asked whether
that is worth a backend, using the closest miss of §4.7, NLTK 3.10.4's `PorterStemmer` (57 % of
stemmed ROUGE's Python time: methods, a `frozenset`, rule tables of lambdas). Raw C written by
the model would put reference counting and error paths in its hands, so the target was
**Cython**: the compiler emits the C-API code, and the model writes types and structure.

**Workload**: the exact `stem()` call stream of stemmed ROUGE on the CNN/DailyMail test split,
recorded from a real run: 1,870,344 calls over 43,243 distinct words. Variants:

* `python`: NLTK as shipped;
* `cython (unmodified)`: `cythonize -3` on the unmodified `porter.py`, no LLM;
* `mypyc (unmodified)`: mypyc compiles the unmodified file but **crashes on import**: the
  `mode=NLTK_EXTENSIONS` default refers to a class attribute from the class body. A one-line
  patch (`mode="NLTK_EXTENSIONS"`) was needed;
* `typed Cython (Claude)`: one shot through RiT's `claude` provider (tools disabled, empty
  working directory): "port to Cython 3, identical results for every str in every mode, no
  caching across calls, no nltk imports, no I/O or extern blocks". 205 s, $0.56, 514 lines.
  The answer unrolls every rule into C helpers over a 64-entry `Py_UCS4` stack buffer
  (`PyMem_Malloc` for longer words, freed in `finally`) and builds the result as
  `original[:p] + ascii_tail`;
* `python+memo`: `lru_cache` on `stem`, as a reference for what caching alone gives (not
  compilation).

**Validation**: every compiled variant against the original on 429,756 inputs (the 43,243
workload words, their upper-case and capitalised forms, 300k random strings weighted towards
vowels and `y` with lengths up to 100 to exercise the heap path, plus Unicode and other edge
cases), in all 3 modes, with `to_lowercase` True and False: **0 mismatches** for all three. The
typed Cython was correct on the first attempt.

| variant | stemming only (min of 5) | per call | stemmed ROUGE end to end (median of 3, interleaved) |
|---|---|---|---|
| python | 6.096 s | 3,259 ns | 15.47 s |
| cython (unmodified) | 5.048 s (1.2×) | 2,699 ns | 14.12 s (1.10×) |
| mypyc (unmodified + 1-line patch) | 6.458 s (**0.9×**) | 3,453 ns | 15.71 s (0.98×) |
| **typed Cython (Claude)** | **0.139 s (43.8×)** | **74 ns** | **9.32 s (1.66×)** |
| python+memo (reference) | 0.202 s (30.2×) | 108 ns | 9.28 s (1.67×) |

ROUGE scores were identical in every configuration. Findings:

* **Compiling the Python gives nothing here; the specialisation does.** Unmodified Cython and
  mypyc stay within ±20 % of CPython 3.13 on this object- and string-heavy code. The 43.8× comes
  from what the model changed: lambdas and rule lists replaced by direct code, characters handled
  as `Py_UCS4` in a C buffer, one string allocation per call.
* **It reaches code that the Rust backend cannot.** This is a class with object state and
  callbacks, the case §4.7 ruled out for method support. End to end, the stemmer's ~6.1 s
  disappears. The remaining 9.3 s is mostly the LCS functions that the Rust path already
  accelerates (§4.6), so the two backends compose. A combined run was not measured.
* **Economics**: 205 s of synthesis plus a ~10 s build against ~6.1 s saved per run, so
  break-even after ~35 runs.
* **Safety cost.** Cython took reference counting out of the model's hands, but the fast code is
  essentially C: raw `Py_UCS4*` pointers under `boundscheck=False`. Cython never bounds-checks
  pointer indexing, so memory safety rested on review (bounds traced by hand) and on testing,
  not on the language. A Rust panic becomes a fallback; an out-of-bounds write here corrupts the
  process. A production backend would need a policy, for example typed memoryviews (checked)
  instead of raw pointers, `PyMem_*` forbidden, and the cost of those checks measured.
* **Runtime model.** The answer is a `cdef class` that replaces the whole class, so instances are
  native objects. That fits RiT only because the state is read-only (`mode`, a fixed table).
  Per-call fallback to the Python class is not possible once instances are native.

### 4.9 Rust vs Cython as the backend, on the 13 functions of §4.2 (`results/backend_compare.json`)

Question: could Cython replace Rust entirely, or should RiT be hybrid? Cython covers objects
(§4.8) but the Porter result used raw pointers. The open number was the cost of a **memory-safe
Cython subset** on plain-data code. `benchmarks/backend_compare/compare.py` compares, on inputs
recorded by fresh profiles of the same programs:

* **rust-literal / rust-optimized**: the archived validated `generated.rs`, rebuilt with RiT's
  compiler (no new synthesis). They reproduce §4.2: 16.3× / 56.8× geomean (56.3× before);
* **cython-unsafe**: Claude, the same OPTIMIZED brief, any Cython feature;
* **cython-safe**: the same brief under a scanner-enforced subset: no pointers, address-of,
  pointer casts or manual memory; no cimport outside `libc.math`; no `noexcept`/`nogil`; no
  directive disabling checks. The build forces `boundscheck`, `wraparound`, `overflowcheck`,
  `initializedcheck` on and `cdivision` off. Out-of-range indexing and C integer overflow raise
  `IndexError`/`OverflowError`, which the wrapper treats as "fall back to Python". Candidates are
  pure, so re-running the original is always correct. This plays the role Rust panics play.

Each Cython candidate went through a sandboxed build and sandboxed validation with RiT's
validator stages (recorded replay, edge cases, Hypothesis, and an N-version oracle against the
literal Rust at larger sizes), with up to 2 repairs (RiT's Rust budget). Candidates that fell back
on the recorded inputs were rejected, so timings compare native paths. Each variant was timed in
its own sandboxed process against CPython in that same process.

| function | rust-literal | rust-optimized | cython-unsafe | cython-safe |
|---|---|---|---|---|
| count_inversions | 362.7× | **3395.0×** | 1827.4× | 1823.8× |
| moving_average | 5.0× | 4.5× | **5.4×** | 4.9× |
| count_primes | 51.0× | **3697.8×** | 3410.2× | 892.0× |
| pairs_with_sum | 76.9× | **9636.7×** | 8679.3× | 9416.5× |
| run_length | 3.0× | 3.1× | **4.6×** | 4.5× |
| histogram | 23.6× | 24.2× | **41.0×** | 34.7× |
| matmul | 25.0× | **118.7×** | 111.0× | 54.0× |
| cooccurrence | 14.5× | **61.0×** | 55.9× | 52.8× |
| word_lengths | 19.1× | **43.7×** | 37.5× | 31.7× |
| blur | 5.7× | **6.3×** | 6.0× | 5.1× |
| caesar | 60.0× | 171.8× | **177.6×** | 106.4× |
| fetch__all__ | 1.8× | 1.7× | **101.3×** | 1.3× |
| bigram_counts | 2.7× | 2.7× | 1.9× | **6.0×** |
| **geomean (13)** | 16.3× | 56.8× | **75.6×** | 46.3× |
| **geomean without fetch__all__ (12)** | 19.6× | **76.2×** | 73.8× | 62.3× |

* **Performance is not the obstacle to a Cython-only backend.** Without the outlier, unsafe Cython
  reaches 0.96 of the best Rust per function (geomean) and safe Cython 0.81. Safe Cython is within
  1.5× of the best Rust on 8 of 12 functions. The gaps are tight array loops where the checks cost:
  `count_primes` (sieve, 4.1×), `matmul` (2.2×), `count_inversions` (1.9×), `caesar` (1.6×). The
  safety tax, safe over unsafe, is 0.84 overall.
* **`fetch__all__` is an algorithm effect, not a language effect.** The unsafe candidate locates
  the last `__all__` at a line start with `rfind`, reproducing `splitlines()`'s line-break set,
  and splits only the tail. No Rust strategy found this. With one sample per variant, algorithm
  choice dominates single functions (also `bigram_counts`: safe 6.0× vs unsafe 1.9×).
* **First observed memory-safety failure.** `blur`'s second unsafe attempt **segfaulted** (exit
  −11) during validation. The sandbox contained it and the third attempt passed. Inside an
  application process this is a crash, where a Rust panic would have been a fallback.
* **Attempts.** No candidate failed differential validation on a logic error. Unsafe: 12 of 13 on
  the first attempt (blur: a `cdef extern` rejected by the scanner, then the segfault). Safe: 8 of
  13 on the first attempt. All 5 retries were scanner rejections: 4 `cpython` cimports and one
  scanner false positive (`array.array('q', [0]) * n` read as a pointer type). Cost: $1.60 for 26
  candidates.
* **Caveats.** One LLM sample per variant. Cython is called through a Python-level `try/except`
  fallback wrapper, while Rust's dispatch is native; this slightly favours Rust on tiny calls. The
  safe policy relies on the scanner and on Cython's checks being complete (`noexcept` is banned
  because it would swallow the check exceptions).

**The object case under the safe policy.** The Porter task of §4.8 was rerun under the same safe
policy and repair budget (`benchmarks/cython_porter/synthesize_safe.py`). It passed on the first
attempt (115 s, $0.38): 0 mismatches on the same 429,756 inputs × 3 modes × 2 lowercase settings.
It works on Python `str` objects with bounds-checked `Py_UCS4` indexing, without C buffers. In a
rerun of all variants (same harness as §4.8):

| Porter variant | stemming only (min of 5) | stemmed ROUGE end to end (median of 3) |
|---|---|---|
| python | 5.920 s | 15.42 s |
| typed Cython, unsafe (§4.8) | 43.8× (72 ns/call) | 1.77× |
| **typed Cython, safe policy** | **26.4× (120 ns/call)** | **1.73×** |
| python+memo (reference) | 30.4× | 1.74× |

The safety tax is 0.60 on the stemmer alone and disappears end to end (1.73× vs 1.77×), because
either version reduces the stemmer to a small fraction of the run. Scores were identical.

**Decision.** Both questions are now answered with data: safe Cython reaches 0.81 of the best
Rust on plain data, and keeps the object-code gain. A Cython-only backend is therefore viable.
We nevertheless recommend a **hybrid**: keep Rust for plain-data functions, where it is
faster (up to 4× on array-heavy loops), its safety comes from the language rather than a scanner,
and the runtime crate already exists. Add a safe-Cython backend for what Rust cannot reach
(methods, classes, callbacks, object state), selected by the same measurement-based rule. Revisit
consolidation if maintaining two backends costs more than the ~20 % plain-data gap.

### 4.10 The hybrid backend in RiT, on real applications

The decision of §4.9 is implemented (`cython_backend.py`, `cython_candidates.py`,
`cython_validator.py`, `cython_optimize.py`):

- **Units.** Module-level functions of any argument type, and methods of module-level classes.
  Eligibility is about purity, not types: reading any attribute of `self`/arguments, calling pure
  methods (str, set, Counter, regex queries), lambdas, closures, same-class methods and module
  helpers (bundled), allow-listed pure stdlib (`math`, `re`, `itertools`, `collections`...).
  Rejected: writes to `self`/arguments/globals, calls of methods on objects held by `self`
  (unknown effects), `self` escaping, I/O, `global`, generators. A helper may mutate a parameter
  only if every call site passes a fresh local (checked transitively).
- **Subclass specialisation.** A base-class method called on subclasses (sacrebleu
  `Metric._extract_corpus_statistics` on `CHRF`) gets one unit per observed subclass with ≥ 20 % of
  the receivers. The recorder stores each receiver type's MRO; `self.<name>` then resolves through
  that MRO, so the subclass's overrides of the hooks the method calls *are* the unit (the analysis,
  the prompt context and the purity checks follow them, across modules). The unit is keyed by
  every class of the MRO plus each module's helpers and constants, installed on the subclass
  (`Sub.method = dispatcher`, falling back to the inherited function) with an exact
  `type(self) is Sub` guard, so further subclasses keep the original. At install, the live MRO
  must match the analysed one class by class (same order, source hash, helpers, constants), and
  the method must still resolve to the analysed definition; any difference keeps Python.
- **Cross-module helpers and staticmethods.** A name bound by `from m import f` is resolved to
  the module-level `def f` of `m` (from the profile's record of the bound function's code file,
  or from the package layout for relative imports) and bundled like a local helper: checked with
  its own module's constants and fresh-helper facts, shown to the model under a `# ---- module`
  header, and keyed by each import binding plus each such module's helper hashes and constants.
  At install every binding must still name the analysed function (or a RiT dispatcher wrapping
  it, when that helper is itself served natively) and the helpers and constants must be
  unchanged. `@staticmethod` methods called through `self` are checked without a receiver; a
  staticmethod is not a unit on its own (it is served inside its callers).
- **Selection.** Plain-data functions get a `cython` strategy that competes with Rust literal and
  optimized (fastest validated wins). Methods, object-taking functions and plain functions outside
  the Rust subset go to Cython only. Inner units already covered by a selected outer unit are
  skipped (call-count weighted, ≥ 99 % of calls from inside).
- **Inputs.** The profiler now pickles arguments of non-plain calls (≤ 12 per function, ≤ 2 MiB
  each; arrays/tensors skipped; no custom-pickling top-level objects; dunder methods skipped). The
  first version segfaulted: pickling ran an application `__reduce__`, the recorder observed that
  call and pickled again, recursively. The recorder now ignores calls made while it pickles.
- **Synthesis and build.** The model writes `rit_impl` under the safe policy (scanner + forced
  bounds/wraparound/overflow/initialisation checks). RiT appends a fixed dispatcher with the Rust
  dispatcher's interface: exact-type guards (for methods `type(self) is Class`, so subclass
  overrides keep the original), any exception = fallback to the original, shadow re-runs,
  deoptimisation on mismatch.
- **Validation** of object units runs in the sandbox against the real original: recorded inputs,
  edge values and Hypothesis on the plain-typed arguments (object arguments, `self` included, are
  taken from recorded inputs), strict equality, and purity (pickled arguments identical before and
  after, for original and candidate). Int arguments are kept within 8× the observed magnitude:
  an n-gram order of 2**63 made the *original* exhaust the 4 GiB limit.
- **Install.** Methods are installed by an AST-inserted `install_method(Class, name, keys)` after
  the class (identity = hash of the whole class plus module helpers).

**Stemmed ROUGE** (`rouge_lead3.py --stemmer`, 11,490 CNN/DM articles), one `rit optimize` with
default settings, 186 s, $0.54:

| unit | kind | Rust literal | Rust optimized | Cython | installed |
|---|---|---|---|---|---|
| `_lcs_table` | function | 10.1× | 8.9× | 9.3× (2nd attempt) | Rust |
| `lcs_ind` | function | 14.2× | 12.6× | 15.4× | Cython |
| `PorterStemmer.stem` (whole stemmer class) | method | — | — | 11.5× | Cython |

End to end: **20.5 s → 7.2 s (2.8×)**, scores identical, 100 % of the 1.87 M `stem` calls native,
no fallbacks. Rust alone (no stemmer) gave 2.5× on the unstemmed variant; the stemmer alone gave
1.73× (§4.9); together they compose.

**MT metrics** (`mt_eval.py`: sacrebleu chrF++, NLTK corpus BLEU, NLTK word edit distance, 3,000
articles). None of the hot functions was Rust-eligible (`set`, `Counter` returns, methods):

| unit | library | Cython |
|---|---|---|
| `edit_distance` (+ helpers mutating a fresh matrix) | NLTK | 61.7× |
| `extract_word_ngrams` | sacrebleu | 1.7× |
| `extract_all_char_ngrams` | sacrebleu | 1.5× (Counter construction dominates) |

User CPU **3.73 s → 2.32 s (1.6×)**, output identical, $0.22.

**Limits seen.** (1) The exact-class guard excluded methods always called on subclasses: datatrove
filters, spaCy `Language`, sacrebleu `Metric` (chrF's corpus statistics). Subclass specialisation
(above) lifts that restriction, but not by itself these units: `CHRF._extract_corpus_statistics`
still fails on logging calls and `_cache_references` writing `self` (genuinely impure). With
cross-module helpers and staticmethods, chrF's hot unit `CHRF._compute_segment_statistics`
(1.35 s of the 1.86 s corpus statistics) and `CHRF._extract_reference_info` become eligible.
One `rit optimize --only` (102 s, $0.28) made both active at the first attempt: 1.59× and 1.45×
against plain Python, output identical, all 12,000 calls native. End to end they add **nothing**:
`mt_eval.py --chrf-only` takes 2.40 s user CPU in plain Python, 1.86 s with last session's native
n-gram helpers alone, and 1.86 s with the two new units too. The units' speedup is the
helpers' speedup again (they bundle them), and what remains is `Counter` construction and
dict probing, which stay in CPython whoever calls them. Lesson for the cost model: a unit
covering already-native callees must be benchmarked against the *installed* state, not against
pure Python. **Now it is**: both validators time the original a second time with the other active
entries installed (in the sandbox, as the import hook would, `from m import f` bindings included)
and rank on that `speedup`; `speedup_vs_python` is kept alongside. Replaying the same two
generated units: `_extract_reference_info` drops from 1.43× to **0.99×** and is rejected;
`_compute_segment_statistics` drops from 1.60× to **1.22×**, just over the 1.2 threshold (12
samples, 129 → 106 µs per call, predicting ~0.13 s per run). Four interleaved `--chrf-only` runs
with it on/off give 1.90–2.05 s vs 2.05–2.07 s user CPU, about 0.1 s, consistent with the
prediction; the earlier "nothing" (three runs per state, 0.02 s apart) was within noise for a
gain this size. Serving subclasses only when they override none of the unit's methods would have
helped neither target: `CHRF` overrides exactly the hooks `Metric` calls. (2) Helpers from other
modules were not bundled (now they are, above); NLTK BLEU still uses the `ngrams` generator (§4.12: not worth supporting). (3) Object units are
validated on ≤ 12 recorded inputs plus ~400 generated ones, much less than §4.8's 430k; runtime
shadow checks (1,631 in one stemmed ROUGE run) add evidence after installation.

### 4.11 Why datatrove's hot code is rejected (profile of 2026-12-19, `tests/test_selection.py`)

Before building "impure calls on rare branches become fallback points" (the native would raise at
a logging call or a `self.stat_update` on a rarely taken branch, and the Python original would
run instead), we checked how much hot code that would admit. `rit profile` of the FineWeb stage 1
port (§4.7, 2,000 CC pages, output checksum unchanged), then both eligibility checkers (Rust, and
Cython with per-subclass units) over all 150 recorded hot units:

| first rejection reason | Python self time | share |
|---|---|---|
| calls an object outside the model (spaCy tokenizer, fastText, `URL_MATCH` regex, tldextract, warcio) | 8.06 s | 48 % |
| eligible, Cython | 2.39 s | 14 % |
| eligible, Rust | 1.75 s | 10 % |
| no runtime information (import machinery, generators) | 0.95 s | 6 % |
| mutates `self` or arguments (stats, `Trie.add_suffix`) | 0.48 s | 3 % |
| `*args`/`**kwargs`, unsupported constructs, non-constant defaults, C base classes | 1.2 s | 7 % |

Of 16.9 s of profiled Python self time (109 s wall, 86 s of it the parent blocked in `poll` on the
Trafilatura child), **rare-branch side effects account for almost nothing**: `stat_update`,
`update_doc_stats` and the writers together hold ~0.04 s. The impure calls that block units run
on *every* call. The largest, `Language.make_doc` (4.9 s), is not even Python overhead: it calls
spaCy's Cython tokenizer, which cProfile does not see as a separate entry, so its time lands in
`make_doc`'s self time; Python overhead is nearer 12 s. Everything eligible totals ~5–6 s under
cProfile (which inflates call-heavy code 3–6×), probably ~2 s of the 55 s plain run (< 4 %), and
the best units break even only after ~80 runs at the default cost. **Decision: do not build
rare-branch fallback points; datatrove is not a RiT target.**

The profile exposed three selection defects, now fixed:

1. **Idle time diluted the hotness threshold.** A unit had to hold 2 % of *total* profiled self
   time, 86 s of which was `select.poll`: no datatrove unit was even analysed. Native entries that
   block (`poll`/`select`/`kqueue`, lock `acquire`, `sleep`, `waitpid`, socket `recv`/`accept`) are
   now left out of the denominator; the profile records `wait_tottime` and `rit report` prints it.
   Four units now pass the threshold (`find_all_duplicate`, `parse_list`, `word_shape`,
   `like_num`), all correctly judged not worth it at 50 runs.
2. **A same-class method used as a value escaped the purity check.** `BaseFilter.filter_batch`
   is `return list(map(self.filter, batch))`; the checker followed direct `self.m()` calls only,
   so each per-subclass unit was "eligible" without its `filter` being checked, and a native
   error after some `filter` calls would have re-run their side effects in the fallback. Bound
   same-class methods used as values are now dependencies like direct calls: the three
   specialisations are rejected on `URLFilter.filter` (`self.tldextractor`), `LanguageFilter.filter`
   (mutates `doc`) and `split_into_words` (non-constant default). Separately, the estimate counted
   a unit's inclusive time as saved even when it calls a callable it received (that callable stays
   Python); such units are now credited with their own time only.
3. **`.add()` on a fresh local set was rejected.** The Cython checker now allows set and deque
   mutators (`add`, `discard`, `*_update`, `appendleft`, `popleft`, ...) on fresh locals, under
   the same aliasing rule as `list.append`; `find_all_duplicate` becomes eligible.

`rit report`'s per-function verdict column also ran the Rust checker only, showing Rust reasons
(e.g. "Assert") for units the Cython backend accepts. It now follows `rit optimize`: Rust if
eligible, else the Cython unit or its per-subclass specialisation, else the Cython reason.

### 4.12 Generator helpers: an upper bound on NLTK BLEU (`benchmarks/ml/bleu_upper_bound/`)

Both checkers reject `yield`, so a unit whose helper is a generator is out of reach. The narrow
case worth supporting is a pure generator consumed whole inside the unit, e.g.
`Counter(ngrams(tokens, n))`: the native code could build the sequence directly, and nothing
outside the unit ever sees a generator, so fallback and validation stay as they are. NLTK BLEU is
that case. Profiling NLTK `corpus_bleu` alone on the §4.10 inputs (3,000 CNN/DailyMail Lead-3
hypotheses) finds one blocked unit, `modified_precision`, but `yield` is not its only blocker:
`ngrams` also takes `**kwargs` (forwarded to `pad_sequence`), and the result is
`Fraction(..., _normalize=False)`.

Before building anything, we measured the ceiling: a hand-written Cython `modified_precision`
(n-grams inlined as a list of tuples) swapped into NLTK, 7 interleaved runs per side, three times.

| | `corpus_bleu` median | speedup | saved per run |
|---|---|---|---|
| plain NLTK | 0.25–0.42 s | | |
| hand-written Cython | 0.17–0.26 s | 1.34–1.63× | 0.06–0.16 s |

BLEU is identical and all 12,000 per-call results match. What remains is `Counter` and tuple
construction, already C in CPython (the §4.10 chrF lesson again). **Decision: do not build
generator-helper support;** the best case saves 0.06–0.16 s of a ~1.2 s run.

A trap for validators: NLTK's `Fraction` subclass compares unnormalised fractions wrongly
(`Fraction(2, 4, _normalize=False) == Fraction(2, 4, _normalize=False)` is `False`, because
`__eq__` mixes the normalised and the original numerator). A first equivalence check reported
5,997 false mismatches; comparing `(numerator, denominator)` gives 0. RiT's validators compare
results with `==` for objects, so an NLTK unit returning such a `Fraction` would have been rejected
even when correct. `rtypes.strict_equal` (validators and shadow checks) now compares a `Fraction`'s
numerator, denominator and instance attributes: 12,000/12,000 NLTK pairs agree, and an unreduced
2/4 no longer equals 1/2, since BLEU reads the unreduced parts.

### 4.13 `rit suggest`: bringing the native version's idea back to Python (`benchmarks/results/suggest/`)

In 7 of 13 functions the "optimized" strategy changed the algorithm (§4.2). Those changes do not
need Rust. `rit suggest` shows the model each active entry of the *project* (original bundle,
winning native code, per-strategy speedups, aggregate input statistics; never recorded values)
and asks whether the native version relies on an algorithm or data-structure change that would
also speed up CPython. A pure-Python answer is checked in the sandbox like a native candidate:
same result under `strict_equal` (or same exception type) and same effect on arguments, on every
recorded input, edge values and Hypothesis inputs; then both are timed on the recorded inputs.
Third-party entries (installed packages, `.venv/`, the standard library) are never sent: they are
listed as upstream bottlenecks with RiT's verdict, since native hot-swapping already serves them.

On the 13 §4.2 functions, rebuilt from the archived Rust without model calls, Claude through the
`claude` CLI's default model ($0.59, one call each, every answer correct on its first attempt):

| function | plain-Python speedup | native | change |
|---|---|---|---|
| `count_primes` | 1013× | 3625× | odds-only sieve with slice assignment, `bytearray.count` |
| `pairs_with_sum` | 648× | 9298× | O(n²) → O(n) with a `Counter` |
| `unique_in_order` | 435× | 1549× | O(n·k) → O(n) with a `set`, unhashables kept on the original path |
| `count_inversions` | 129× | 2933× | O(n²) → O(n log n) |
| `caesar` | 50× | 170× | `str.translate` |
| `word_lengths` | 4.9× | 45× | `bytes.translate` + `split` + `Counter` on ASCII, original path otherwise |
| `blur` | 1.4× | 7.8× | |

Three were correct but slower in CPython (`moving_average` 0.71×, `matmul` 0.92×, `cooccurrence`
0.96×): what helped natively was unboxed loops. The model declined the other three
(`bigram_counts`, `histogram`, `run_length`) as compilation-only, matching §4.2, where literal
translation won them. **Algorithmic findings transfer; compilation gains do not.** The native
version stays 3.6–14× ahead even where the idea transfers.

`--apply --min-speedup 1.25` wrote the 7 into a git copy of the workloads (5 files). All six programs
print identical output. One run each, user CPU: `primes` 1.29 → 0.01 s, `inversions` 1.22 → 0.02 s,
`strings` 0.76 → 0.07 s, `lists` 0.79 → 0.50 s. `nested_loops` 0.48 → 0.52 s: `blur` passed
at exactly 1.25× per call, which does not show up in the program. `--apply` edits only project
files tracked by git with no uncommitted changes, and only functions whose hash still matches what
was validated. Helpers the model copied unchanged from the module are dropped, not duplicated.
Two caveats: `unique_in_order` was checked on a single recorded input (plus 6 edge values and 300
generated ones), and this is testing, not proof.

**On a real project** (hf-docsearch's pure-Python embedder, 19,300 docs sections;
[docs/demo-hf-docsearch.md](docs/demo-hf-docsearch.md)): `rit optimize` made `_words` (the
tokenizer's text splitting, with three helpers) native in Cython at 9.0×, and the run went from
33.7 s to 27.3 s. `rit suggest` then found a 2.9× plain-Python version: classify each *distinct*
character once and let `str.translate` do the per-character work. Applied, plain Python takes
28.1 s, about 90% of the native gain. The vectors of all 19,300 sections are byte-identical, the
project's 24 tests pass, and old and new `_words` agree on every section and on 15 adversarial
Unicode strings. After the rewrite, compiling `_words` is no longer worth it. The remaining 88%
of profiled Python time is `Model.embed`, out of reach of both: its receiver holds a 30 MB table,
over the 2 MiB recording limit, so no call can be recorded to validate against, and `rit suggest`
skips methods.

That run found three gaps, all fixed. `rit suggest` covered only Rust entries, so it skipped the
Cython unit that won; it now checks Cython function units over plain data in their real module,
so relative imports and module helpers resolve. The purity checker treated `words, cur = [], []`
as an unknown binding and rejected `_words` for mutating `words`; tuple assignments of fresh
containers are now fresh. And the upstream table listed stdlib functions at 0.000 s; rows below
1% of the profiled Python time are dropped.

Building it found a privacy leak in `rit optimize`: edge-value inputs replace one argument of a
recorded input and keep the others, and failure feedback hid only `recorded` origins. A repair
prompt to a remote model could therefore carry recorded values without `--share-inputs`. Edge-value
failures are now described without their arguments.

### 4.14 A GPU-bound program: TRL fine-tuning, and what cProfile gets wrong with threads

TRL's `SFTTrainer` on Qwen2.5-0.5B and `trl-lib/Capybara`, 30 steps on Apple MPS (2026-12-19):
1,361 s and 1,987 s of wall time for 26 s and 6 s of user CPU (the first run also tokenises
the dataset). Python is about 0.3% of a cached run, so RiT has nothing to remove, and
`rit suggest` has nothing to review: the script defines no function. It now runs without a
provider when no review needs a model.

The profile was still misleading, for a reason that applies well beyond this program. In
Python 3.12+, cProfile's monitoring callbacks fire on every thread but keep a single call
stack. When other threads run Python, times are mixed across threads. A two-thread test makes
it visible: a pure-Python loop on the main thread showed 0.06 s of self time alone, and 0.001 s
next to a thread sleeping in a loop, whose `sleep` absorbed the rest. In TRL, gradient
checkpointing's `unpack_hook` runs on PyTorch's autograd thread and showed 7–10 s of "self
time" (26% of profiled Python). The recorder now notes the thread of each observed call:
functions seen off the profiled thread are rejected with that reason, and the report warns
when other threads ran Python. Seven did here. What it cannot do is correct the main thread's
own rows. transformers' model-loading `__init__` (7 s of self time over 9 calls) overlaps the
loader pool's threads and stays as reported, under that warning.

Measured and dropped: a sampler for native work reached through operators (`a @ b`, tensor
slots), which cProfile charges to the calling function. A sampling *thread* corrupts cProfile
for the reason above. A `SIGALRM` timer handled in the profiled thread worked on
single-threaded numpy code: it moved 0.27 of 0.28 s of a matmul loop out of Python self time,
and left a pure-Python loop untouched over 8 runs. On TRL it moved 0.38 s, explained neither
large row, and corrupted lock waits: `Event.wait` showed 2.7 s of self time against 0 s
inclusive, because the signal interrupts lock waits and runs Python inside them. That doesn't pay for a signal handler in every profiled
program.

Profiling also crashed `rit report`: dill's `Pickler` class body has `save.__doc__ = ...`,
which was read as rebinding `save()`. Attribute and subscript targets now bind no name.

### 4.15 SIMD, library kernels and Metal on the numeric benchmarks

Measured on Apple Silicon, 2026-12-20; details, both runs' raw rows and the reproduction steps are in
[`benchmarks/kernels/`](benchmarks/kernels/README.md). Six benchmark functions, each as RiT's Rust
(lists in and out), the same loop on numpy buffers, explicit NEON, numpy (Accelerate), and MLX Metal
kernels; exactness checked with `==` against Python.

- **Conversion dominates O(n) functions.** List ↔ native conversion is 83–94% of RiT's time on
  `moving_average`, `blur` and `histogram`. Building a 2M-element result list alone costs 24 ms
  against 2.8 ms of compute. Keeping `blur`'s grid native across its 25 calls is 16× faster than
  converting every call.
- **Explicit SIMD adds little over LLVM's auto-vectorization.** NEON on `i64` matched the scalar loop.
  Narrowing to `i32` under a range guard doubled the lanes and halved the time.
- **Bit-exact SIMD works across outputs, not within a reduction.** BLAS `matmul` (rel. error 1e-16),
  `cumsum` and `convolve` all fail `==`. Two apparent exact matches (`convolve`, an `f32` GPU histogram)
  failed on random data.
- **Metal wins only for large integer data-parallel work:** 5.5× over the best CPU code on
  `count_inversions` at n = 30,000, 4.8× over trial division on `count_primes` at 3M, exact in both.
  Launch plus sync costs about 0.5 ms, and Apple GPUs have no `f64`, so float kernels never match
  Python. An algorithm change beat the GPU wherever one existed (the sieve by 4.6×).

Consequence: zero-copy numpy input is the prerequisite for any of these gains reaching a user, then
range-guarded integer narrowing; GPU kernels only as an opt-in strategy for integer data-parallel
functions above a size threshold.

### 4.16 Kernels for the model itself: Qwen2.5-0.5B on Apple's GPU

Can the same idea apply to the model's own layers? Measured on an Apple M5 with PyTorch 2.15 on MPS and
`Qwen/Qwen2.5-0.5B` in bfloat16; scripts and results in
[`benchmarks/model_kernels/`](benchmarks/model_kernels/README.md). transformers already marks `RMSNorm`
and rotary layers as replaceable by Hub kernels, but its 5.27.1 mapping has no Mac entries, and
`torch.mps.compile_shader` can load a hand-written Metal kernel into PyTorch.

- **Batch-1 decoding is bound by reading the weights:** 9.8 ms per token against an 8.7 ms floor
  (988 MB at the measured 114 GB/s). Replacing RMSNorm, rotary and SiLU×up all at once by
  one-operation stand-ins saves only 6.4%; a real Metal RMSNorm saved 2–4%, near noise.
- **Prefill is where kernels pay:** a hand-written Metal RMSNorm cut prefill by 18–21% (2,048 tokens:
  185 → 151 ms), more than `torch.compile` of the whole model (156 ms, after a 6.2 s first call).
- **Equivalence is within tolerance, not exact:** 99.999% of the kernel's outputs equal eager's bit for
  bit, the rest differ by one bfloat16 step, and one of four prompts picks a different greedy token at
  position 11. A model-kernel validator needs tolerances and recorded references (integration test
  expectations, MIC contracts), not RiT's exact equality.

### 4.17 Picking the best combination: ROUGE-L's LCS

Details in [`benchmarks/kernels/README.md`](benchmarks/kernels/README.md#rouge-ls-lcs-function-boundary-algorithm-and-simd-lcs_benchpy).
On the 2,000 first CNN/DailyMail test documents, every variant exact against `rouge_score`:

- **Algorithm by input size.** Bit-parallel LCS (64 table cells per word operation) gains 1.5× over
  the DP on the real, short pairs (median 37 tokens) for the length, loses for `lcs_ind`, and wins by
  7–73× from 256 to 4,096 tokens (6–57× for `lcs_ind`). On short pairs, interning the token strings is the cost.
- **SIMD adds nothing**: two pairs per NEON vector, or one batch call, left the time unchanged.
- **The function boundary matters**: RiT's `_lcs_table` returns the whole table, which nearly doubles
  the time (26.3 vs 14.7 ms on real pairs; 182 vs 28 ms at 4,096 tokens), because the caller
  that only needs the last cell (`_score_lcs`) builds a namedtuple and is not eligible for Rust.
- **The bottleneck moves**: end to end, RiT already went from 692 to 197 ms; the best combination
  reaches 186 ms. Tokenization regexes are now about 66% of what is left.

What "RiT picks the best combination" would take, from §4.15–§4.17:

1. **Select per input size, not once per function.** Record the distribution of input sizes, benchmark
   each validated candidate per size bucket, and install a dispatcher that chooses by size, as the
   guards already choose by type. Here: DP below about 64 tokens, bit-parallel above.
2. **Offer the model a menu of techniques in the `optimized` prompt**: bit-parallel and word-level
   tricks, range-guarded integer narrowing (§4.15), layouts that keep each SIMD lane on its own
   output, and an explicit "keep Python's evaluation order for floats".
3. **Specialize at the call site** when a caller uses only part of a hot function's result
   (`_lcs_table(...)[-1][-1]`), or let Cython take the caller (`_score_lcs`) whole.
4. **Re-profile after installing**, so the next hotspot (here the tokenizer) gets its turn, and stop
   when the remaining Python share is too small to pay for synthesis.
5. **Leave GPU kernels and cross-call batching out of the default search.** They paid off only for
   large integer data-parallel work (§4.15) and model prefill (§4.16), and batching changes the
   caller.

**Items 1 and 2 are built** (`rust_in_time/tiers.py`, the `TECHNIQUES` menu in `transpiler.py`).
After each candidate validates on its own, RiT times all of them side by side, in the sandbox, on up to
24 recorded inputs spread over the observed sizes and on scaled-up copies of the largest ones (every
sequence argument repeated 4× and 16×; candidates that disagree on any of them never become tiers).
It keeps two tiers when a split saves at least 5% on the recorded inputs, or when another candidate is
at least 1.5× faster on every scaled input; otherwise the single best. At run time the outer
dispatcher declines inputs above the threshold before converting them (`set_max_size`, in both the Rust
and the Cython dispatcher), so the call falls through to the inner tier natively.

- **Hand-written candidates** (table DP and bit-parallel, `tests/manual/lcs_length.*.rs`): RiT finds
  the crossover by itself at 36 tokens and keeps both tiers: 20% faster on the recorded inputs than the
  best single candidate, and 17× faster than the DP at 1,024 tokens.
- **Claude on ROUGE-L** (`--only _lcs_table,lcs_ind`, $0.28, 122 s): with the menu, both `optimized`
  candidates interned tokens to `u32` and used flat buffers, but neither went bit-parallel: the input
  profile shows 12–140 tokens, and `_lcs_table` must return the whole table, which bit-parallel does not
  produce. No tiers formed, correctly: in `lcs_ind`, `optimized` is fastest at every recorded and
  scaled size (28.7 µs total vs 36.1 Cython and 56.9 literal; 2.0–2.8× on scaled inputs); in
  `_lcs_table`, `optimized` and `literal` are within 1% on recorded inputs and `optimized` is not 1.5×
  faster on every scaled input (1.1–4.0×). Active: `lcs_ind` optimized 16.8×, `_lcs_table` literal
  10.2×, as before. The tiers pay off where candidates really differ by size, which on this workload
  needs item 3 (a length-only call site), not a better prompt.

**Item 3 is built too** (`rust_in_time/projections.py`). For every profiled module-level function,
RiT looks for callers that read only a constant-index part of its result, either `f(a, b)[i][j]` or
`x = f(a, b)` immediately followed by `y = x[i][j]` with `x` used nowhere else. Each such projection
becomes a synthetic function, `def f__rit_at_m1_m1(a, b): return f(a, b)[-1][-1]`, with its own
profile row (`f`'s recorded inputs, the projected return type, the share of calls from those callers),
and goes through the normal pipeline. At import, the hook adds the function, installs its native and
rewrites each call site to `f__rit_at_m1_m1(a, b) if f is <f at install> else f(a, b)[-1][-1]`.

On ROUGE-L (`--only _lcs_table,lcs_ind`, which requests the projection too; $0.31 for all three,
170 s), Claude wrote a **bit-parallel LCS on its own** for `_lcs_table__rit_at_m1_m1`, with a
single-word fast path: 29.7× against Python, where the table function reaches 9.7×. It is the fastest
candidate at every size (28.1 µs on the recorded inputs against 30.0 Cython and 33.1 literal; 4.6–14.6×
faster than literal on the scaled ones), so one tier is kept. All 2,000 `_score_lcs` calls run native
and the scores are identical. End to end the gain is small, as §4.17 predicted: median of 5 interleaved
runs, 1.258 s Python, 0.761 s RiT before, **0.737 s** with the projection; tokenization dominates what
is left.

Building this exposed one bug in the size tiers: shadow execution compared a tier against its fallback,
which in a tier chain is the next native tier, not Python. Dispatchers now take a `set_reference`
(the original function) used for shadow checks.

**The technique menu changes nothing on the numeric benchmarks.** Re-optimizing the seven pure-Python
workloads with Claude (`--strategies literal,optimized`, as recorded in `results/pure_python.json`;
about $1.2): all 13 functions validated again, and the geometric mean of the best per-function
speedup goes from 96.7× to 97.0× (`optimized`: 96.4× to 96.7×), within run-to-run noise; every
function stays within ±10% except `count_primes` (3,909× → 3,606×) and `unique_in_order`
(1,702× → 1,528×), both already algorithm changes, and `matmul`'s *literal* candidate
(24× → 117×), which does not see the menu: this time the model kept Python's summation order per
output but looped i-k-j over slices, which the compiler vectorizes. The `optimized` candidates already
replaced the algorithm where one existed (sieve, merge-sort counting, hash lookups), and the remaining
ones are bound by converting the arguments (§4.15). The menu's value showed on ROUGE-L, where a
length-only function made a bit-parallel algorithm applicable.

**Item 4 is built** as `rit tune app.py [args]`. Each round profiles the program in a fresh interpreter
with every cached native installed, then optimises; it stops when a round synthesises nothing new, or
after `RIT_TUNE_ROUNDS` (default 3). Two details mattered:

- **Functions that are already cached no longer use up `--max-candidates`.** Before, a cached function
  ranked first took a slot and was then skipped, so the next hotspot could wait forever.
- **A new native's first load distorts the next profile.** On macOS, the first `dlopen` of a newly
  written extension took 3.1 s (a signature check) against a 0.03 s run. That cost landed in the next
  profile as native time and pushed every remaining function under the cost model's share floor. `tune`
  now loads each cached native once in a throwaway interpreter before profiling.

On a two-hotspot test (`tests/data/two_hot.py`, `--max-candidates 1`), round 1 optimises
`collatz_steps`, round 2 `digit_sum`, and round 3 finds nothing and stops. **On ROUGE-L, starting from
the three LCS natives, it stops after one round** at no synthesis cost. With the natives installed,
45% of the profiled time is Python, but no function left is eligible for any backend:
- `_create_ngrams` (137 ms inclusive) counts n-grams in a `collections.Counter` fed by a generator.
- `tokenize` (176 ms inclusive) calls compiled regular expressions held in module globals and takes a
  `None` stemmer.
- The rest is start-up: importing modules, loading the dataset, compiling regular expressions.

The next gain on this workload therefore needed RiT to accept more code, not more rounds. The regular
expressions turned out not to be the blocker: the Cython check already accepts calls on compiled
patterns held in module globals. Two narrower gaps were:

- **`collections.Counter()` wasn't recognised as a new object.** The bare `Counter()` was, but the
  same constructor reached through the module name wasn't, so mutating the result counted as possible
  aliasing. Constructors from `collections` now count as new objects either way.
- **`tokenize` was blocked by a branch that never runs.** Every recorded call passes `stemmer=None`,
  but `stemmer.stem()` inside `if stemmer:` was still checked. Cython signatures now keep `None` as a
  type, the dispatcher's guard requires `is None` (a call with a real stemmer falls back to Python),
  and the check skips the branches this makes dead: `if p:`, `if p is not None:` and their negations.
  Validation needed one fix to go with it, a Hypothesis input generator for `None`.

With both, Claude wrote Cython for the two functions (`--only _create_ngrams,tokenize`, which the
cost model declines at 2,000 documents; $0.07 in total):
- **`_create_ngrams`: 3.66×.**
- **`tokenize`: 11.4×.** It replaced the three regex passes (substitute, split, filter) with one scan
  over the lowercased text that cuts it into runs of `[a-z0-9]`. That's equivalent, since the original
  only ever keeps tokens made of those characters. All 440 checks passed, Unicode included.

End to end, with identical scores and every call of the five functions native, median of 5
interleaved runs: **1.435 s in Python, 0.845 s with the three LCS natives, 0.677 s with all five**
(2.1× against 1.7×).

### 4.18 Libraries RiT was not developed against (`benchmarks/unseen/`)

Everything up to §4.17 was measured on code we had looked at. To check whether `rit tune` finds work on
its own, we ran it with Claude, without `--only`, on four new libraries (textdistance, networkx,
sqlparse and the standard library's difflib; 1.4–3.9 s each in plain Python).

**Before (rit 5e679d0): nothing.** No hot function was eligible in any of the four, so nothing was
sent to the model. Library code is classes holding state, and the blockers were specific:

| workload | top hotspot | blocker |
|---|---|---|
| textdistance | `DamerauLevenshtein._pure_python_restricted` (1.5 s of 4.6 s) | calls `self.test_func`, a function stored on the object; `Base._ident` uses `*args` |
| networkx | `_single_source_shortest_path_basic` (1.3 s of 2.7 s) | `dict.fromkeys(...)` not known to build a new dict, so writes to it looked like writes to shared data |
| difflib | `SequenceMatcher.find_longest_match` (1.9 s of 3.4 s) | builds a `Match` namedtuple |
| sqlparse | `get_tokens` (1.1 s) | a generator; most methods use `self` as a value |

**Changes.** Each was found by this run:

1. **`setuptools` is a dependency.** Without it, Cython cannot build on Python 3.12 and later, so
   on a fresh install every Cython candidate failed, reported as "no correct Cython implementation".
2. **Cython purity accepts `dict.fromkeys(...)` as a new dict**, and calls to a module-level class
   made by `collections.namedtuple` and not subclassed (the profiler now records such globals as
   `namedtuple`).
3. **Validation accepts a change to an argument that a second call does not repeat**, if the
   candidate leaves exactly the same state. networkx's `Graph.adj` is a `functools.cached_property`:
   the first call stores it on the graph, which the validator read as the original mutating its
   argument. Re-running such a call after a fallback is harmless; a change that grows with each
   call is still rejected.
4. **The cost model uses measured synthesis costs for Cython units too.** The Cython path always
   assumed 85 s per attempt, while the Rust path used the provider's measured median. Across 37
   measured Claude runs an attempt costs a median of 19–24 s (90% under ~50 s), so the default
   before any measurement is now 45 s (30 s synthesis, 15 s build and validation). Before this,
   difflib's `find_longest_match`, estimated to save 1.6 s of a 5 s run, was declined.

**After (fresh `RIT_HOME`, `rit tune` without `--only`):**

| workload | Python | RiT | end to end | natives (per-call speedup) | cost |
|---|---|---|---|---|---|
| difflib | 1.802 s | 0.822 s | **2.19×** | `SequenceMatcher.find_longest_match`, Cython method (9.04×) | $0.20, 53 s |
| networkx | 1.350 s | 1.008 s | **1.34×** | `_single_source_shortest_path_basic`, Cython (1.57×) | $0.03, 26 s |
| sqlparse | 3.859 s | 3.896 s | 0.99× | `imt`, Cython (1.34×), but 55% of calls fail the type guard | $0.04 |
| textdistance | 2.107 s | 2.094 s | 1.01× | none eligible | $0 |

Median of 5 interleaved runs; every output identical to Python's.

**What this says.** RiT now finds work on its own in two of four unseen libraries, and difflib's
gain applies to every program that diffs with the standard library. The other two show the next
limits:

- **One signature per function.** sqlparse's `imt` is called with four different combinations of
  `None` and objects. The native serves one; the rest fall back, and the dispatch overhead cancels
  the gain. A second native for the next most frequent signature was rejected at 1.10×.
- **Callables stored on `self`, and `*args`.** textdistance's algorithms are configured by
  functions held on the instance (`self.test_func`) and reach their core through `*args` wrappers.
  Supporting either means guarding on the identity of the stored function, a larger change.
- **Generators** stay out (sqlparse's lexer), as found for NLTK in §4.12.

**Second pass: several signatures, and functions stored on `self`.** Four more changes:

5. **One native for several signatures.** When a function was called with several signatures, the
   Cython analysis first tries one signature with `Any` wherever they differ, and keeps it if the
   function stays pure with every branch live; otherwise the most frequent signature, as before.
   sqlparse's `imt` then ran natively on 79–100% of its calls instead of 45% (a position that was
   `None` in every recorded signature keeps its `None` guard).
6. **Functions stored on `self`.** The profiler records which function an instance attribute
   holds. If one function was there on at least 80% of calls, is a module-level function or a
   staticmethod, and calls nothing but builtins, it is analysed with the method (its `*args` are
   an immutable tuple), shown to the model, and recorded with its source hash. The dispatcher
   checks at each call that `self.__dict__` still holds that very function; any other value takes
   the original path (checked with a case-insensitive `test_func`: identical results). At install,
   RiT resolves the function again and refuses the native if its source changed.
7. **A module constant recorded as `None` kills its branches**, like a `None` argument:
   textdistance's `if numpy:` after a failed `import numpy`. Constants may also be bound more than
   once at module level (the `try`/`except ImportError` pattern), since their final value is
   snapshotted and re-checked at install.
8. **A bare annotation (`cur: Any`) is not a binding**, and bindings in dead branches do not count,
   when deciding whether a local holds an object the function created itself.

The first run after these changes found that the cache index read at install time did not carry the
stored-function records: every call failed the identity check and ran in Python (safe, but no gain).
Fixed before the measurements below.

Fresh `RIT_HOME`, `rit tune` without `--only`, then median of 5 interleaved runs:

| workload | Python | RiT | end to end | natives (per-call speedup) | cost |
|---|---|---|---|---|---|
| textdistance | 1.959 s | 0.362 s | **5.41×** | `DamerauLevenshtein._pure_python_restricted` (34.8×), `Levenshtein._cycled` (28.6×) | $0.15 |
| difflib | 1.667 s | 0.917 s | **1.82×** | `SequenceMatcher.find_longest_match` (3.86×) | $0.18 |
| networkx | 1.252 s | 0.833 s | **1.50×** | `_single_source_shortest_path_basic` (2.21×) | $0.11 |
| sqlparse | 3.526 s | 3.521 s | 1.00× | `imt` (1.34×), 79% of calls native | $0.03 |

Every output identical; $0.47 in model calls for the four, each converging after one round. The
per-call speedups vary between runs with what the model writes (`find_longest_match` was 9.04× in
the first pass, 3.86× here). sqlparse shows the remaining limit: its time is spread over dozens of
small methods that use `self` as a value or are generators, so one 1.34× function moves nothing.

**Replaying the earlier benchmarks.** Profiling every earlier workload found hot functions with more
than one signature in only two: ROUGE with stemming (`PorterStemmer._apply_rule_list`, three
signatures, but it runs inside `PorterStemmer.stem`, compiled as one unit) and datatrove (`get_list`
and warcio's record parsing, not selected). The seven pure-Python workloads and the hf-docsearch
demo have none, so the merged signatures change nothing there. We replayed the two with `rit tune`,
a fresh `RIT_HOME` and `RIT_FUTURE_RUNS=1000` (the benchmark protocol):

| workload | Python | RiT | end to end | natives | cost |
|---|---|---|---|---|---|
| ROUGE-L of Lead-3 on CNN/DM, Porter stemming (11,490 articles) | 15.73 s | 5.45 s | **2.89×** | `_lcs_table` Rust (9.9×), `lcs_ind` Rust (18.4×), Cython `PorterStemmer.stem` (9.2×), `_union_lcs` (17.3×), `_create_ngrams` (3.5×); round 2: `lead3` (25.0×) | $0.68 |
| datatrove FineWeb-style pipeline (local WARC sample) | 49.01 s | 45.31 s | **1.08×** | `word_shape` Rust (3.3×, 28% of calls declined), Cython `like_num` (3.95×), `find_all_duplicate` (1.81×) | $0.22 |

Median of 3 interleaved runs, identical output (ROUGE scores; datatrove output hash). ROUGE was
2.8× in §4.10 (20.5 s → 7.2 s on an older Python build); `rit tune` now also finds `_union_lcs`,
`_create_ngrams` and, once those are native, the caller `lead3`. datatrove had no native before
(§4.11): the measured synthesis cost now lets three of its spaCy and Gopher helpers through; its main
blockers (`self.tokenizer()`, `self.tldextractor()`) are objects stored on `self`, not functions.

The datatrove run also showed a `rit tune` bug: `parse_list`, skipped because its recorded inputs
cannot be pickled, counted as a new rejection in every round, so tune never converged and profiled
the 13-minute pipeline twice more for nothing. A skipped unit no longer counts.

**Two remaining gaps, examined.**

- **Functions of the `__main__` script had no module globals recorded**, so any that read a module
  constant was rejected. The script ran in a module object dropped when it finished, and its
  functions were freed before the profiler looked for them. RiT now keeps the namespace (and
  `runpy`'s copy for `-m` targets) until the profile is written. Fixed.
- **Objects stored on `self`** (datatrove's last blockers) stay out, on purpose. spaCy's
  `Language.make_doc` is a length check around `self.tokenizer(text)`, a Cython extension type
  that adds to the shared vocabulary; the 4.1 s cProfile charges to `make_doc` is most likely the
  tokenizer itself, since calls through an extension type's `tp_call` are not profiled separately.
  datatrove's URL filter calls `self.tldextractor(url)`, whose first call loads the public-suffix
  list from a file cache or over HTTP and memoizes it on the object. Supporting either needs a proof
  that the call has no side effects (the native code may run it twice), which both fail, and the
  time is inside the callee, so compiling the caller around an opaque call would gain nothing.

### 4.19 Improvements to propose upstream (`rit suggest --upstream`)

**Question.** RiT's natives for the unseen libraries (§4.18) run 1.5×–35× faster than the library code.
Is part of that an idea a maintainer could take back into the library's own Python?

**What was missing.** `rit suggest` sent no third-party function to the model, and it skipped methods
and functions taking objects. Every function RiT compiled in these libraries is one or the other
(`Levenshtein._cycled`, `DamerauLevenshtein._pure_python_restricted`,
`SequenceMatcher.find_longest_match` are methods; networkx's `_single_source_shortest_path_basic`
takes a graph), so nothing could be reviewed. The checker now:

- calls a method's suggestion, a plain function taking `self`, with the recorded instance;
- compares arguments and results by pickled state when `==` is not enough (objects compare by identity);
- generates the plain-data arguments with Hypothesis and draws the objects from the recorded ones.

`--upstream` reviews library functions and reports them in their own section, as diffs against the
installed file, never applied. `--apply` still writes only top-level functions of the project.

**Run.** The §4.18 cache, `rit suggest --upstream --provider claude`, $0.38 for four functions.

| function | verdict | plain-Python speedup on recorded inputs | RiT's native |
|---|---|---|---|
| textdistance `Levenshtein._cycled` | improved | 5.4× (3.1×–7.3× per input) | 28.6× |
| textdistance `DamerauLevenshtein._pure_python_restricted` | improved | 2.8× (2.4×–2.9×) | 34.8× |
| networkx `_single_source_shortest_path_basic` | improved | 1.6× (1.5×–1.8×) | 2.2× |
| difflib `SequenceMatcher.find_longest_match` | only compilation helps | | 3.9× |

**Each library's own tests**, with the suggestions spliced into a copy of the library:

- **textdistance 4.6.3:** 418 passed and 12 failed; unpatched, 417 and 13. Every failure is in
  `test_external.py`, which cannot import today's releases of the libraries it compares against.
  Coverage shows the suite runs both new fast paths; `_cycled`'s general path (inputs other than two
  `str`, or a custom `test_func`) is not run by any test.
- **networkx 3.7:** the full suite gives 8,064 passed, 355 skipped and 741 xfailed, patched and unpatched.

**End to end, plain CPython, no RiT** (median of 3, identical output):

| workload | original | with the suggestions | RiT's natives (§4.18) |
|---|---|---|---|
| `td.py` (textdistance) | 1.93 s | 0.81 s (**2.38×**) | 5.41× |
| `nxw.py` (networkx) | 1.15 s | 0.93 s (**1.24×**) | 1.50× |

**What the changes are.**

- `_cycled`: for two `str` with the default test function, it trims the common prefix and suffix and
  runs Myers/Hyyrö bit-parallel Levenshtein on Python integers: O(n) big-int steps instead of O(m·n)
  interpreted cells. The default test function builds a set on every call, which made the original slow.
- `_pure_python_restricted`: three rolling list rows instead of a dict keyed by `(i, j)` tuples, plus `==`
  for single characters. Memory goes from O(m·n) to O(n).
- networkx: for the four core graph classes, BFS over the raw `_adj` dicts, one `dict.get` per edge,
  and the stack doubling as the queue. Same O(V+E).

**Independent confirmation.** textdistance PR #122 (opened 2026-11-25 by someone else, unreviewed)
rewrites the same two methods: the same rolling rows for `_pure_python_restricted`, which it measures at
about 7.5×, and reused rows for `_cycled` (about 1.34×). RiT's version of `_cycled` goes further,
with the bit-parallel algorithm. The two were not run side by side here.

**Not ready to send as they are.** RiT checks behaviour, not what a reviewer wants to see:

- The suggestions drop the type annotations and docstrings.
- `_cycled` recognises the default test function by its `__qualname__` string and deletes the numpy
  branch, because numpy was not installed when the inputs were recorded. The result is the same
  (it returns `int(...)` either way), but it removes a code path silently.
- The networkx change reads the private `_adj`, which networkx's own code does, but a reviewer will ask.

So `--upstream` finds where a library can be faster and proves a candidate on real inputs and on the
library's tests, but a person still writes the patch. The networkx change was reworked that way
(variants measured: most of the gain is iterating `G._adj`, which 18 networkx modules already do, so the
type check was dropped) and proposed as [networkx#9154](https://github.com/networkx/networkx/pull/9154):
13 lines changed, 1.18×–1.28× on the graphs of networkx's own betweenness asv benchmark and 1.25× on
Girvan-Newman, exact same results, full suite unchanged. It complements networkx#8000, which cuts the
number of BFS runs in Girvan-Newman. Next steps: ask the model to keep the signature,
annotations and docstring, and record inputs with optional dependencies installed.

## 5. Runtime interception: options evaluated

| mechanism | can substitute? | covers existing references? | per-call cost | verdict |
|---|---|---|---|---|
| monkey-patch module attribute after import | yes | no: misses `from m import f` taken earlier, registries, default args, closures | none | insufficient alone |
| **import-time AST wiring** (implemented) | yes | yes for everything bound after the `def` (the rebinding happens before any other module code runs) | none beyond native dispatch | used; needs source, misses modules imported before RiT starts |
| replace `f.__code__` with a trampoline calling the native | yes | yes, even references captured before RiT (function identity preserved) | one Python frame per call (+15 ns, §4.4) | promising complement for already-imported modules; not implemented |
| `sys.monitoring` (PEP 669) | no: callbacks observe, they cannot return a value instead of the call | — | — | used for type/input recording only (with per-location `DISABLE`) |
| PEP 523 frame-evaluation hook | yes (any frame) | yes | C hook on every frame evaluation | rejected: single global hook owned by TorchDynamo; RiT must coexist with it |
| bytecode instrumentation | yes | like AST wiring | none | no advantage over AST wiring |

## Trust model

Generated Rust is untrusted. Layers, in order:

1. **Fixed scaffold**: the model writes only `generated.rs`; manifest, bindings, guards and
   conversion are RiT's (`rust/rit_runtime`). Dependency allowlist: pyo3, indexmap. No build
   scripts; offline builds against a lockfile resolved from a trusted seed crate.
2. **Static capability scan** (regex-based, a heuristic): rejects `unsafe`,
   `std::`/`core::{fs,net,process,env,os,ptr,thread,io,ffi,arch,alloc,panic}` (including inside
   grouped `use` trees), renamed crate roots, `extern`, file-including macros (`include_str!`...),
   printing, `static mut`, module declarations, foreign crates, crate-level attributes.
   *Correction (2026-12-13)*: until this date, grouped imports (`use std::{fs, process};`) and
   `core::ptr` passed the scan. That was found while writing the blog post and fixed, with
   regression tests. None of the 38 Rust files Claude generated in these experiments used
   such imports (all 38 pass the fixed scan). A regex scan is not a security boundary; a
   real one would check the compiled crate's dependencies and symbols, or run the native
   out of process.
3. **Sandboxed build and validation** (macOS `sandbox-exec`; Linux `bwrap`/`unshare`): no network,
   writes only to the work directory, no reads of `$HOME` content except toolchain and
   interpreter paths; validator RSS limited by the parent (macOS ignores `RLIMIT_AS`).
4. **Provenance**: SHA-256 of generated source and of the `.so`, verified before every load.
5. **Runtime**: guards, panic containment, shadow execution, deopt.

What this does **not** give: once loaded, the extension runs with the application's privileges.
A generation that passes the scan (std-only, no `unsafe`) can still burn CPU, allocate memory,
or behave differently on inputs validation never saw (e.g. a planted `if n == 77777`, see
`tests/data/shadow.py`). Rust's memory safety does not imply semantic correctness. Remote
synthesis requires explicit consent (`--allow-remote`); recorded input *values* are never sent
unless `--share-inputs` is given (aggregate size/range statistics are).

## 6. Hypotheses: verdicts

| id | verdict | evidence |
|---|---|---|
| H1 discovery | **supported** | 13 hotspots in 6 pure-Python programs and 1 inside Transformers, found with no hints; no false positives in tensor code; subsumed helpers (`is_prime`, `normalize`) handled by bundling |
| H2 optimized > literal | **supported** | 3.45× geomean on top of literal; > 10 % better on 7/13; literal kept when better (2 cases). No extra validation failures for optimized candidates once RiT's own bugs were fixed |
| H3 beats mypyc | **supported, with caveats** | literal Rust > mypyc on 12/13 (6.5× geomean). Numba/Cython untested. mypyc needs no LLM and takes about 1 s per function |
| H4 runtime info suffices | **partially supported** | no shadow mismatch, guard miss or fallback in any measured run; but runtime shadowing barely sampled expensive natives (§4.1), so the evidence is mostly pre-activation |
| H5 persistence amortizes | **supported for repeatedly run programs** | break-even 65–567 runs, $0.09–$0.25 per program. A program run a few times never pays back |
| H6 real ML speedups | **falsified for LLM decoding; supported for evaluation** | Transformers: 1 eligible function, import −57 ms, decode unchanged (the overhead is in tensor methods). ROUGE evaluation on CNN/DM: 2.48× end to end, identical scores, break-even 15 runs (§4.6) |
| H7 beyond torch.compile | **not supported (neutral)** | coexists with no graph breaks and identical tokens, but adds nothing measurable to compiled generation |
| H8 cheap guards | **supported** | +3 ns per call over Python, +13 ns on guard miss; conversion ≈2 ns/element is the real cost, and the speedup gate catches it |

## 7. Failed approaches and bugs found (kept on purpose)

* **Fixed shadow-first policy** (shadow the first 4 calls). Removed almost the whole speedup on
  programs that call an expensive hotspot 5 times. Replaced by cost-bounded shadowing, which in
  turn under-samples expensive natives (§8).
* **Memory limits via `setrlimit` inside the validator**: macOS refuses `RLIMIT_AS`/`RLIMIT_DATA`.
  An in-process watchdog thread could not fire while the GIL was held in a C loop. It was
  replaced by parent-side RSS polling of the sandboxed process (kill at the limit in 0.28 s).
* **Unbounded test generation.** Edge ints such as 2³¹ used as `[0] * bins` allocated 17 GB, and
  the N-version oracle drew `bins ≈ 10⁹` and made the *reference* native allocate gigabytes. The
  limit was then attributed to an unrelated input, because the oracle did not update the
  progress marker. All of this was fixed. Lesson: validators need resource bounds derived from
  observed sizes, not from types.
* **"0.00× speedup" rejections**: hotspots called once with huge arguments had no recorded
  sample under the size cap, so nothing could be benchmarked. Fixed by recording one large
  sample per function. Recording those samples then filled the disk (130 MB `samples.json`
  per profile, duplicated into every validation job), so samples are now written once per entry.
* **Scaffold bug charged to the model.** Dict-typed signatures failed to build because RiT's
  own `lib.rs` lacked an import. Six synthesis attempts ($0.31) were spent "repairing" code that
  was not broken. Scaffold errors are now detected and are not sent to the model.
* **Sequential benchmarking** of Transformers configurations produced a spurious 14–24 %
  regression (§4.3).
* **Overstated safeguards**, found while writing the blog post (2026-12-13): the
  shadow-execution test only passed because it forced shadowing on every call, and the static
  scan could be bypassed with grouped imports. Both are corrected above (§4.5, trust model).
* **Cost model vs tests**: the provider-aware cost model correctly declined tiny test functions,
  silently breaking tests that assumed selection. `--only` now overrides economics but never
  eligibility.

## 8. Open technical challenges

1. **Runtime verification of expensive, rarely-called natives.** Cost-bounded shadowing cannot
   check them without doubling their cost. Options: asynchronous shadow execution on a
   background interpreter (subinterpreters / free-threaded 3.13t), or logging a sample of
   real inputs for offline replay before the next run.
2. **Profiling overhead** (up to 6.4× with cProfile). Needs a sampling profiler, plus
   `sys.monitoring` type capture restricted to functions already found hot by sampling.
3. **Interception of already-imported code.** AST wiring needs the module to be imported after
   RiT starts and needs its source. A `__code__` trampoline (+15 ns/call) would cover
   references captured earlier.
4. **Methods and objects.** Every decode-time hotspot in Transformers is a method taking
   tensors. Supporting them means opaque-object arguments, attribute-access guards (Dynamo-style),
   and calls back into Python, at which point the native saves little.
5. **Resource semantics.** Validation checks values and exceptions, not memory/time envelopes;
   the agent picks dense tables of up to 32 MB.
6. **Supply chain.** The extension runs with full process privileges once loaded. The static
   scan plus sandboxed build plus hash pinning is defense in depth, not containment. Sharing
   artifacts across users (a registry) would need signatures, reproducible builds, and
   re-validation on the consumer's side.

## 9. Evidence of differentiation (to our knowledge, as of 2026-12-13)

Compared with the closest tools (fast-anything, Rust Anything; §1), RiT demonstrated:

* installation into an **unmodified** program *and an unmodified third-party library*
  (`transformers.utils.import_utils.fetch__all__`, 3,421 native calls), with no files edited;
* **per-call guards** with Python fallback, plus panic containment, shadow checks and persistent
  deoptimization, all exercised by tests;
* **strategy selection by measurement**, with an independently synthesized literal translation as
  an N-version oracle for algorithmic rewrites at sizes CPython cannot check in time;
* coexistence with `torch.compile(fullgraph=True)` through Dynamo polyfill registration;
* **cross-program reuse**: an optimization of library code found while profiling one program
  was used automatically by another program that was never profiled;
* a measured **cost model** (machine time and dollars per function, break-even in runs) that
  declines unprofitable work.

None of these is individually novel in compilers (guards and deopt: HotSpot, PyPy, Dynamo;
N-version programming: 1970s fault tolerance). The combination applied to LLM-synthesized
natives is what we have not found elsewhere.

## 10. Recommended next experiments (by expected information gain)

1. ~~A workload where Python overhead is eligible~~ **done** (§4.6: ROUGE, 2.48×).
   ~~Rare-branch side effects as fallback points~~ **measured, not worth building** (§4.11:
   ~0.04 s of 16.9 s on datatrove; the blocking calls run on every call).
   ~~Generator helpers~~ **measured, not worth building** (§4.12: hand-written upper bound on
   NLTK BLEU saves 0.06–0.16 s).
   ~~Optimized-Python strategy~~ **built as `rit suggest`** (§4.13: 7 of 13 functions, 1.4×–1013×
   in plain CPython, `--apply` for project files).
   ~~Methods of simple classes~~ **measured, not worth building** (§4.7: the blocker is object
   state and callbacks, not the method form). Next in that direction: an **optimized-Python
   strategy** (algorithm and data-structure changes kept in Python, no type restrictions), and
   other metric code (BLEU in `sacrebleu`, exact-match/F1 in SQuAD-style evaluation, WER).
2. **Asynchronous shadow execution** for expensive natives, measuring detection latency of
   planted bugs vs overhead.
3. **Sampling profiler** for the first run; target ≤ 1.2× profiling overhead.
4. **Generalization stress test**: for each active native, 10⁶ fresh Hypothesis inputs from a
   different seed and distribution than validation used; report any mismatch.
5. **Numba and Cython baselines** (blocked here by disk space) to settle H3.
6. **Cross-program reuse at scale.** Reuse within one machine already works: a second
   program that was never profiled (`import transformers; from transformers import pipeline`)
   ran `fetch__all__` natively for all 3,412 calls, because the entry is keyed by the library
   file's content and path, not by the program. Next: measure the hit rate across many
   programs and library versions, as a first step toward a shared registry.
