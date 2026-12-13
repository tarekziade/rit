# Rust in Time (RiT): prior-art review

Access date for all URLs: **2026-12-12**. Star counts and dates come from the GitHub API on that day.

How it was checked: for the four lesser-known projects (fast-anything, Rust Anything, Rextio, Imre) and for `agentic-compiler`, I read the README, the file tree, and the key source files through `gh api`. The `agentic-compiler` sdist was downloaded from PyPI and read. For the established systems (PyPy, Numba, CPython, PyTorch, ...), I confirmed the repos and docs pages exist and describe them from their docs and well-known design. I did not do a fresh source audit of those. arXiv and DOI references were checked against the arXiv API and Crossref. **[unverified]** marks claims I could not check myself. Benchmark numbers that projects publish about themselves are quoted as *claims*. I did not reproduce them.

---

## 1. Closest prior art (direct competitors)

### 1.1 fast-anything: closest match to RiT
- **URL:** https://github.com/EL4CTEO/fast-anything (created 2026-11-21, ~7.3k stars, Rust, MIT/Apache-2.0), site https://fastanything.com
- **What it does (implemented, from source):** a Rust CLI with these subcommands: `scan`, `port`, `verify`, `enable`/`disable`, `check`, `bench`.
  - `scan` profiles the app (Python backend uses cProfile, see `src/python.rs`) and ranks functions by self time and "portability". The portability check is an AST analysis in `src/python/runner.py`. It rejects I/O, nondeterminism (`random`, `time`, ...), process state (`os.environ`, `sys.argv`) and interpreter-state changes, and it tags numpy/pandas/torch use.
  - `port` records up to 500 real calls of the chosen function by wrapping it at runtime. It then generates a one-function PyO3 crate and a `TASK.md`, and runs an external coding agent on it (`claude -p ...`, `codex exec ...`, or any stdin command; see `src/agent.rs`).
  - `verify` builds the crate and replays the recorded calls. It adds derived edge cases (NaN, ±inf, −0.0, empty, non-ASCII, bigger inputs) whose expected answers come from the original. Every 5th call is held out from the agent. Comparison is strict (floats rel 1e-9, `-0.0 != 0.0`, `3 != 3.0`, list ≠ tuple, dict key order checked).
  - `enable` **edits the user's source file**: it appends a marked shim block `f = _fast_anything_load() or f`. Fallback happens only at import time, on `ImportError` or when `FAST_ANYTHING_DISABLE=1`. There is **no per-call type guard and no per-call fallback**.
  - Staleness is tracked with a source hash (`src/state.rs`). `check` re-replays enabled ports in CI.
  - Supports ~15 host languages.
- **Advertised:** "Python fuzzy dedupe 4.91s → 42ms, 116×" and similar. These are self-reported. The README notes that the ports are multithreaded and that the agent "ports the outermost loop it can".
- **Relevance to RiT: already solved.** These parts exist already: profile → pick pure hotspot → LLM agent writes PyO3 Rust → differential replay on recorded real calls plus edge cases → benchmark → reversible swap. **Gaps RiT can address:** fast-anything is an offline developer workflow that modifies source files. It has no runtime guarded dispatch (types, shapes, aliasing), no transparent install into an unmodified process, and no cache keyed on code and environment that is reused across runs without editing code.

### 1.2 Rust Anything
- **URL:** https://github.com/erkamyaman/rust-anything (created 2026-11-16, ~16.3k stars, MIT), docs https://rustanything.ai
- **What it does (implemented):** a migration tool. `go` = profile → bridge the hottest function (PyO3 for Python, `src/codegen_py.rs`) → `record` (runs the original on generated and recorded inputs, can use `--from-tests` with pytest, `--pin-clock`) → hand to the user's coding agent → `diff`/`gate`. `gate` requires every case to match, plus fmt/clippy/cargo test/no-`unsafe`/stub checks and a check for recorded answers pasted into the port. `enable` "edits the original's files with one removable block". Other commands: `fuzz`, `shadow`, `bench`, and whole-app "front door" migration (`app record/wire/replay/lift`). The scope is broader: it aims at a full Rust rewrite.
- **Advertised:** Prettier 17,224/17,224 byte-identical, ESLint, ffmpeg libavutil. All of these are JS/C. The only Python entry listed as "Verified" is CPython's `colorsys` (2,400/2,400 cases) (`docs/STATUS.md`).
- **Relevance to RiT: already solved** for record/replay/fuzz-based validation and agent-driven PyO3 ports. Its goal is permanent migration, which is a different target from runtime substitution. Python is a minor target in its published evidence.

### 1.3 Rextio
- **URL:** https://github.com/rextio/rextio (created 2026-06-20, last push 2026-08-02, 9 stars, MIT), PyPI https://pypi.org/project/rextio/ (core 0.1.8)
- **What it does:** a deterministic **ahead-of-time** compiler. It lowers a conservative, typed subset of Python to Rust/PyO3 and generates import-compatible wrappers with Python fallback. Runtime modes are `REXTIO_NATIVE_MODE=auto|fallback|native`, and there is a per-function "boundary fallback threshold" that demotes a function to Python at runtime. Plugins lower specific library APIs (numpy → ndarray, networkx → petgraph, `torch` inference → tch-rs, pandas `Series.map`). **No LLM is used.** I found no LLM/agent code in the tree, apart from an `AGENTS.md` contributor file. The README says explicitly that it is "not … a JIT", and that there is no incremental build cache in 0.1.x.
- **Advertised:** "Core hybrid 57.7×", "PyTorch CPU deep MLP 1.017×" (self-reported, M4 Pro).
- **Relevance to RiT: reuse ideas.** Rextio has a careful written fallback/demotion policy (the mutable-aliasing exclusion, the boundary-crossing warning RXT073, fallback thresholds). It also gives evidence that Rust gains on PyTorch models are about 1× when the time is already spent in ATen.

### 1.4 Imre (Astral experiments)
- **URL:** https://github.com/astral-experiments/imre (created 2026-10-17, 186 stars, MIT/Apache-2.0), installer at labs.astral.sh
- **What it does:** an AOT compiler, written in Rust, for a restricted typed Python subset. It produces **standalone native executables**. It uses Ruff's parser and `ty` for types, a typed IR with range and borrow analysis, and **emits LLVM IR** linked with a Rust runtime (`docs/design.md`). It has **no interpreter fallback**: unsupported operations fail compilation. The README says the original code was "authored entirely by GPT-6 Astra in Codex". The LLM wrote the compiler. The compiler itself does not use an LLM.
- **Relevance to RiT: not a competitor.** It is a whole-program AOT compiler (Codon-like) with no runtime substitution and no fallback. Its differential test harness (it runs native programs at O0/O3 and compares them with CPython) is a reference point for testing.

### 1.5 "agentic-compiler": ambiguous name
- Several unrelated GitHub repos share the name. Searches found `adziusmaster/agentic-compiler`, `Lucineer/agentic-compiler` ("Markdown-to-runtime"), `code-philia/agentic-requirement-compiler`, and student repos, none of them about Python→native. The meaningful match is **PyPI `agentic-compiler` 0.1.0** (https://pypi.org/project/agentic-compiler/, repo https://github.com/SuperInstance/agentic-compiler, 1 star, uploaded 2026-05-27).
- **Advertised:** "Runtime-adaptive compilation for Python — auto-profile, auto-compile, hot-swap" to Numba/Rust/CUDA, with A/B validation and rollback.
- **Implemented (from the sdist, ~1.3k LOC):** sampling profiler, monkey-patch hot-swap, Numba compilation path, output comparison, rollback. **The Rust generator is a stub.** `codegen.py` returns `error="Procedural Rust generation v2 not yet implemented. Use manual Rust kernels."`. There is **no LLM code**.
- **Relevance to RiT:** it shows that the "in-process profile → compile → validate → hot-swap" idea has been *advertised* before, but this package does not implement it for Rust. If the user meant a different "agentic-compiler", **I could not identify it**.

### 1.6 Codeflash
- **URL:** https://github.com/codeflash-ai/codeflash (BSL-1.1, 254 stars)
- **What it does:** LLM-generated optimizations of **Python source** (algorithmic and library-level). Candidates are checked against existing tests, LLM-generated regression tests, replay tests from traced runs, and concolic tests, then benchmarked and delivered as **pull requests**. `codeflash optimize script.py` traces an end-to-end run. It uses a hosted LLM API key.
- **Relevance to RiT: already solved** for "LLM finds algorithmically better code, validated by generated tests and replay". The output is Python source and the delivery is an offline PR, not runtime substitution.

### 1.7 rustparity
- **URL:** https://github.com/CoshkaX/rustparity (created 2026-12-06, 1 star)
- **What it does:** a library and pytest plugin. It generates inputs from type hints, runs the Python reference and the PyO3 implementation side by side with ML-aware tolerances (numpy/torch/pandas/polars), shrinks failures, and times both.
- **Relevance to RiT: reuse candidate** (or a design reference) for the differential/property-based validation stage.

### 1.8 Searches for an exact RiT equivalent
I ran web and GitHub searches for: LLM + runtime profiling + Rust/PyO3 synthesis + transparent in-process substitution + persistent cache, "LLM JIT Python Rust", "self-optimizing python llm rust", "rust in time python". **None found a project that does all of these with transparent runtime installation and guarded per-call dispatch, without editing source.** fast-anything and Rust Anything match everything except the runtime/transparency and guard aspects. This is a negative search result and does not prove novelty.

---

## 2. Established Python acceleration systems

| System | URL | Mechanism (summary) | Relevance to RiT |
|---|---|---|---|
| **PyPy** | https://github.com/pypy/pypy, https://doc.pypy.org | RPython meta-tracing JIT: traces the interpreter loop executing hot user loops, optimizes the trace with guards, deoptimizes to the interpreter when guards fail. Meta-tracing paper: Bolz et al., "Tracing the meta-level", ICOOOLPS 2009, doi:10.1145/1565824.1565827. Alternative interpreter, so C-extension-heavy stacks (PyTorch) are a poor fit. | Already solved: generic hot-loop speedup with guards and deopt. RiT must not claim to beat a JIT on generic code. Guard and deopt concepts are worth reusing. |
| **Numba** | https://github.com/numba/numba (latest 0.68.1), https://numba.readthedocs.io/en/stable/user/jit.html | Decorator-driven LLVM JIT. The dispatcher compiles one specialization per runtime argument-type signature (lazy) and can persist compiled code with `cache=True` in `__pycache__`. nopython mode compiles without the Python C-API object model (the default for `@jit` since 0.59 **[from memory, not re-verified]**). | Already solved: type-signature-keyed dispatch and on-disk caching. RiT should copy the dispatcher model (signature → implementation, fallback otherwise). Numba needs opt-in decorators and a restricted subset. RiT's case is zero-touch, LLM-written code for functions Numba cannot type. |
| **Codon** | https://github.com/exaloop/codon (v0.20.8, Apache-2.0), https://docs.exaloop.io/codon | Static AOT compiler for a Python-like language (LLVM). Not CPython-semantics-compatible (e.g., fixed-width ints). Has a `@codon.jit` decorator and `from python import` interop. | Different point in the design space (static and semantically different). RiT's differential-testing approach accepts semantic drift only if tests detect it, and Codon-style differences (int overflow) are the kind of bug RiT's validation must catch. |
| **CPython specializing adaptive interpreter (PEP 659)** | https://peps.python.org/pep-0659/ | Since 3.11: per-instruction quickening into type-specialized bytecodes guarded by inline caches, de-specializing on miss. | Baseline that RiT is measured against. A good model for cheap per-call guards. |
| **CPython copy-and-patch JIT (PEP 744)** | https://peps.python.org/pep-0744/, https://github.com/python/cpython/blob/main/Tools/jit/README.md | Tier-2 micro-op traces → machine-code stencils precompiled with LLVM at CPython build time, patched at runtime. Experimental, off by default in 3.13/3.14. **3.15** (released 2026-10-09): new recording tracing frontend, basic register allocation, LLVM 21. What's New quotes a 7–8% geomean speedup on x86-64 Linux and 11–12% on AArch64 macOS ([What's New 3.15](https://docs.python.org/3.15/whatsnew/3.15.html)). Still experimental and opt-in (`PYTHON_JIT=1`). **PEP 836** ("path to a supported JIT", targeting 3.16) was **withdrawn on 2026-10-19** after the Steering Council found it under-specified. LWN (2026-10-26, https://lwn.net/Articles/1102102/) reports the JIT is expected to be removed from `main` early in the 3.16 cycle. On 2026-12-12 `Tools/jit/` still exists in `main`. | The in-tree JIT gives small generic gains and has an uncertain future. RiT targets a different regime (large per-function algorithmic or native wins) and should not position itself as "the CPython JIT". The PEP 836 SC feedback (maintenance, security, compatibility criteria) is a useful checklist for RiT. |
| **TorchDynamo / TorchInductor** | https://docs.pytorch.org/docs/stable/torch.compiler_dynamo_overview.html, https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747 | Dynamo hooks frame evaluation through **PEP 523** (https://peps.python.org/pep-0523/). It symbolically executes bytecode into FX graphs, installs **guards** (types, shapes, globals), falls back to eager at **graph breaks**, and recompiles on guard failure. Inductor generates Triton (GPU) or C++/OpenMP (CPU) kernels. Persistent caches exist: FXGraphCache, AOTAutogradCache, and "Mega-Cache" via `torch.compiler.save_cache_artifacts()` ([caching tutorial](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html)). | Already solved for tensor graphs: guards, fallback, persistent caching. **Reuse:** guard design and cache keying (PyTorch/Triton/device versions). **Gap:** Dynamo does not accelerate pure-Python, non-tensor CPU logic (it graph-breaks or runs it eagerly). RiT must coexist with PEP 523 (only one frame-eval hook) and must not try to replace tensor code. |
| **PyO3 / maturin** | https://github.com/PyO3/pyo3 (v0.30.1), https://pyo3.rs ; https://github.com/PyO3/maturin (v1.16.0), https://www.maturin.rs | Rust↔CPython bindings and the build/packaging tool. | **Reuse:** this is the substrate. fast-anything pins PyO3 0.30 and Rextio pins 0.29, so the ecosystem has converged. |
| **mypyc** | https://github.com/python/mypy (mypyc lives in-tree), https://mypyc.readthedocs.io | AOT compiles type-annotated modules to C extensions, using annotations as runtime-checked contracts. Used to compile mypy itself. | Already solved for typed code bases (offline, whole-module). Shows that runtime type checks at boundaries are an acceptable cost. |
| **Cython** | https://github.com/cython/cython | Python superset → C extensions. Developer-authored, optional static types. | Already solved for manual native acceleration. A comparison baseline. |
| **Pythran** | https://github.com/serge-sans-paille/pythran | AOT compiler for numeric kernels (Python subset → C++), driven by type annotations in comments. | Same as above. Not runtime and not LLM. |

---

## 3. LLM / search-based code optimization and translation research

| Work | Reference (verified) | What it is | Relevance to RiT |
|---|---|---|---|
| **Meta LLM Compiler** | Cummins et al., arXiv:2407.02524 (2024); weights https://huggingface.co/facebook/llm-compiler-7b | Code Llama derivatives trained on LLVM-IR/assembly for optimization-flag tuning and disassembly. | Tangential. Works at IR level, not source synthesis. |
| **PIE: Learning Performance-Improving Code Edits** | Shypula, Madaan et al., arXiv:2302.07867; https://github.com/madaan/pie-perf | Dataset of human C++ speedup edits, used to fine-tune and prompt LLMs. Correctness is checked by tests and timing by the gem5 simulator. | Evidence that LLMs can make algorithmic improvements beyond literal translation. Also shows the pitfalls: test-only correctness and noisy timing. |
| **AlphaDev** | Mankowitz et al., *Nature* 2023, doi:10.1038/s41586-023-06004-9; https://github.com/google-deepmind/alphadev (archived) | RL search over assembly found faster small sorting routines (merged into LLVM libc++). | Shows search-based discovery of faster kernels, at a very different cost and scale. |
| **STOKE** | Schkufza, Sharma, Aiken, "Stochastic superoptimization", ASPLOS 2013, doi:10.1145/2451116.2451150; https://github.com/StanfordPL/stoke | MCMC search over x86-64 code, with testcases followed by formal equivalence verification. | Uses the same structure RiT plans, "cheap test filter, then stronger check". |
| **Souper** | Sasnauskas et al., arXiv:1711.04422; https://github.com/google/souper (archived) | Synthesizing superoptimizer for LLVM IR, with SMT-verified rewrites and caching of results. | Example of a **persistent cache of verified optimizations** (Souper cached synthesis results in Redis **[from memory]**). |
| **VERT** | Yang et al., arXiv:2404.18852; ASE 2025 version "Polyglot VERT" | LLM produces readable Rust. Equivalence against a Wasm-derived reference is checked by property-based testing and bounded model checking (Kani). Abstract reports 42% of programs passing bounded verification with Claude-2, 54% passing differential testing. | Gives a path to **stronger-than-testing** validation (bounded model checking) for small pure functions. A candidate tier above PBT for RiT. |
| **Syzygy** | Shetty et al., arXiv:2412.14234 (LLM4Code @ ICSE 2025) | LLM translation of C to safe Rust, with tests translated alongside the code and dynamic analysis to infer types and aliasing. Applied to Zopfli (~3k LOC). | Supports the use of dynamic analysis (recorded runtime values) to guide translation, which matches RiT's design. |
| **Lost in Translation** | Pan et al., arXiv:2308.03109 (ICSE 2024) | Empirical study of bugs introduced by LLM code translation (taxonomy). | Use its taxonomy to design RiT's test generators (numeric semantics, types, API mismatch). |
| **Translating C to Rust: user study** | Li et al., arXiv:2411.14174 | Reports that existing tools, including VERT, fail on whole programs. | Warns against overgeneralizing from function-level results. |

## 4. Adaptive runtimes, speculation, deoptimization

| Work | Reference | Relevance |
|---|---|---|
| **Self deoptimization** | Hölzle, Chambers, Ungar, "Debugging optimized code with dynamic deoptimization", PLDI 1992, doi:10.1145/143095.143114 | Origin of speculative optimization with a safe return to unoptimized code. RiT's "guarded dispatch + Python fallback" is a coarse, function-level instance of this. |
| **HotSpot** | Paleczny, Vick, Click, "The Java HotSpot Server Compiler", JVM '01, https://www.usenix.org/legacy/events/jvm01/full_papers/paleczny/paleczny.pdf | Profile-guided tiered compilation with uncommon traps and deopt. The classic "profile, then optimize the hot code" architecture. |
| **Truffle/Graal** | Würthinger et al., "One VM to rule them all", Onward! 2013, doi:10.1145/2509578.2509581; https://github.com/oracle/graal | Self-specializing AST interpreters plus partial evaluation; GraalPy is a Python implementation on it. Shows how much specialization plus deopt infrastructure a full JIT needs, which is far more than RiT's function-level substitution. |

---

## 5. Synthesis

### 5.1 What RiT should reuse
- **PyO3 + maturin** (or plain `cargo` + PyO3 for a cdylib) as the build substrate. Pin versions per cache entry.
- **Numba's dispatcher model**: implementations keyed by argument-type signature, with interpreted fallback for unseen signatures. Use Numba-style `cache=True` invalidation (source/bytecode hash + compiler versions) as the starting point for the persistent cache key.
- **TorchDynamo's guard vocabulary** (type, shape/dtype, global and closure identity) and cache-key components (library and toolchain versions, CPU features). Avoid using PEP 523 itself, which conflicts with Dynamo.
- **fast-anything's purity analysis and recording/comparison discipline**: blocking I/O, nondeterminism and environment reads; strict equality (−0.0, int vs float, list vs tuple, dict order); held-out cases; derived edge cases. Its `runner.py` is Apache/MIT licensed and a direct reference.
- **rustparity / Hypothesis-style** generation from types, plus **Rextio's** fallback and demotion policy (mutable-aliasing exclusion, a crossing-count threshold that demotes when boundary overhead dominates).
- **VERT-style bounded model checking (Kani)** as an optional, stronger validation tier for small integer/array kernels.

### 5.2 Already solved (do not present as contributions)
- Profiling to find hot pure functions and asking an LLM or coding agent to write PyO3 Rust for them (**fast-anything, Rust Anything**).
- Differential validation on recorded real calls plus generated edge cases, held-out cases, and benchmark gates that reject slower ports (**fast-anything, Rust Anything, rustparity**).
- LLM-driven algorithmic (not literal) optimization validated by generated and replay tests (**Codeflash, PIE**).
- Typed-subset Python → Rust/PyO3 with runtime fallback, *without* an LLM (**Rextio**).
- Guarded specialization with fallback and persistent compile caches (**Numba, TorchDynamo/Inductor, PyPy, HotSpot**).
- In-process "profile → compile → validate → hot-swap" as an *advertised* concept (**agentic-compiler** on PyPI, where only the Numba path is real).

### 5.3 Where real room for differentiation exists (with evidence)
1. **Transparent runtime installation into unmodified programs.** fast-anything and Rust Anything both **edit user source files** to enable a port (shim blocks, verified in `src/python.rs::shim` and the Rust Anything README). RiT can install through import hooks or function-object replacement with no source changes, which also covers third-party/site-packages code that the others skip (`SKIP_DIRS` includes `site-packages`).
2. **Per-call guarded dispatch with fallback.** fast-anything's swap is unconditional once the import succeeds (`f = _load() or f`). RiT can add Numba/Dynamo-style guards on the observed type, shape and aliasing domain, plus fallback on guard miss. Validated input domains then become an explicit contract instead of an assumption.
3. **Asynchronous, off-critical-path agentic compilation with a persistent cross-run cache keyed on code + environment + signature.** Existing agentic tools are synchronous developer CLIs. Existing JIT caches (Numba, Inductor) store deterministic compiler output. Storing *LLM-synthesized, validated* artifacts with provenance (tested input domain, test evidence, speedup measurements) and reusing them across runs and machines is not done by any tool I inspected.
4. **ML-process realism (PyTorch / HF Transformers).** Gaps nobody covers: coexisting with `torch.compile` (PEP 523 ownership), with ATen-heavy code where Rust gives ~1× (Rextio's own PyTorch MLP result is 1.017×), and with libraries that are already native (HF `tokenizers` is Rust). An honest, measured study of *where* pure-Python CPU hotspots remain in such workloads would be new evidence, even if the per-function speedups are modest.
5. **Validation strength reported per artifact.** RiT could combine replay, PBT and, optionally, bounded model checking (VERT/Kani), and record the strength level in the cache entry. Existing tools offer one gate.

### 5.4 Claims RiT must NOT make
- "First system to use LLMs/agents to port Python hotspots to Rust" (false: fast-anything, Rust Anything).
- "First to validate LLM-generated ports with differential/property-based testing" (false: the tools above, plus VERT and Syzygy).
- "Proves equivalence" or "verified": testing gives evidence on sampled domains, not proof. Rust Anything's README states this explicitly ("Not a proof").
- "A JIT" in the PyPy/HotSpot sense: RiT has no trace compilation or deoptimization of live frames, only function-level substitution between calls.
- "Faster than PyPy/Numba/CPython JIT in general", or "speeds up PyTorch/Transformers", without workload-specific measurements. Published evidence (Rextio) suggests ~1× on ATen-bound paths.
- "Persistent compile caching is novel" (Numba `cache=True`, Inductor Mega-Cache, Souper).
- Reproducing third-party benchmark numbers (fast-anything 116×, Rust Anything 18×, Rextio 57×) as facts: they are self-reported and were not reproduced here.
- Novelty statements based only on negative search results (§1.8): describe them as "to our knowledge, as of 2026-12-12".

## 6. Not verified / not found
- "agentic-compiler": no unambiguous project matches. The PyPI package (§1.5) is the best match and is mostly a stub on the Rust side.
- crates.io and npm listings advertised by fast-anything and Rust Anything were not checked (crates.io returned 404 to an unauthenticated curl, npm returned 403).
- Numba's nopython-default version (0.59) and Souper's Redis cache are stated from memory.
- No benchmark from any project was reproduced.
