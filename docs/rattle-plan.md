# Plan: a Rattle backend — RiT, Rattle in Time

*Write Python. Rattle at runtime.*

Status: **plan only, nothing built.** Written 2026-12-20 against Rattle commit `3237c149`
("Initial release", 2026-12-17) of <https://github.com/anthropics/rattle>.

## Why

RiT's Rust and Cython backends are accepted on evidence from testing: differential runs on recorded
and generated inputs, then spot checks after install. That is testing, not proof. Rattle is a
Rust-like language whose functions carry `requires`/`ensures` contracts written in AnTT, a dependent
type theory, and whose compiler turns each function into proof obligations. A Rattle backend lets the
agent hand back faster code *and* machine-checked evidence about it. The longer-term direction is a
proof-carrying adaptive Python runtime. This plan covers the first, much smaller step.

## What Rattle can and cannot do today (checked in its repository)

| Fact | Source | Consequence for RiT |
|---|---|---|
| Targets **x86-64 Linux only**, AVX2 required. | `rattle/README.md` "Limitations", "Getting started" | The backend is Linux x86-64 only. On macOS or arm64 it reports itself unavailable and RiT uses Rust or Cython. |
| **No prebuilt binaries** and no releases. The compiler bootstraps from AnTT in **4–6 h on 12 cores with 32 GiB**, about 10 GB of disk, plus Bazel, gcc and rustup. | `rattle/README.md` "Building from source"; `gh release list` is empty | Users install the toolchain themselves; RiT only detects it. Development needs an x86 Linux host (none is available locally: this Mac is arm64, Docker's VM has 8 GB). |
| A crate with exports and no `main` is a **library**, and its image may be **a shared object that stays loaded** (`-z nodelete`). Built with `rattle_exports` + `rattle_join`, or `rattle imports` / `cc` / `rattle link`. | `compiler/backend/abi/ffi/README.md` "A library" | In-process calls from Python are possible: no subprocess per call. |
| `extern "C" fn` exports take numbers, `bool`, raw pointers, references, slices (as pointer + length) and `repr(C)` structs. | same, "C" | Milestone 1 restricts signatures to integers, `bool` and borrowed slices of integers. No heap-owning values cross the boundary. |
| Each shared object has **its own heap**; a library that uses `std` must mark a `#[global_allocator]`. | same, "A library" | Results are scalars, or written into a caller-owned buffer. Nothing allocated by Rattle is freed by Python, or the reverse. |
| A **verdict** (the end-to-end theorem down to the executable) **refuses any `extern "C" fn`**, and "a program that foreign code calls into needs `proved = False`". | same, "What is proved"; `docs/GUIDE.md` "What is missing" | **The end-to-end guarantee is unavailable for any Rattle code called from Python.** What remains is the crate-level proof of the function bodies against their contracts, at the MIR level. The boundary is trusted. |
| Overflow, out-of-bounds indexing and division by zero are **not checked at run time**; each is a proof obligation. `rattle build --unproved` skips proofs, and then "even safe code can corrupt memory". | `docs/GUIDE.md` "Operators need proofs", "Building without proofs" | **Unproved Rattle builds are never installed.** Unlike Rust, an unchecked build has undefined behavior, so a proof is the price of entry, not a bonus. |
| **A panic aborts the process** (`SIGILL`), with no unwinding. A stack overflow kills it silently, even in verified code. | `docs/GUIDE.md` "Panics abort", "Limitations" | RiT's fallback (catch, then run Python) cannot catch a Rattle panic, so only `#[total]` functions qualify, proved not to panic. Recursion is out of scope at first; loops only. |
| The front end (source → MIR) is **trusted**, not proved. AnTT and Rattle have **known holes**. Research preview, unmaintained, not security audited. | top-level `README.md`, `docs/THREAT_MODEL.md` | Every claim RiT prints says "proved by Rattle at commit X, modulo its trusted base". The generated code is still treated as untrusted and sandboxed. |
| Proofs are iterative: the skill says "expect twenty runs or more", with a `.dev` target that reports open goals in seconds for a small crate. | `skills/rattle/SKILL.md` | Synthesis is a loop of model call → `.dev` check → open goals fed back. Cost and latency are the main unknowns. |

## Guarantee levels

RiT must report these separately and never promote one into another:

1. **Compiled.** The Rattle source built. Never enough to install.
2. **Validated.** RiT's existing differential validation and benchmark passed. Always required, even when the proofs pass.
3. **Proved safe and total.** The crate's proofs check: no undefined behavior, no overflow, no out-of-bounds access, no panic, termination, all under its `requires`. This is the minimum for installing a Rattle candidate.
4. **Proved against its contract.** The `ensures` clauses are proved. If the model wrote the contract, this says nothing about agreement with Python: the model may have specified the wrong thing.
5. **Proved equivalent to the Python function.** The `ensures` is `result ≡ specs.py_<name> args`, where `specs.py_<name>` was produced **by RiT, mechanically, from the Python source**, not by the model. The claim is then "equivalent to RiT's translation of the Python function, for inputs that pass the guards", and it relies on that translator, which is small, owned by RiT and tested. Only a restricted subset of Python qualifies (below).
6. **End-to-end verdict.** Not reachable today: the verdict refuses foreign callers. Documented as out of reach, not approximated.

## How it fits RiT

The Cython backend is the template: a strategy name, a backend module, a sandboxed build, meta fields
in the cache entry, and the existing validator and dispatcher.

- **Strategy `rattle`**, opt-in only: never part of the default `("literal", "optimized", "cython")`. Enabled with `--strategies ...,rattle` or `rit config set strategies ...`. Using the same config names as today, plus `rattle_bin` (path to the `rattle` executable) and `rattle_root` (the Rattle checkout that provides the standard library and Bazel module).
- **`rattle_backend.py`** (new): toolchain detection (`platform.machine() == "x86_64"`, Linux, `avx2` in `/proc/cpuinfo`, `rattle` found and runnable, the Rattle commit it was built from), crate scaffold, build, proof check, and the C-ABI join. Detection failure is a reason in the report, never an error.
- **Eligibility**: the Rust checker's pure subset, further restricted at first to parameters and results of type `int` and `bool`, plus `list[int]` parameters read but not mutated; loops and conditionals; no recursion, floats, strings or dicts.
- **Guards from preconditions.** Python integers are unbounded and Rattle's are not. Every integer parameter gets a range (from the recorded inputs, widened to a power of two), and the same range is emitted twice from one source: as the Rattle `requires` and as RiT's runtime guard. A call outside the range takes the Python path. Intermediate values are covered by the overflow proof, so a model that picks too narrow a type fails to prove, rather than wrapping silently.
- **Dispatch.** RiT already loads a CPython extension whose fixed dispatcher does guard → body → fallback. For Rattle, the body is a call through the C ABI into the joined Rattle shared object. Two ways to try, in this order:
  1. The RiT Rust (PyO3) extension is the Rattle library's *image*, so the join produces one `.so` that Python imports. The FFI README allows any shared object as the image, but whether a PyO3 extension works as one is **unverified**.
  2. A separate Rattle `.so`, loaded once by the dispatcher with `dlopen` (`RTLD_NODELETE`). This costs one indirect call per call, no subprocess.
- **Cache identity** adds: the Rattle compiler's commit and its binary's hash, the generated `.rt` and `.antt` files, the build flags, the guard ranges (which are the proof's assumptions), the verification level reached, and the hash of the RiT-generated spec when level 5 is claimed. A change to any of them is a different key.
- **Selection** stays on measured speed and cost. A proved Rattle candidate does not win over a faster Rust one unless the user sets a policy such as `prefer_proved = true`.
- **Shadow execution and spot checks stay on** for Rattle entries. A proof covers the model of the program, not the boundary or RiT's translation.

## Synthesis

- The prompt carries the `rattle` agent skill from Rattle's repository (`skills/rattle/SKILL.md` and its references), the crate scaffold, the Python source, the guard ranges, and for level 5 the RiT-generated spec to prove against.
- Semantics to spell out in the prompt: no runtime overflow checks, so every operation needs a bound; Python's floor division and modulo differ from Rust's truncating ones on negative values; Python's negative indexing; `range` and slice end rules; `len` as `usize`.
- Two strategies, as for Rust: `literal` (a close translation, which is easiest to prove) and `optimized` (a different algorithm, which needs the stronger contract to mean anything).
- The loop: write → `.dev` proof check → feed the open goals back, within a fixed budget of attempts and dollars. Never accept a pass obtained by weakening a contract, widening `requires` beyond the guard, or adding `proved = False`, `unproved` or `axioms`. The scaffold fixes the contract text, and the build rejects edits to it.

## The Python → AnTT translator (level 5)

A small RiT module that turns a restricted Python function into an AnTT definition over `ℤ`, `ℕ`,
`Bool` and `List ℤ`: integer arithmetic with Python's floor semantics, comparisons, `if`, `while` and
`for i in range(...)` as structural recursion with fuel bounded by the guard, and `len` and indexing
of lists. Anything else means no level-5 claim; the candidate can still reach level 3 or 4. The
translator is trusted, so it gets its own tests, including running each translation in AnTT against
the Python function on the recorded inputs.

## Milestones

Each step is a go/no-go gate; stop and write up the blocker if one fails.

| # | Step | Done when |
|---|---|---|
| M0 | **Host.** An x86-64 Linux machine with AVX2 and 64 GiB (for example an `m7i.4xlarge` in the HF sandbox AWS account, about $0.81/h). Bootstrap Rattle, run `tests/programs/cat`, record the commit and the times. | `build/rattle` exists and a sample proves. |
| M1 | **Hand-written spike, no LLM.** One RiT benchmark function (`count_primes`, which calls `is_prime`, or `count_inversions`) written in Rattle by hand, `#[total]` with a contract, exported as `extern "C"`, joined into a `.so`, called from Python via `ctypes`, then via a RiT dispatcher. | Proofs check; Python gets the right answers; boundary overhead measured. |
| M2 | **Backend plumbing.** `rattle_backend.py`, detection, the strategy, cache fields, guards from `requires`, the dispatcher path, using the hand-written source as a fixed "manual" provider answer. | `rit run` uses the Rattle entry; all existing tests still pass on macOS with no Rattle installed. |
| M3 | **Synthesis.** Model writes the Rattle code and its proofs, with the `.dev` feedback loop. | Success rate and cost measured on the benchmark functions. |
| M4 | **Translator and level 5.** | At least one function proved equivalent to its translated Python spec. |
| M5 | **Measurements and write-up** in `RESEARCH.md`. | All numbers below reported, measured. |

## Tests

Run everywhere (no Rattle needed): missing toolchain, wrong platform, the `rattle` strategy skipped
with a reason, cache keys change when any identity field changes, guards built from `requires` reject
out-of-range calls and fall back to Python, Rust and Cython behavior unchanged, and the translator.
Run only where Rattle exists, marked and skipped otherwise: build, proof failure rejected, unproved
build refused, differential validation, the install and fallback path end to end.

## What to measure

Per function, against Python, Rust and Cython on the same inputs: synthesis latency and dollars,
compile time, proof-check time, number of feedback rounds, steady-state time per call, boundary
overhead (an empty exported function), end-to-end optimization cost, break-even calls, and the share
of functions reaching each guarantee level.

## Open questions

- Does a PyO3 extension work as a Rattle library image (dispatch option 1)?
- How long does a proof check take for a small crate outside Rattle's own Bazel module, and can RiT
  drive `rattle` without Bazel? The README shows a hand-run `rattle build --unproved`, but not a
  proved build outside Bazel.
- How often does the model finish the proofs within a sensible budget? The skill expects twenty or
  more rounds for a human-directed proof.
- Rattle is a research preview and "not maintained": pin one commit, and treat a toolchain change as
  a cache invalidation.
