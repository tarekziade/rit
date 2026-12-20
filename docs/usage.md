# Using RiT

[Commands](#commands) · [Providers](#providers-and-consent) · [Environment variables](#environment-variables) ·
[`rit tune`](#optimising-in-rounds-rit-tune) · [`rit suggest`](#python-improvements-rit-suggest) · [Tests](#tests)

## Commands

| command | |
|---|---|
| `rit app.py [args]` / `rit -m mod` | adaptive lifecycle (profile → background optimise → cached natives) |
| `rit run app.py` | run with cached natives only |
| `rit profile app.py` | profile: self/inclusive time, native vs Python, types, inputs |
| `rit optimize [app.py]` | synthesise (strategies `literal,optimized,cython`), build, validate, cache |
| `rit tune app.py [args]` | profile and optimise in rounds: each round re-profiles with the previous rounds' natives installed, so the next hotspot gets its turn; stops when a round finds nothing new worth optimising (`RIT_TUNE_ROUNDS`, default 3) |
| `rit report [app.py]` | hotspots, eligibility reasons, economics, cache entries, runs |
| `rit suggest [app.py] [--apply --min-speedup X] [--upstream]` | faster pure-Python versions of the project's optimised functions, checked against the original; with `--upstream`, of libraries' functions too, as changes to propose to their maintainers |
| `rit cache list / show KEY / disable KEY / enable KEY / rm KEY / clear / gc` | manage optimisations |
| `rit config get / set KEY VALUE` | persistent settings |

## Providers and consent

```bash
rit config set provider claude               # Claude Code CLI (`claude -p`, tools disabled)
rit config set allow_remote true             # explicit consent: function source leaves the machine
rit app.py                                   # 1st run: profile, optimise in the background
rit app.py                                   # later runs: cached natives
rit -m my_package                            # same for modules
```

Providers: `claude[:model]` (Claude Code CLI), `anthropic[:model]` (API, `ANTHROPIC_API_KEY`),
`ollama:<model>` (local), `manual:<dir>` (hand-written `<function>.rs` / `<qualname>.pyx`). Recorded input
*values* are never sent unless `--share-inputs` is passed.

## Environment variables

`RIT_HOME` (cache dir, default `~/.cache/rit`), `RIT_DISABLE=1`
(run pure Python), `RIT_STATS=1`, `RIT_SHADOW_BUDGET` (default 0.01), `RIT_MIN_SPEEDUP`
(default 1.2), `RIT_FUTURE_RUNS` (cost model horizon, default 50), `RIT_REPROFILE=1`,
`RIT_TUNE_ROUNDS` (default 3). `rit config set` stores `provider`, `allow_remote`, `share_inputs`,
`strategies`, `max_candidates` and `optimize_mode`.

## Optimising in rounds: `rit tune`

```bash
rit tune app.py [args]
```

Once the first hotspots are native, other functions dominate what is left. `rit tune` profiles,
optimises, then profiles again in a fresh interpreter with everything optimised so far installed, so
the next hotspot gets its turn. It stops when a round finds nothing new worth optimising, or after
`RIT_TUNE_ROUNDS` rounds (default 3). Functions already in the cache don't count against
`--max-candidates`, and each new native library is loaded once before profiling, since a first load
can take seconds on macOS. Each round's summary is written to `tune.json` in the profile directory.

## Python improvements: `rit suggest`

What made a native version fast is often an algorithm, not compilation. `rit suggest` shows the
model each active optimisation of *your project* (the original function, the validated native code
and the measured speedups) and asks whether the idea carries back to Python. A suggestion is
reported only if, in the sandbox, it agrees with the original on every recorded input, on edge
values and on Hypothesis-generated inputs, and is faster under CPython on the recorded inputs. On
the 13 benchmark functions ([RESEARCH.md](../RESEARCH.md) §4.13), 7 got a faster pure-Python version (1.4×–1013×),
for $0.59.

```bash
rit suggest app.py                                 # Markdown report with diffs
rit suggest app.py --min-speedup 1.25 --apply      # write them into the project's files
```

Methods and functions that take objects are reviewed too: the checker calls them with the recorded
instances and objects, generates the plain-data arguments around them, and compares the state of
`self` and every argument after the call, pickled.

`--apply` edits only project files tracked by git with no uncommitted changes (`git diff` shows the
change, `git checkout` undoes it; `--force` skips that check), and only top-level functions unchanged
since validation (a method's diff is shown, to apply by hand). Testing is not proof: review the diffs.

**Libraries: `--upstream`.** By default, functions of installed packages and the standard library are
never sent to the model: they are listed as **upstream bottlenecks**, with RiT's verdict on each,
since native hot-swapping already serves them. `rit suggest app.py --upstream` reviews them as well
and reports them in their own section, **Improvements to propose upstream**, as diffs against the
installed file. RiT never writes them into an installed package: run the library's own test suite
on a change, and read it, before proposing it. On textdistance and networkx it found changes that
pass both libraries' suites and speed up the workloads 2.38× and 1.24× in plain Python
([RESEARCH.md](../RESEARCH.md) §4.19).

The reports, one per workload in [`benchmarks/unseen/`](../benchmarks/unseen/):

| report | library | what it found |
|---|---|---|
| [`td.md`](../benchmarks/unseen/upstream/td.md) | textdistance | `Levenshtein._cycled` 5.4× (bit-parallel Levenshtein), `DamerauLevenshtein._pure_python_restricted` 2.8× (rolling rows); difflib's `find_longest_match`: only compilation helps |
| [`nxw.md`](../benchmarks/unseen/upstream/nxw.md) | networkx | `_single_source_shortest_path_basic` 1.6× (the BFS behind betweenness centrality) |
| [`dfl.md`](../benchmarks/unseen/upstream/dfl.md) | difflib | `SequenceMatcher.find_longest_match`: only compilation helps |

Upstreamed so far: the networkx change, reworked by hand into a smaller diff, became
[networkx#9154](https://github.com/networkx/networkx/pull/9154) (1.18×–1.28× on networkx's own
betweenness benchmark graphs, identical results).

**Step-by-step demo on a real project:** [demo-hf-docsearch.md](demo-hf-docsearch.md)
profiles, optimises and then `rit suggest --apply`s a pure-Python embedder, with every command and
check (33.7 s → 28.1 s in plain Python, identical output on 19,300 sections, $0.14 in model calls).

## Tests

```bash
pytest -q          # unit + end-to-end (builds small extensions with hand-written Rust; no LLM)
```

