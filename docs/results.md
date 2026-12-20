# Results

Measured on an Apple M5 with CPython 3.13 and Claude Opus 5.5 as the synthesis backend. Full
data and methodology are in [RESEARCH.md](../RESEARCH.md).

| | result |
|---|---|
| pure-Python workloads (6) | **3.1×–35.9× end to end**, identical output, 13/13 selected hotspots validated and active |
| cost per workload | $0.09–$0.25 and 50–285 s of machine time; break-even after 65–567 runs |
| agentic "optimized" vs literal translation | 56.3× vs 16.3× geomean per call; the agent replaced the algorithm in 7 of 13 functions |
| vs mypyc (deterministic, observed types) | mypyc 2.5× geomean; literal Rust wins on 12/13 |
| ROUGE eval of CNN/DailyMail (`datasets` + `rouge_score`, unmodified) | **2.48× end to end** (7.42 s → 3.00 s), identical scores; 2 natives found inside `rouge_score`; $0.15, break-even 15 runs |
| same, with Porter stemming (hybrid backend) | **2.89× end to end** (15.73 s → 5.45 s), identical scores: 6 natives incl. Cython method `PorterStemmer.stem` (9.2×) and, found by `rit tune` in round 2, the caller `lead3`; $0.68 (was 2.8× with 3 natives) |
| datatrove FineWeb-style pipeline | **1.08× end to end** (49.0 s → 45.3 s), identical output: spaCy `word_shape`/`like_num`, Gopher `find_all_duplicate`; $0.22 (nothing eligible before) |
| MT metrics (sacrebleu chrF++, NLTK BLEU / edit distance) | **1.6× user CPU**, identical output; NLTK `edit_distance` 61.7× (Cython; not Rust-eligible); $0.22 |
| Rust vs safe Cython on the 13 functions | safe Cython reaches 0.81× of the best Rust (geomean); unrestricted Cython ties Rust but segfaulted once |
| Transformers SmolLM2-135M | runs unmodified with identical tokens; one native inside the library (`import transformers` −57 ms); **generation speed unchanged** |
| `torch.compile` | coexists (fullgraph, identical tokens); no additional gain |
| PyTorch workloads | no speedup: hotspots take tensors, or conversion costs exceed savings (correctly rejected) |

Not in the table, from the research log:

- **Size tiers and call-site projections** (RESEARCH.md §4.17): on ROUGE-L, a length-only version of
  the LCS table function ran at 29.7× against 9.7× for the table, with a bit-parallel algorithm the
  model chose by itself; end to end, 0.761 s → 0.737 s, as tokenization then dominated (next item).
- **Widening the Cython subset** (§4.17): with `collections.Counter()` and branches dead under a
  `None` guard accepted, ROUGE-L's `tokenize` (11.4×) and `_create_ngrams` (3.66×) went native too:
  1.435 s → 0.677 s end to end at 2,000 documents (2.1×), identical scores.
- **Libraries RiT was not developed against** (§4.18): `rit tune`, without hand-picked functions, made
  textdistance **5.41×**, difflib **1.82×** and networkx **1.50×** faster end to end, sqlparse
  unchanged; identical output, $0.47 for the four. Before the fixes these runs prompted, nothing
  in the four was eligible.
- **Improvements to propose upstream** (§4.19): `rit suggest --upstream` found plain-Python changes to
  textdistance and networkx that pass each library's own test suite and make the workloads 2.38× and
  1.24× faster with no RiT installed, for $0.38. For difflib it judged that only compilation helps.
  textdistance PR #122, opened independently, rewrites the same two methods. The networkx change is
  proposed as [networkx#9154](https://github.com/networkx/networkx/pull/9154).
- **`rit suggest`** (§4.13): 7 of the 13 benchmark functions got a faster pure-Python version
  (1.4×–1013×), for $0.59.
- **SIMD, Metal and model kernels** (§4.15–§4.16): what pays off and what does not, measured.
