# RiT benchmarks

All numbers in `RESEARCH.md` come from these scripts. Nothing here is hand-edited; raw JSON
results are in `results/`.

## Workloads

| dir | workload | what it stresses |
|---|---|---|
| `python/primes.py` | trial-division prime counting | int loops, helper calls |
| `python/nested_loops.py` | list-of-lists matmul, 2D stencil | float loops, nested lists |
| `python/strings.py` | normalisation, word stats, Caesar cipher | str iteration, dicts |
| `python/dicts.py` | bigram counting, co-occurrence | dict-heavy |
| `python/lists.py` | moving average, histogram, RLE, de-dup | list processing |
| `python/inversions.py` | quadratic inversion / pair counting | algorithmic slack |
| `python/json_transform.py` | heterogeneous records | expected *rejection* (`dict[str, Any]`) |
| `pytorch/small_ops.py` | 60k tiny tensor ops | expected *no candidates* (time is in PyTorch) |
| `pytorch/preprocess.py` | tokenise/pad/mask in Python feeding a model | data-collator style preprocessing |
| `pytorch/orchestration.py` | GRU decoder with Python sampling bookkeeping | Python around tensors |
| `ml/rouge_lead3.py` | ROUGE (rouge_score) of Lead-3 on CNN/DM test, 11,490 articles | real eval pipeline; needs `datasets`, `rouge-score` |
| `transformers/bench_generate.py` | SmolLM2-135M greedy generation | TTFT, ITL, tok/s, output digest |
| `transformers/overhead.py` | generation-only time breakdown | Python vs operator time |

## Reproduce

```bash
uv venv --python 3.13 .venv && source .venv/bin/activate
uv pip install -e '.[ml,dev]'
export RIT_HOME=$PWD/.rit-bench            # isolated cache

# 1. profile + optimise each workload (needs a provider; --allow-remote sends function source)
for f in benchmarks/python/*.py benchmarks/pytorch/*.py; do
  rit profile $f && RIT_FUTURE_RUNS=1000 rit optimize $f --provider claude --allow-remote
done

# 2. measure (interleaved repeated runs, median/min/stdev, output identity)
python benchmarks/run.py --rit-home $RIT_HOME --repeat 7 --out benchmarks/results/pure_python.json

# 3. transformers (four configurations)
python benchmarks/transformers/bench_generate.py --repeat 5
rit run benchmarks/transformers/bench_generate.py --repeat 5
python benchmarks/transformers/bench_generate.py --repeat 5 --compile
rit run benchmarks/transformers/bench_generate.py --repeat 5 --compile
python benchmarks/transformers/overhead.py
```

`RIT_FUTURE_RUNS=1000` tells the cost model to assume the workload will be run 1000 more times;
with the default (50) RiT declines some candidates whose synthesis cost exceeds the expected
saving — which is the intended behaviour, but not what a benchmark of the mechanism wants.
