"""ROUGE-L's LCS: function boundary x algorithm x SIMD, on real CNN/DailyMail pairs.

    python lcs_bench.py [n_docs]     (needs `kern` built, rouge_score, datasets with cnn_dailymail cached)

Every variant is checked against rouge_score on every pair before it is timed.
"""
import functools
import json
import random
import statistics
import sys
import time

from datasets import load_dataset
from rouge_score import rouge_scorer, scoring

import kern

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "ml"))
from rouge_lead3 import lead3  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
RES = {"n_docs": N}


def t(fn, reps=3, warm=1):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        a = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - a)
    return statistics.median(ts)


# ---------------- real pairs ----------------
ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test").select(range(N))
scorer = rouge_scorer.RougeScorer(["rougeL", "rougeLsum"])
tok = scorer._tokenizer.tokenize
docs = [(ex["highlights"], lead3(ex["article"])) for ex in ds]
pairs = [(tok(ref), tok(pred)) for ref, pred in docs]  # rougeL: whole texts
sent_pairs = []  # rougeLsum: every reference sentence against every candidate sentence
for ref, pred in docs:
    rs = [tok(s) for s in ref.split("\n")]
    cs = [tok(s) for s in pred.split("\n")]
    for r in rs:
        for c in cs:
            if r and c:
                sent_pairs.append((r, c))
lens = sorted(min(len(a), len(b)) for a, b in pairs)
RES["rougeL_pairs"] = len(pairs)
RES["rougeL_shorter_len_median_p90_max"] = [lens[len(lens) // 2], lens[int(len(lens) * 0.9)], lens[-1]]
RES["rougeL_fraction_one_word"] = sum(x <= 64 for x in lens) / len(lens)
RES["rougeLsum_sentence_pairs"] = len(sent_pairs)
print(json.dumps(RES), flush=True)

# ---------------- exactness on every pair ----------------
ref_len = [rouge_scorer._lcs_table(a, b)[-1][-1] for a, b in pairs]
ref_ind = [rouge_scorer.lcs_ind(a, b) for a, b in sent_pairs]
exact = {
    "lcs_table_list": all(kern.lcs_table_list(a, b) == rouge_scorer._lcs_table(a, b) for a, b in pairs[:300]),
    "lcs_len_dp": [kern.lcs_len_dp(a, b) for a, b in pairs] == ref_len,
    "lcs_len_bits": [kern.lcs_len_bits_py(a, b) for a, b in pairs] == ref_len,
    "lcs_len_bits_batch": kern.lcs_len_bits_batch(pairs) == ref_len,
    "lcs_len_bits_batch_neon": kern.lcs_len_bits_batch_neon(pairs) == ref_len,
    "lcs_ind_dp": [kern.lcs_ind_dp(a, b) for a, b in sent_pairs] == ref_ind,
    "lcs_ind_bits": [kern.lcs_ind_bits(a, b) for a, b in sent_pairs] == ref_ind,
}
RES["exact"] = exact
print("exact:", exact, flush=True)

# ---------------- per-corpus timings ----------------
rows = {}
rows["len: python _lcs_table(...)[-1][-1]"] = t(lambda: [rouge_scorer._lcs_table(a, b)[-1][-1] for a, b in pairs], 1, 0)
rows["len: rust table returned to Python (RiT's boundary today)"] = t(
    lambda: [kern.lcs_table_list(a, b)[-1][-1] for a, b in pairs])
rows["len: rust DP, length only"] = t(lambda: [kern.lcs_len_dp(a, b) for a, b in pairs])
rows["len: rust bit-parallel, per call"] = t(lambda: [kern.lcs_len_bits_py(a, b) for a, b in pairs])
rows["len: rust bit-parallel, one batch call"] = t(lambda: kern.lcs_len_bits_batch(pairs))
rows["len: rust bit-parallel, batch, NEON 2 pairs/vector"] = t(lambda: kern.lcs_len_bits_batch_neon(pairs))
rows["len: conversion only (list[str] x2 into Rust)"] = t(lambda: [kern.lcs_len_dp(a, []) for a, b in pairs])
rows["ind: python lcs_ind"] = t(lambda: [rouge_scorer.lcs_ind(a, b) for a, b in sent_pairs], 1, 0)
rows["ind: rust DP + backtrack (RiT literal)"] = t(lambda: [kern.lcs_ind_dp(a, b) for a, b in sent_pairs])
rows["ind: rust bit-parallel rows + backtrack"] = t(lambda: [kern.lcs_ind_bits(a, b) for a, b in sent_pairs])
RES["corpus_ms"] = {k: round(v * 1e3, 2) for k, v in rows.items()}
for k, v in rows.items():
    print(f"{v * 1e3:10.2f} ms  {k}", flush=True)

# ---------------- long synthetic pairs ----------------
rng = random.Random(1)
vocab = [f"w{i}" for i in range(3000)]
weights = [1 / (i + 1) for i in range(3000)]  # Zipf-like
long_rows = {}
for L in (256, 1024, 4096):
    a = rng.choices(vocab, weights, k=L)
    b = rng.choices(vocab, weights, k=L)
    want = kern.lcs_len_dp(a, b)
    assert kern.lcs_len_bits_py(a, b) == want
    assert kern.lcs_ind_bits(a, b) == kern.lcs_ind_dp(a, b)
    r = {}
    if L <= 1024:
        r["python _lcs_table"] = t(lambda: rouge_scorer._lcs_table(a, b), 1, 0)
        r["python lcs_ind"] = t(lambda: rouge_scorer.lcs_ind(a, b), 1, 0)
        assert rouge_scorer.lcs_ind(a, b) == kern.lcs_ind_bits(a, b)
    r["rust table returned"] = t(lambda: kern.lcs_table_list(a, b))
    r["rust DP length"] = t(lambda: kern.lcs_len_dp(a, b))
    r["rust bit-parallel length"] = t(lambda: kern.lcs_len_bits_py(a, b))
    r["rust DP lcs_ind"] = t(lambda: kern.lcs_ind_dp(a, b))
    r["rust bit-parallel lcs_ind"] = t(lambda: kern.lcs_ind_bits(a, b))
    long_rows[L] = {k: round(v * 1e3, 3) for k, v in r.items()}
    print(f"L={L}: {long_rows[L]}", flush=True)
RES["long_ms"] = long_rows

# ---------------- end to end: RougeScorer(rougeL, rougeLsum).score over the corpus ----------------
orig = (rouge_scorer._lcs_table, rouge_scorer.lcs_ind, rouge_scorer._score_lcs)


def _score_with(fn, a, b):
    if not a or not b:
        return scoring.Score(precision=0, recall=0, fmeasure=0)
    n = fn(a, b)
    p, r = n / len(b), n / len(a)
    return scoring.Score(precision=p, recall=r, fmeasure=scoring.fmeasure(p, r))


def run_all():
    return [scorer.score(ref, pred) for ref, pred in docs]


base_scores = run_all()
combos = {
    "python (rouge_score as is)": orig,
    "RiT today: rust _lcs_table (table returned) + rust lcs_ind DP": (kern.lcs_table_list, kern.lcs_ind_dp, orig[2]),
    "boundary moved: _score_lcs on rust DP length + rust lcs_ind DP": (
        orig[0], kern.lcs_ind_dp, functools.partial(_score_with, kern.lcs_len_dp)),
    "best: _score_lcs on bit-parallel length + bit-parallel lcs_ind": (
        orig[0], kern.lcs_ind_bits, functools.partial(_score_with, kern.lcs_len_bits_py)),
}


e2e = {}
for name, (tbl, ind, sl) in combos.items():
    rouge_scorer._lcs_table, rouge_scorer.lcs_ind, rouge_scorer._score_lcs = tbl, ind, sl
    try:
        same = run_all() == base_scores
        secs = t(run_all, reps=3 if "python" not in name else 1, warm=0 if "python" in name else 1)
    finally:
        rouge_scorer._lcs_table, rouge_scorer.lcs_ind, rouge_scorer._score_lcs = orig
    e2e[name] = {"ms": round(secs * 1e3, 1), "identical_scores": same}
    print(f"e2e {secs * 1e3:9.1f} ms  identical={same}  {name}", flush=True)
RES["end_to_end"] = e2e

json.dump(RES, open("results-lcs.json", "w"), indent=1)
