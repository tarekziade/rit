"""Upper bound for generator-helper support (RESEARCH.md §4.12): NLTK corpus BLEU with plain vs
hand-compiled modified_precision, interleaved, on the mt_eval.py inputs.

    cd benchmarks/ml/bleu_upper_bound && cythonize -i mp_cy.pyx && python bench.py
"""
import os
import re
import sys
import time
import statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import load_dataset
import nltk.translate.bleu_score as b
import mp_cy

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")
ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test").select(range(3000))
toks_h = [" ".join(_SENT.split(ex["article"].strip())[:3]).lower().split() for ex in ds]
toks_r = [[ex["highlights"].replace("\n", " ").lower().split()] for ex in ds]
orig = b.modified_precision
sf = b.SmoothingFunction().method1
res = {"plain": [], "cython": []}
vals = {}
for _ in range(7):
    for name, fn in (("plain", orig), ("cython", mp_cy.modified_precision)):
        b.modified_precision = fn
        t0 = time.perf_counter()
        vals[name] = b.corpus_bleu(toks_r, toks_h, smoothing_function=sf)
        res[name].append(time.perf_counter() - t0)
b.modified_precision = orig
# per-call equivalence on every sentence and order


def key(f):
    return (f.numerator, f.denominator)


bad = sum(key(orig(r, h, n)) != key(mp_cy.modified_precision(r, h, n)) for h, r in zip(toks_h, toks_r) for n in (1, 2, 3, 4))
p, c = statistics.median(res["plain"]), statistics.median(res["cython"])
print(f"BLEU plain={vals['plain']!r} cython={vals['cython']!r} identical={vals['plain'] == vals['cython']} mismatches={bad}/12000")
print(f"corpus_bleu median plain {p:.3f}s cython {c:.3f}s -> {p / c:.2f}x, saves {p - c:.3f}s")
