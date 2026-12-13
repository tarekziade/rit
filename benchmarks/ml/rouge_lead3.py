"""ROUGE evaluation of the Lead-3 baseline on CNN/DailyMail (test split).

A standard summarization evaluation, written the way eval scripts usually are:
`datasets` to load, `rouge_score` (Google's reference implementation, pure Python)
to score. Lead-3 = first three sentences of the article, the classic CNN/DM baseline.

    python benchmarks/ml/rouge_lead3.py [--n 11490] [--stemmer]
"""
import argparse
import re

from datasets import load_dataset
from rouge_score import rouge_scorer

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")


def lead3(article):
    return "\n".join(_SENT.split(article.strip())[:3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=11490)
    ap.add_argument("--stemmer", action="store_true")
    a = ap.parse_args()
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
    ds = ds.select(range(min(a.n, len(ds))))
    keys = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
    scorer = rouge_scorer.RougeScorer(keys, use_stemmer=a.stemmer)
    totals = {k: 0.0 for k in keys}
    for ex in ds:
        scores = scorer.score(ex["highlights"], lead3(ex["article"]))
        for k in keys:
            totals[k] += scores[k].fmeasure
    print(f"n={len(ds)} stemmer={a.stemmer}")
    for k in keys:
        print(f"{k:9s} F1 = {100 * totals[k] / len(ds):.4f}")


if __name__ == "__main__":
    main()
