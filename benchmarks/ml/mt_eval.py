"""Text-generation metrics over CNN/DailyMail Lead-3, written like a typical eval script.

Uses the reference libraries as they are: sacrebleu (chrF++), NLTK (corpus BLEU, word-level
edit distance as a WER proxy). Many of their hot paths are methods or take Counters and
generators, so they are out of reach of RiT's Rust backend and are Cython-backend use cases.

    python benchmarks/ml/mt_eval.py [--n 3000] [--chrf-only]
"""
import argparse
import re

from datasets import load_dataset
from nltk.metrics.distance import edit_distance
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from sacrebleu.metrics import CHRF

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")


def lead3(article):
    return " ".join(_SENT.split(article.strip())[:3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--chrf-only", action="store_true", help="stop after the chrF++ scores")
    a = ap.parse_args()
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
    ds = ds.select(range(min(a.n, len(ds))))
    hyps = [lead3(ex["article"]) for ex in ds]
    refs = [ex["highlights"].replace("\n", " ") for ex in ds]

    chrf = CHRF(word_order=2)
    print(f"n={len(ds)}")
    print(f"chrF++ (corpus)  = {chrf.corpus_score(hyps, [refs]).score:.4f}")
    sent = sum(chrf.sentence_score(h, [r]).score for h, r in zip(hyps, refs)) / len(hyps)
    print(f"chrF++ (mean sentence) = {sent:.4f}")
    if a.chrf_only:
        return

    toks_h = [h.lower().split() for h in hyps]
    toks_r = [[r.lower().split()] for r in refs]
    bleu = corpus_bleu(toks_r, toks_h, smoothing_function=SmoothingFunction().method1)
    print(f"BLEU (NLTK, corpus) = {100 * bleu:.4f}")

    wer = sum(edit_distance(h[:60], r[0][:60]) / max(1, len(r[0][:60])) for h, r in zip(toks_h, toks_r)) / len(hyps)
    print(f"WER proxy (word edit distance, first 60 words) = {100 * wer:.4f}")


if __name__ == "__main__":
    main()
