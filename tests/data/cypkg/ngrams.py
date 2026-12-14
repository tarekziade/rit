"""Helpers in another module of the package (sacrebleu metrics/helpers.py-like)."""
from collections import Counter

MIN_N = 1


def char_ngrams(line, max_n):
    line = "".join(line.split())
    out = []
    for n in range(MIN_N, max_n + 1):
        out.append(Counter([line[i:i + n] for i in range(len(line) - n + 1)]))
    return out
