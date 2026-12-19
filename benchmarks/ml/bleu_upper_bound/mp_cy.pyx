# cython: language_level=3, boundscheck=True, wraparound=True
# Hand-written upper bound for RiT: NLTK's modified_precision with ngrams inlined
# (consumed whole by Counter, so the generator becomes a list of tuples).
from collections import Counter
from nltk.translate.bleu_score import Fraction  # NLTK's subclass (keeps _normalize)


cdef list _ngrams(list seq, Py_ssize_t n):
    cdef Py_ssize_t i, m = len(seq)
    return [tuple(seq[i:i + n]) for i in range(m - n + 1)]


def modified_precision(references, hypothesis, n):
    cdef dict max_counts = {}
    cdef Py_ssize_t cn = n
    counts = Counter(_ngrams(list(hypothesis), cn)) if len(hypothesis) >= n else Counter()
    for reference in references:
        reference_counts = Counter(_ngrams(list(reference), cn)) if len(reference) >= n else Counter()
        for ngram in counts:
            max_counts[ngram] = max(max_counts.get(ngram, 0), reference_counts[ngram])
    numerator = 0
    denominator = 0
    for ngram, count in counts.items():
        numerator += min(count, max_counts[ngram])
        denominator += count
    return Fraction(numerator, max(1, denominator), _normalize=False)
