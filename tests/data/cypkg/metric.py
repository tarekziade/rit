"""A method calling a helper imported from a sibling module, and a staticmethod (sacrebleu CHRF-like)."""
from .ngrams import char_ngrams


class Overlap:
    def __init__(self, order=3):
        self.order = order

    @staticmethod
    def _match(h, r):
        m = 0
        for g, c in h.items():
            if g in r:
                m += min(c, r[g])
        return m

    def score(self, hyp, ref):
        hs = char_ngrams(hyp, self.order)
        rs = char_ngrams(ref, self.order)
        stats = []
        for h, r in zip(hs, rs):
            stats.append(self._match(h, r))
        return stats
