"""Base class (sacrebleu Metric-like): the hot loop lives on the base, per-item hooks on subclasses."""

SLACK = 1


def _clip(n, hi):
    return n if n < hi else hi


class Scorer:
    max_per_item = 1000

    def score(self, items):
        total = 0
        for it in items:
            total += self._item_score(self._prep(it))
        return _clip(total, self.max_per_item * len(items) + SLACK)

    def _prep(self, item):
        raise NotImplementedError

    def _item_score(self, item):
        raise NotImplementedError
