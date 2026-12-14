"""Subclasses in another module: they override the hooks the inherited Scorer.score calls."""
from cyscorer_base import Scorer


class VowelScorer(Scorer):
    def __init__(self, weight=2):
        self.weight = weight
        self.vowels = frozenset("aeiou")

    def _prep(self, item):
        return item.strip().lower()

    def _item_score(self, item):
        n = 0
        for ch in item:
            if ch in self.vowels:
                n += self.weight
        return n


class LoudVowelScorer(VowelScorer):
    def _prep(self, item):
        return item.upper()
