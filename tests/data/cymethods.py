"""Cython-backend test workload: a method reading object state, plus a subclass override."""
import sys

VOWELS = "aeiouy"


class Syllabifier:
    def __init__(self, min_len=3):
        self.vowels = frozenset(VOWELS)
        self.min_len = min_len
        self.exceptions = {"the": 1, "every": 3, "people": 2}

    def _is_vowel(self, ch):
        return ch in self.vowels

    def count(self, word, floor=1):
        w = word.lower()
        if w in self.exceptions:
            return self.exceptions[w]
        if len(w) < self.min_len:
            return floor
        n = 0
        prev = False
        for ch in w:
            v = self._is_vowel(ch)
            if v and not prev:
                n += 1
            prev = v
        if w.endswith("e") and n > 1 and not w.endswith("le"):
            n -= 1
        return max(n, floor)


class Loud(Syllabifier):
    def _is_vowel(self, ch):
        return ch in "aeiou"


def main(n):
    s, loud = Syllabifier(), Loud()
    words = ("the quick brown fox jumps over every lazy dog while people "
             "sometimes celebrate unbelievable syllable counting algorithms").split()
    total = 0
    for i in range(n):
        for w in words:
            total += s.count(w + ("ing" if i % 3 == 0 else ""))
    print(total, sum(loud.count(w) for w in words), s.count("Rhythm"), s.count("ÉLÉPHANT"))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
