"""Cython-backend test workload: a base-class method only ever called on subclasses."""
import sys

from cyscorer_impl import LoudVowelScorer, VowelScorer


def main(n):
    s, loud = VowelScorer(), LoudVowelScorer(3)
    lines = [" The quick brown fox ", "jumps over", "EVERY lazy dog", "", "ÉLÉPHANT naïve"] * 4
    total = 0
    for i in range(n):
        total += s.score(lines[: 5 + i % 15])
    print(total, loud.score(lines), s.score([]), VowelScorer(10**17).score(["aeiou"] * 50))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
