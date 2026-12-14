"""Cython-backend test workload: cross-module helper bundling and staticmethods."""
import sys

from cypkg.metric import Overlap


def main(n):
    m = Overlap()
    pairs = [("the cat sat on the mat", "a cat sat on a mat"), ("élan vital", "elan vital"),
             ("", "abc"), ("aaaa aaaa", "aa")]
    tot = [0, 0, 0]
    for i in range(n):
        h, r = pairs[i % len(pairs)]
        for k, v in enumerate(m.score(h + " x" * (i % 7), r)):
            tot[k] += v
    print(tot, m.score("", "abc"), Overlap(5).score("abcdef", "bcdefg"))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
