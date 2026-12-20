"""String similarity with textdistance's pure-Python algorithms (dedup-style pairwise scoring)."""
import random

import textdistance as td

random.seed(0)
ALPH = "abcdefghijklmnopqrstuvwxyz"
words = ["".join(random.choice(ALPH[:8]) for _ in range(random.randint(4, 14))) for _ in range(1200)]
lev = td.Levenshtein(external=False)
jw = td.JaroWinkler(external=False)
lcs = td.LCSStr(external=False)
dl = td.DamerauLevenshtein(external=False)
tot = [0.0, 0.0, 0.0, 0.0]
for i in range(len(words)):
    for j in range(i + 1, min(i + 40, len(words))):
        a, b = words[i], words[j]
        tot[0] += lev(a, b)
        tot[1] += jw(a, b)
        tot[2] += len(lcs(a, b))
        tot[3] += dl(a, b)
print([round(x, 6) for x in tot])
