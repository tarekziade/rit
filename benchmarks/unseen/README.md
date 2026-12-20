# Unseen libraries

Four workloads over libraries RiT was not developed against, used to check that `rit tune` finds
work on its own, without `--only` (RESEARCH.md §4.18):

| script | library | what it does |
|---|---|---|
| `td.py` | textdistance 4.6 (pure-Python algorithms) | pairwise Levenshtein, Jaro-Winkler, LCS and Damerau-Levenshtein over 1,200 words |
| `nxw.py` | networkx 3.7 | betweenness, clustering, triangles, all-pairs BFS and core numbers on a 2,500-node graph |
| `sqlw.py` | sqlparse 0.6 | format and split 4,000 SQL statements |
| `dfl.py` | difflib (standard library) | `SequenceMatcher` ratios and unified diffs over 500 pairs of 1,500-line documents |

```bash
pip install textdistance networkx sqlparse
rit config set provider claude && rit config set allow_remote true
for f in td nxw sqlw dfl; do rit tune $f.py; done
```

Results are in `results.json`.

`upstream/` holds the `rit suggest --upstream` reports for `td.py`, `nxw.py` and `dfl.py`: plain-Python
changes to propose to the libraries, checked on recorded inputs and against each library's own test
suite (RESEARCH.md §4.19).
