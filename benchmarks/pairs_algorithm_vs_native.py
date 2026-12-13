"""Separate the algorithm from the language for `pairs_with_sum`.

Four (five) variants, same inputs, each called through its Python entry point:

    python_quadratic   the original function (benchmarks/python/inversions.py)
    rust_literal       RiT's validated literal translation (still O(n^2))
    python_dense       the agent's algorithm, hand-written back in Python:
                       one pass, dense counting array over [min, max]
    python_dict        same one-pass idea with a dict (the idiomatic Python version)
    rust_optimized     RiT's validated optimized candidate (dense array or HashMap)

Inputs: the six lists the program itself builds (n = 3,000, values in [0, 2002]),
plus two scaling cases for the O(n) variants only.

    python benchmarks/pairs_algorithm_vs_native.py --entry RIT_HOME/entries/<id>
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks" / "python"))
from inversions import pairs_with_sum as python_quadratic  # noqa: E402
from rust_in_time.validator import load_extension, time_call  # noqa: E402


def python_dense(xs, target):
    if not xs:
        return 0
    lo, hi = min(xs), max(xs)
    seen = [0] * (hi - lo + 1)
    count = 0
    for x in xs:
        c = target - x
        if lo <= c <= hi:
            count += seen[c - lo]
        seen[x - lo] += 1
    return count


def python_dict(xs, target):
    seen = {}
    count = 0
    for x in xs:
        count += seen.get(target - x, 0)
        seen[x] = seen.get(x, 0) + 1
    return count


def load(entry: Path, strat: str):
    so = next((entry / "candidates" / f"{strat}-1" / "out").glob("*.so"))
    ext = load_extension(str(so), so.name.split(".")[0])
    ext.set_fallback(python_quadratic)
    ext.set_shadow(0, 0)
    return ext.dispatch


def bench(name, fns, inputs, reference):
    row = {"case": name, "n": len(inputs[0][0]), "inputs": len(inputs)}
    for label, fn in fns.items():
        assert [fn(*a) for a in inputs] == reference, label
        row[label + "_us"] = sum(time_call(fn, a) for a in inputs) / len(inputs) * 1e6
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry", required=True)
    ap.add_argument("--out", default=str(ROOT / "benchmarks/results/pairs_algorithm_vs_native.json"))
    a = ap.parse_args()
    entry = Path(a.entry)
    rust_literal, rust_optimized = load(entry, "literal"), load(entry, "optimized")

    program = [([(i * 7919 + s * 104729) % 2003 for i in range(3000)], 2003) for s in range(6)]
    ref = [python_quadratic(*x) for x in program]
    rows = [bench("program inputs", {
        "python_quadratic": python_quadratic, "rust_literal": rust_literal,
        "python_dense": python_dense, "python_dict": python_dict,
        "rust_optimized": rust_optimized}, program, ref)]

    rng = random.Random(0)
    big = [([(i * 7919 + s * 104729) % 2003 for i in range(300_000)], 2003) for s in range(3)]
    wide = [([rng.randrange(-10**12, 10**12) for _ in range(300_000)], 7) for _ in range(3)]
    for w in wide:  # make sure some pairs exist
        w[0][:1000] = [v for x in range(500) for v in (x, 7 - x)]
    for name, inputs, fns in (
        ("n=300k, narrow range (dense path)", big,
         {"python_dense": python_dense, "python_dict": python_dict, "rust_optimized": rust_optimized}),
        ("n=300k, values in +/-1e12 (hash path)", wide,
         {"python_dict": python_dict, "rust_optimized": rust_optimized}),
    ):
        rows.append(bench(name, fns, inputs, [python_dict(*x) for x in inputs]))

    for r in rows:
        print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()}))
    Path(a.out).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
