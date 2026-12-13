"""Time the Porter stemmer variants on the recorded stemmed-ROUGE call stream, then
end to end (benchmarks/ml/rouge_lead3.py --stemmer with the stemmer class swapped).

    python bench.py stem            # per-variant stemming time, min of N
    python bench.py e2e VARIANT     # one end-to-end ROUGE run with VARIANT (prints wall time)
"""
import functools
import importlib
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
sys.path.insert(0, str(BUILD))
VARIANTS = ["python", "python+memo", "porter_cy", "porter_myc", "porter_llm", "porter_safe"]


def stemmer_class(variant):
    if variant in ("python", "python+memo"):
        from nltk.stem.porter import PorterStemmer
        if variant == "python":
            return PorterStemmer

        class Memo(PorterStemmer):  # reference only: caching, not compilation
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.stem = functools.lru_cache(maxsize=None)(super().stem)
        return Memo
    return importlib.import_module(variant).PorterStemmer


def bench_stem(repeats=5):
    calls = pickle.load(open(BUILD / "stem_calls.pkl", "rb"))
    res = {}
    for v in VARIANTS:
        cls = stemmer_class(v)
        best = float("inf")
        for _ in range(repeats):
            st = cls()  # fresh instance (fresh memo) per repeat
            stem = st.stem
            t0 = time.perf_counter()
            for w in calls:
                stem(w)
            best = min(best, time.perf_counter() - t0)
        res[v] = best
        print(f"{v:12s} {best:7.3f}s  {res['python'] / best:6.1f}x  ({best / len(calls) * 1e9:.0f} ns/call)")
    return res


def e2e(variant):
    from nltk.stem import porter
    porter.PorterStemmer = stemmer_class(variant)
    sys.path.insert(0, str(HERE.parent / "ml"))
    sys.argv = ["rouge_lead3.py", "--stemmer"]
    import rouge_lead3
    t0 = time.perf_counter()
    rouge_lead3.main()
    print(f"WALL {time.perf_counter() - t0:.3f}")


def bench_e2e(rounds=3):
    walls = {v: [] for v in VARIANTS}
    outputs = {}
    for _ in range(rounds):  # interleaved
        for v in VARIANTS:
            p = subprocess.run([sys.executable, __file__, "e2e", v], capture_output=True, text=True, check=True)
            lines = p.stdout.strip().splitlines()
            walls[v].append(float(lines[-1].split()[1]))
            outputs.setdefault(v, "\n".join(lines[:-1]))
    import statistics
    for v in VARIANTS:
        med = statistics.median(walls[v])
        same = outputs[v] == outputs["python"]
        print(f"{v:12s} median {med:6.2f}s  {statistics.median(walls['python']) / med:5.2f}x  "
              f"scores identical: {same}")
    return walls, outputs


if __name__ == "__main__":
    if sys.argv[1] == "stem":
        r = bench_stem()
        (BUILD / "bench_stem.json").write_text(json.dumps(r, indent=2))
    elif sys.argv[1] == "e2e":
        e2e(sys.argv[2])
    elif sys.argv[1] == "e2e-all":
        w, o = bench_e2e()
        (BUILD / "bench_e2e.json").write_text(json.dumps({"walls": w, "outputs": o}, indent=2))
