"""Check that every compiled variant returns exactly the original's stems."""
import importlib
import pickle
import random
import sys
from pathlib import Path

BUILD = Path(__file__).resolve().parent / "build"
sys.path.insert(0, str(BUILD))
import porter_orig  # noqa: E402

VARIANTS = sys.argv[1:] or ["porter_cy", "porter_myc", "porter_llm"]
MODES = ["NLTK_EXTENSIONS", "MARTIN_EXTENSIONS", "ORIGINAL_ALGORITHM"]


def inputs():
    words = sorted(set(pickle.load(open(BUILD / "stem_calls.pkl", "rb"))))
    out = list(words) + [w.upper() for w in words] + [w.capitalize() for w in words]
    rng = random.Random(1234)
    alpha = "aeiouyy" + "bcdlstnrgmzwx" + "yyy"
    for _ in range(300_000):
        n = rng.choice([rng.randint(0, 12), rng.randint(0, 30), rng.randint(60, 100)])
        out.append("".join(rng.choice(alpha) for _ in range(n)))
    out += ["", "y", "yy", "yyy", "y" * 200, "a" * 70 + "ational", "café", "naïve", "straße", "ǅungla",
            "ΣΊΣΥΦΟΣ", "über", "résumés", "x́ing", "abc123ing", "😀ing", "ied", "dies", "skies", "flies",
            "generalizations", "oscillators", "agreed", "hopping", "conflated", "feudalism", "ﬁxing"]
    return out


def main():
    xs = inputs()
    print(f"{len(xs)} inputs x {len(MODES)} modes x 2 lowercase settings")
    ok = True
    for name in VARIANTS:
        mod = importlib.import_module(name)
        assert mod.__file__.endswith(".so"), mod.__file__
        bad = 0
        for mode in MODES:
            ref, got = porter_orig.PorterStemmer(mode), mod.PorterStemmer(mode)
            for low in (True, False):
                for x in xs:
                    a, b = ref.stem(x, low), got.stem(x, low)
                    if a != b or type(a) is not type(b):
                        bad += 1
                        if bad <= 5:
                            print(f"  {name} MISMATCH mode={mode} lower={low} {x!r}: {a!r} != {b!r}")
        print(f"{name:12s} mismatches: {bad}")
        ok &= bad == 0
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
