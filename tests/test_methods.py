"""Method what-if analysis (tier 1): recorder capture + classification."""

import importlib.util
import sys
import textwrap

from rust_in_time.candidates import module_facts
from rust_in_time.config import Settings
from rust_in_time.methods import method_whatif, summarize
from rust_in_time.profiler import Profile

SRC = '''
import math


class Scorer:
    LIMIT = 3                      # class-level constant

    def __init__(self, weights, name):
        self.weights = weights     # list[float]
        self.name = name           # str
        self.calls = 0
        self.helper = object()     # foreign state

    def _norm(self, x):
        return x / self.LIMIT

    def score(self, xs):           # reads plain state + same-class helper: eligible
        total = 0.0
        for i, x in enumerate(xs):
            total += self.weights[i % len(self.weights)] * self._norm(x)
        return math.sqrt(total * total)

    def count(self, xs):           # writes self: tier 2
        self.calls += 1
        return len(xs)

    def me(self, xs):              # self escapes
        return describe(self, len(xs))

    def foreign(self, xs):         # foreign state
        return len(xs) if self.helper else 0

    def grow(self, x):             # in-place mutation of read state
        self.weights.append(x)
        return len(self.weights)

    @property
    def size(self):
        return len(self.weights)


def describe(obj, n):
    return n


def main():
    s = Scorer([0.5, 1.5, 2.0], "s")
    out = 0.0
    for _ in range(300):
        xs = list(range(50))
        out += s.score(xs) + s.count(xs) + s.me(xs) + s.foreign(xs) + s.size
    s.grow(1.0)
    return out
'''


def test_method_whatif_classifies(tmp_path):
    p = tmp_path / "scorer_mod.py"
    p.write_text(textwrap.dedent(SRC))
    module_facts.cache_clear()
    spec = importlib.util.spec_from_file_location("scorer_mod", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scorer_mod"] = mod
    try:
        with Profile() as prof:
            spec.loader.exec_module(mod)
            mod.main()
        profile, _ = prof.collect({"path": str(p)})
    finally:
        sys.modules.pop("scorer_mod", None)
    profile["functions"] = [r for r in profile["functions"] if r["file"] == str(p)]
    verdicts = {v.qualname: v for v in method_whatif(profile, Settings())}

    score = verdicts["Scorer.score"]
    assert score.category == "eligible", score.reasons
    assert score.lifted == {"weights": "list[float]"}
    assert score.deps == ["_norm"]
    assert score.candidate.signature == ["list[float]", "list[int]"]
    assert verdicts["Scorer._norm"].category == "eligible", verdicts["Scorer._norm"].reasons
    assert verdicts["Scorer.count"].category == "self_mutated"
    assert verdicts["Scorer.me"].category == "self_escapes"
    assert verdicts["Scorer.foreign"].category == "foreign_state"
    assert verdicts["Scorer.grow"].category == "self_mutated"
    assert verdicts["Scorer.size"].category == "decorated"

    text = "\n".join(summarize(list(verdicts.values()), profile))
    assert "tier-1 eligible" in text and "Scorer.score" in text
