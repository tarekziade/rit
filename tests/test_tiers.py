"""Size tiers: the plan, the size measure, the Cython size limit, and the whole chain end to end."""
import importlib.util
import json
import subprocess
import sys

import pytest
from conftest import REPO, rit

from rust_in_time import cache, tiers


class MyList(list):
    def __len__(self):  # never called by the size measure
        raise AssertionError("user __len__ called")


def test_input_size_counts_exact_builtins_only():
    assert tiers.input_size(["abc", [1, 2], (1,), {1: 2}, 7, 2.5]) == 3 + 2 + 1 + 1
    assert tiers.input_size([MyList([1, 2, 3])]) == 0


def test_scaled_inputs_repeat_sequences_of_the_largest():
    s = [[["a", "b"], 3], [["a"], 1], [["a", "b", "c"], 2]]
    out = tiers.scaled_inputs(s, factors=(2,), bases=1)
    assert out == [[["a", "b", "c"] * 2, 2]]


def test_spread_keeps_small_and_large():
    s = [[list(range(n))] for n in range(100)]
    got = [len(x[0]) for x in tiers.spread(s, n=5)]
    assert got[0] == 0 and got[-1] == 99 and len(got) == 5


def test_plan_split_inside_recorded_sizes():
    sizes = [10, 20, 400, 800]
    times = {"dp": [1, 2, 40, 80], "bits": [3, 4, 5, 6]}
    p = tiers.plan(sizes, times, [], {}, best="bits")
    assert [t["strategy"] for t in p["tiers"]] == ["dp", "bits"] and p["tiers"][0]["max_size"] == 20
    assert p["recorded_gain"] > 0.05


def test_plan_tail_beyond_recorded_sizes():
    sizes = [10, 20]
    times = {"dp": [1.0, 2.0], "bits": [1.1, 2.1]}
    p = tiers.plan(sizes, times, [80, 320], {"dp": [16, 250], "bits": [3, 6]}, best="dp")
    assert [t["strategy"] for t in p["tiers"]] == ["dp", "bits"] and p["tiers"][0]["max_size"] == 20


def test_plan_keeps_single_candidate_without_clear_gain():
    sizes = [10, 20]
    times = {"dp": [1.0, 2.0], "bits": [1.02, 2.02]}
    assert tiers.plan(sizes, times, [80], {"dp": [10], "bits": [9]}, best="dp") is None  # tail < 1.5x
    assert tiers.plan(sizes, times, [], {}, best="dp") is None
    assert tiers.plan(sizes, {"dp": [1.0, 2.0]}, [], {}, best="dp") is None  # one candidate


def test_cython_dispatcher_declines_above_max_size(tmp_path):
    pytest.importorskip("Cython")
    from rust_in_time import cython_backend as cb

    src = "def rit_impl(xs):\n    return len(xs) * 10\n"
    disp = cb.dispatcher_source(["xs"], {}, ["list[int]"], False)
    br = cb.build(src + disp, "rit_cy_tiertest", tmp_path)
    assert br.ok, br.log
    spec = importlib.util.spec_from_file_location("rit_cy_tiertest", br.so_path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.set_fallback(lambda xs: -1)
    m.set_max_size(3)
    assert m.dispatch([1, 2, 3]) == 30
    assert m.dispatch([1, 2, 3, 4]) == -1
    assert m.stats()["size_declines"] == 1
    m.set_max_size(None)
    assert m.dispatch([1, 2, 3, 4]) == 40
    # In a tier chain the fallback is the next tier; shadow checks compare against the reference.
    m.set_comparator(lambda a, b: a == b)
    m.set_reference(lambda xs: len(xs) * 10)
    m.set_shadow(100, 1)
    assert m.dispatch([1, 2]) == 20
    assert m.stats()["shadow_checks"] >= 1 and not m.stats()["disabled"]


def test_tiers_end_to_end(rit_home):
    """Two candidates: the table DP wins on short inputs, bit-parallel on long ones (17x at 1,024
    tokens when measured). RiT keeps both as size tiers, the DP outside, and routes inputs larger
    than its limit to the bit-parallel tier in native code, with the same output as Python."""
    script = REPO / "tests" / "data" / "lcs.py"
    rit("profile", str(script))
    rit("optimize", str(script), "--provider", f"manual:{REPO / 'tests' / 'manual'}",
        "--strategies", "literal,optimized")
    m = next(m for m in cache.all_entries() if m["qualname"] == "lcs_length")
    assert m["status"] == "active"
    assert len(m.get("tiers", [])) == 2, m.get("reason")
    measured = json.loads((cache.entry_dir(m["key"]) / "tiers.json").read_text())
    assert measured["disagreements"] == 0 and measured["scaled_sizes"]
    outer, inner = m["tiers"]
    assert (outer["strategy"], inner["strategy"]) == ("literal", "optimized"), m["tier_plan"]
    assert outer["max_size"] in measured["sizes"] and inner["max_size"] is None
    want = subprocess.run([sys.executable, str(script), "8"], capture_output=True, text=True).stdout
    r = rit("run", str(script), "8", env={"RIT_STATS": "1", "RIT_QUIET": ""})
    assert r.stdout == want
    assert "size declines" in r.stderr, r.stderr
    r1 = rit("run", str(script))
    assert r1.stdout == subprocess.run([sys.executable, str(script)], capture_output=True, text=True).stdout
