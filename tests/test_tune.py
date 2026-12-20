"""`rit tune`: each round profiles with the previous rounds' natives installed."""
import json
import subprocess
import sys

from conftest import REPO, rit

from rust_in_time import cache


def test_tune_reaches_the_second_hotspot(rit_home):
    script = REPO / "tests" / "data" / "two_hot.py"
    env = {"RIT_PROVIDER": f"manual:{REPO / 'tests' / 'manual'}", "RIT_STRATEGIES": "literal",
           "RIT_MAX_CANDIDATES": "1", "RIT_TUNE_ROUNDS": "4", "RIT_MIN_SECONDS": "0"}
    rit("tune", str(script), env=env)
    pd = next(p for p in (rit_home / "profiles").iterdir() if (p / "tune.json").exists())
    rounds = json.loads((pd / "tune.json").read_text())
    # One function per round (the cap is 1), the dominant one first, then a round that finds nothing.
    assert [r["new_active"] for r in rounds] == [["collatz_steps"], ["digit_sum"], []]
    n = [r["natives_installed"] for r in rounds]  # the test session shares one cache
    assert [b - a for a, b in zip(n, n[1:])] == [1, 1]
    assert (pd / "profile.before-round2.json").exists()
    assert {m["qualname"] for m in cache.all_entries() if m.get("status") == "active"} >= {"collatz_steps", "digit_sum"}
    want = subprocess.run([sys.executable, str(script)], capture_output=True, text=True).stdout
    assert rit("run", str(script)).stdout == want
