"""End-to-end: profile -> optimise (hand-written Rust via the manual provider) ->
transparent substitution, guards, rejection and runtime deoptimisation."""

import json
import subprocess
import sys

from conftest import REPO, rit

from rust_in_time import cache


def python_out(script, *args):
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, cwd=REPO).stdout


def test_cost_model_declines(rit_home):
    """At a short horizon, a 40 ms/run saving does not pay for build + validation."""
    script = REPO / "examples" / "primes.py"
    rit("profile", str(script), "20000")
    rit("optimize", str(script), "--provider", f"manual:{REPO / 'examples' / 'manual'}", "--strategies", "literal",
        env={"RIT_FUTURE_RUNS": "5"})
    assert not [m for m in cache.all_entries() if m["qualname"] == "count_primes"]
    r = rit("report", str(script), env={"RIT_FUTURE_RUNS": "5"})
    assert "not worth it" in r.stdout


def test_primes_end_to_end(rit_home):
    script = REPO / "examples" / "primes.py"
    rit("profile", str(script), "20000")
    p = rit("optimize", str(script), "--provider", f"manual:{REPO / 'examples' / 'manual'}", "--strategies", "literal")
    entries = [m for m in cache.all_entries() if m["qualname"] == "count_primes"]
    assert entries and entries[0]["status"] == "active", p.stderr
    assert entries[0]["validation"]["counts"]["checked"] > 20
    out = rit("run", str(script), "20000", env={"RIT_STATS": "1", "RIT_QUIET": ""})
    assert out.stdout == python_out(script, "20000")
    assert "5 native" in out.stderr, out.stderr
    # Other inputs (different from the profiled ones) give identical results.
    for n in ("0", "3", "7919"):
        assert rit("run", str(script), n).stdout == python_out(script, n)


def test_semantics_helpers_validate_against_cpython(rit_home):
    script = REPO / "tests" / "data" / "semantics.py"
    rit("profile", str(script), env={"RIT_MIN_SHARE": "0", "RIT_MIN_SECONDS": "0"})
    rit("optimize", str(script), "--provider", f"manual:{REPO / 'tests' / 'manual'}", "--strategies", "literal",
        "--max-candidates", "10", "--only", "int_ops,float_ops,fsum,words,lookup",
        env={"RIT_MIN_SHARE": "0", "RIT_MIN_SECONDS": "0", "RIT_MIN_SPEEDUP": "0"})
    by_name = {m["qualname"]: m for m in cache.all_entries() if m["file"] == str(script)}
    for name in ("int_ops", "float_ops", "fsum", "words", "lookup"):
        assert name in by_name, f"{name} not optimised: {sorted(by_name)}"
        assert by_name[name]["status"] == "active", (name, by_name[name].get("reason"))
    out = rit("run", str(script))
    assert out.stdout == python_out(script)


def test_wrong_implementation_is_rejected(rit_home):
    script = REPO / "tests" / "data" / "semantics.py"
    for m in cache.all_entries():
        if m["qualname"] == "fsum":
            cache.remove(m["key"])
    rit("optimize", str(script), "--provider", f"manual:{REPO / 'tests' / 'manual_wrong'}", "--strategies",
        "literal", "--only", "fsum",
        env={"RIT_MIN_SHARE": "0", "RIT_MIN_SECONDS": "0", "RIT_FUTURE_RUNS": "100000000", "RIT_MIN_SPEEDUP": "0"})
    m = next(m for m in cache.all_entries() if m["qualname"] == "fsum")
    assert m["status"] == "rejected"
    v = json.loads((cache.entry_dir(m["key"]) / "candidates" / "literal-3" / "validation.json").read_text())
    assert not v["correct"] and v["failures"]


def test_shadow_execution_deoptimises_wrong_native(rit_home):
    script = REPO / "tests" / "data" / "shadow.py"
    rit("profile", str(script))
    rit("optimize", str(script), "--provider", f"manual:{REPO / 'tests' / 'manual_wrong'}", "--strategies", "literal",
        "--only", "tri")
    m = next(m for m in cache.all_entries() if m["qualname"] == "tri")
    assert m["status"] == "active", "the planted bug should be invisible to validation"
    # Shadow every call: the bad answer is detected, the Python result is returned,
    # and the entry is deoptimised (persistently).
    out = rit("run", str(script), env={"RIT_SHADOW_FIRST": "100000", "RIT_SHADOW_FIRST_MAX_US": "1e9",
                                       "RIT_QUIET": ""})
    assert out.stdout == python_out(script)
    assert "deopt" in out.stderr
    assert cache.load_meta(m["key"])["status"] == "deopt"
    assert rit("run", str(script)).stdout == python_out(script)


def test_guards_fall_back_on_unexpected_types(rit_home, tmp_path):
    from rust_in_time import runtime

    runtime._INDEX = None
    script = REPO / "examples" / "primes.py"
    e = next(m for m in cache.all_entries() if m["qualname"] == "count_primes" and m["status"] == "active")
    ns = {}
    exec(compile("def count_primes(limit):\n    return ('py', limit)\n", "x", "exec"), ns)
    f = runtime.install(ns["count_primes"], (e["key"],))
    assert f is not ns["count_primes"]
    assert f(10) == 4                           # native
    assert f(True) == ("py", True)              # bool is not int: Python
    assert f(10.0) == ("py", 10.0)              # float: Python
    assert f(2**70) == ("py", 2**70)            # beyond i64: Python
    assert f(limit=10) == ("py", 10)            # keywords: Python
    st = dict(runtime.ACTIVE[-1][2].stats())
    assert st["native_ok"] >= 1 and st["guard_fallbacks"] == 4
