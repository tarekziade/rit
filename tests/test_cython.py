"""Cython backend: scanner policy, and end to end on a method (manual provider, no LLM)."""

import subprocess
import sys

import pytest
from conftest import REPO, rit

from rust_in_time import cache
from rust_in_time.cython_backend import scan

pytest.importorskip("Cython")

OK = "def rit_impl(x):\n    return x\n"


@pytest.mark.parametrize("snippet", [
    "cdef int* p = NULL",
    "cdef int f(double *x):\n    return 0",
    "from cpython.mem cimport PyMem_Malloc",
    "from libc.stdlib cimport malloc",
    "# cython: boundscheck=False",
    "@cython.boundscheck(False)\ndef g(): pass",
    "cdef int y = 0\ncdef long z = <long>&y",
    "cdef int h(int a) noexcept:\n    return a",
    "with nogil:\n    pass",
    "cdef extern from 'x.h':\n    pass",
    "import os",
    "def dispatch(x): pass",
])
def test_scanner_rejects(snippet):
    assert scan(OK + snippet + "\n")


@pytest.mark.parametrize("snippet", [
    "from libc.math cimport sqrt",
    "from array import array\ncdef long long[:] a = array('q', [0]) * 10",
    "cdef long long k = 3 * 4",
    "cdef Py_UCS4 ch = 'a'",
    "s = '# cython: boundscheck=False'",
])
def test_scanner_accepts(snippet):
    assert scan(OK + snippet + "\n") == []


def python_out(script, *args):
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, cwd=REPO).stdout


ENV = {"RIT_MIN_SHARE": "0", "RIT_MIN_SECONDS": "0", "RIT_MIN_SPEEDUP": "0"}


def test_wrong_method_is_rejected(rit_home):
    script = REPO / "tests" / "data" / "cymethods.py"
    rit("profile", str(script), env=ENV)
    rit("optimize", str(script), "--provider", f"manual:{REPO / 'tests' / 'manual_cy_wrong'}",
        "--strategies", "cython", "--only", "Syllabifier.count", env=ENV)
    es = [m for m in cache.all_entries() if m["qualname"] == "Syllabifier.count"]
    assert es and es[0]["status"] == "rejected", es
    for m in es:
        cache.remove(m["key"])


def test_method_end_to_end(rit_home):
    script = REPO / "tests" / "data" / "cymethods.py"
    rit("profile", str(script), env=ENV)
    p = rit("optimize", str(script), "--provider", f"manual:{REPO / 'tests' / 'manual_cy'}",
            "--strategies", "cython", "--only", "Syllabifier.count", env=ENV)
    es = [m for m in cache.all_entries() if m["qualname"] == "Syllabifier.count"]
    assert es and es[0]["status"] == "active", (p.stderr, es and es[0].get("reason"))
    assert es[0]["backend"] == "cython" and es[0]["kind"] == "method"
    assert es[0]["validation"]["counts"]["checked"] > 20
    out = rit("run", str(script), env={"RIT_STATS": "1", "RIT_QUIET": ""})
    assert out.stdout == python_out(script)
    assert "Syllabifier.count" in out.stderr and " native" in out.stderr, out.stderr
    # The Loud subclass overrides _is_vowel: its calls must take the original path (guard).
    assert "guard fallbacks" in out.stderr and " 0 guard fallbacks" not in out.stderr, out.stderr


def _subclass_workload(tmp_path):
    for f in ("cysubclass.py", "cyscorer_base.py", "cyscorer_impl.py"):
        (tmp_path / f).write_text((REPO / "tests" / "data" / f).read_text())
    return tmp_path / "cysubclass.py"


def test_subclass_specialisation(rit_home, tmp_path):
    """Scorer.score is defined on a base class (one module) and only called on subclasses (another
    module) that override the hooks it calls: it is specialised for the observed VowelScorer."""
    script = _subclass_workload(tmp_path)
    rit("profile", str(script), env=ENV)
    p = rit("optimize", str(script), "--provider", f"manual:{REPO / 'tests' / 'manual_cy'}",
            "--strategies", "cython", "--only", "VowelScorer.score", env=ENV)
    es = [m for m in cache.all_entries() if m["qualname"] == "VowelScorer.score"]
    assert es and es[0]["status"] == "active", (p.stderr, es and es[0].get("reason"))
    e = es[0]
    assert e["specialized_from"] == "Scorer.score" and e["file"].endswith("cyscorer_impl.py")
    assert [ly["class"] for ly in e["layers"]] == ["Scorer"] and e["layers"][0]["deps"] == ["_clip"]
    expected = python_out(script)
    out = rit("run", str(script), env={"RIT_STATS": "1", "RIT_QUIET": ""})
    assert out.stdout == expected
    assert "VowelScorer.score" in out.stderr and " native" in out.stderr, out.stderr
    # LoudVowelScorer (a subclass of VowelScorer overriding _prep) keeps the original path.
    assert "guard fallbacks" in out.stderr and " 0 guard fallbacks" not in out.stderr, out.stderr

    # Changing the base class (another module than the one the unit is installed in) disables it.
    base = tmp_path / "cyscorer_base.py"
    base.write_text(base.read_text().replace("max_per_item = 1000", "max_per_item = 7"))
    expected = python_out(script)
    out = rit("run", str(script), env={"RIT_STATS": "1", "RIT_QUIET": ""})
    assert out.stdout == expected
    assert "Scorer changed since optimisation" in out.stderr, out.stderr
    for m in es:
        cache.remove(m["key"])


def test_cross_module_helper_and_staticmethod(rit_home, tmp_path):
    """Overlap.score calls char_ngrams, imported from a sibling module, and a staticmethod."""
    import shutil
    shutil.copytree(REPO / "tests" / "data" / "cypkg", tmp_path / "cypkg")
    (tmp_path / "cyngram.py").write_text((REPO / "tests" / "data" / "cyngram.py").read_text())
    script = tmp_path / "cyngram.py"
    rit("profile", str(script), env=ENV)
    p = rit("optimize", str(script), "--provider", f"manual:{REPO / 'tests' / 'manual_cy'}",
            "--strategies", "cython", "--only", "Overlap.score", env=ENV)
    es = [m for m in cache.all_entries() if m["qualname"] == "Overlap.score"]
    assert es and es[0]["status"] == "active", (p.stderr, es and es[0].get("reason"))
    e = es[0]
    assert [(b["alias"], b["target_module"]) for b in e["bindings"]] == [("char_ngrams", "cypkg.ngrams")]
    assert e["external"][0]["deps"] == ["char_ngrams"] and e["external"][0]["constants"] == {"MIN_N": 1}
    expected = python_out(script)
    out = rit("run", str(script), env={"RIT_STATS": "1", "RIT_QUIET": ""})
    assert out.stdout == expected
    assert "Overlap.score" in out.stderr and " native" in out.stderr and "0 native" not in out.stderr, out.stderr

    # A change to the bundled helper's module (not the module the unit is installed in) disables it.
    ng = tmp_path / "cypkg" / "ngrams.py"
    ng.write_text(ng.read_text().replace("max_n + 1", "max_n + 1 + 0"))
    out = rit("run", str(script), env={"RIT_STATS": "1", "RIT_QUIET": ""})
    assert out.stdout == expected
    assert "helpers in cypkg.ngrams changed" in out.stderr, out.stderr
    ng.write_text(ng.read_text().replace("max_n + 1 + 0", "max_n + 1").replace("MIN_N = 1", "MIN_N = 2"))
    out = rit("run", str(script), env={"RIT_STATS": "1", "RIT_QUIET": ""})
    assert out.stdout == python_out(script)
    assert "constants of cypkg.ngrams changed (MIN_N)" in out.stderr, out.stderr
    for m in es:
        cache.remove(m["key"])


def test_benchmark_against_installed_helpers(rit_home, tmp_path):
    """A unit whose helper RiT already serves natively is timed against that installed state,
    not against pure Python (a unit bundling a native helper can look fast and add nothing)."""
    import shutil
    shutil.copytree(REPO / "tests" / "data" / "cypkg", tmp_path / "cypkg")
    (tmp_path / "cyngram.py").write_text((REPO / "tests" / "data" / "cyngram.py").read_text())
    script = tmp_path / "cyngram.py"
    rit("profile", str(script), env=ENV)
    manual = f"manual:{REPO / 'tests' / 'manual_cy'}"
    p = rit("optimize", str(script), "--provider", manual, "--strategies", "cython", "--only", "char_ngrams", env=ENV)
    helper = [m for m in cache.all_entries() if m["qualname"] == "char_ngrams"]
    assert helper and helper[0]["status"] == "active", (p.stderr, helper and helper[0].get("reason"))
    assert not helper[0]["bench"]["installed_baseline"]
    p = rit("optimize", str(script), "--provider", manual, "--strategies", "cython", "--only", "Overlap.score", env=ENV)
    unit = [m for m in cache.all_entries() if m["qualname"] == "Overlap.score"]
    assert unit and unit[0]["status"] == "active", (p.stderr, unit and unit[0].get("reason"))
    b = unit[0]["bench"]
    assert b["installed_baseline"] == ["char_ngrams"], b
    assert b["baseline_seconds"] < b["python_seconds"] and b["speedup"] < b["speedup_vs_python"], b
    out = rit("run", str(script), env={"RIT_STATS": "1", "RIT_QUIET": ""})
    assert out.stdout == python_out(script)
    for m in helper + unit:
        cache.remove(m["key"])


def test_cache_filling_argument_end_to_end(rit_home):
    """degree_span reads g.adj, a functools.cached_property: the first call adds it to the graph. A
    change that a second call does not repeat is accepted if the candidate leaves the same state."""
    script = REPO / "tests" / "data" / "cycache.py"
    rit("profile", str(script), env=ENV)
    p = rit("optimize", str(script), "--provider", f"manual:{REPO / 'tests' / 'manual_cy'}",
            "--strategies", "cython", "--only", "degree_span", env=ENV)
    es = [m for m in cache.all_entries() if m["qualname"] == "degree_span"]
    assert es and es[0]["status"] == "active", (p.stderr, es and es[0].get("reason"))
    assert es[0]["validation"]["counts"].get("idempotent_state_changes", 0) > 0
    assert rit("run", str(script)).stdout == python_out(script)


def test_stored_function_end_to_end(rit_home):
    """Matcher.count calls self.eq, which holds the staticmethod _same (with *args) unless the caller
    passed its own: the native version runs only while self.eq is that very function."""
    script = REPO / "tests" / "data" / "cystored.py"
    rit("profile", str(script), env=ENV)
    p = rit("optimize", str(script), "--provider", f"manual:{REPO / 'tests' / 'manual_cy'}",
            "--strategies", "cython", "--only", "Matcher.count", env=ENV)
    es = [m for m in cache.all_entries() if m["qualname"] == "Matcher.count"]
    assert es and es[0]["status"] == "active", (p.stderr, es and es[0].get("reason"))
    assert [x["attr"] for x in es[0]["stored"]] == ["eq"] and es[0]["stored"][0]["qualname"] == "Matcher._same"
    out = rit("run", str(script), env={"RIT_STATS": "1", "RIT_QUIET": ""})
    assert out.stdout == python_out(script)
    line = next(ln for ln in out.stderr.splitlines() if "Matcher.count:" in ln)
    assert " 0 native" not in line and " 1 guard fallbacks" in line, line  # the lambda instance
