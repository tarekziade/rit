"""`rit suggest`: faster pure-Python versions of optimised functions, checked against the original."""

import json

from conftest import REPO, rit

from rust_in_time import cache
from rust_in_time.optimizer import _failure_feedback

SIEVE = """import math


def count_primes(limit):
    if limit < 3:
        return 0
    sieve = bytearray([1]) * limit
    sieve[0] = sieve[1] = 0
    for i in range(2, math.isqrt(limit - 1) + 1):
        if sieve[i]:
            sieve[i * i::i] = bytes(len(range(i * i, limit, i)))
    return sum(sieve)
"""

# Off by one: counts primes <= limit instead of < limit.
WRONG = SIEVE.replace("bytearray([1]) * limit", "bytearray([1]) * (limit + 1)").replace(
    "range(i * i, limit, i)", "range(i * i, limit + 1, i)").replace("math.isqrt(limit - 1)", "math.isqrt(limit)")


def _entry():
    es = [m for m in cache.all_entries() if m["qualname"] == "count_primes" and m["status"] == "active"]
    assert es
    return es[0]


def _suggest(manual, *extra):
    return rit("suggest", str(REPO / "examples" / "primes.py"), "--provider", f"manual:{manual}",
               "--only", "count_primes", *extra)


def test_suggest_end_to_end(rit_home, tmp_path):
    script = REPO / "examples" / "primes.py"
    rit("profile", str(script), "20000")
    rit("optimize", str(script), "--provider", f"manual:{REPO / 'examples' / 'manual'}", "--strategies", "literal")
    e = _entry()
    manual = tmp_path / "py"
    manual.mkdir()

    # A wrong suggestion is rejected (after one repair round) and reported as such.
    (manual / "count_primes.py").write_text(WRONG)
    out = _suggest(manual, "--retry").stdout
    s = json.loads((cache.entry_dir(e["key"]) / "suggestion.json").read_text())
    assert s["status"] == "incorrect" and len(s["attempts"]) == 2, s
    assert "no suggestion passed the checks" in out

    # A model that declines.
    (manual / "count_primes.py").write_text("NO_PYTHON_IMPROVEMENT the work is per-number arithmetic.\n")
    out = _suggest(manual, "--retry").stdout
    assert "only compilation helps: the work is per-number arithmetic." in out

    # A correct sieve: checked, timed, reported with a diff against the original source.
    (manual / "count_primes.py").write_text(SIEVE)
    out = _suggest(manual, "--retry").stdout
    s = json.loads((cache.entry_dir(e["key"]) / "suggestion.json").read_text())
    assert s["status"] == "improved", s
    c = s["check"]
    assert c["counts"]["recorded"] >= 1 and c["counts"]["edge"] >= 5 and c["counts"]["hypothesis"] > 50, c
    assert c["bench"]["speedup"] > 5, c["bench"]
    assert "## `count_primes`:" in out and "-    for k in range(limit):" in out and "+    sieve = " in out
    assert "testing, not proof" in out

    # Cached: answered again without asking the provider (its file is gone).
    (manual / "count_primes.py").unlink()
    assert "## `count_primes`:" in _suggest(manual).stdout


def test_failure_feedback_keeps_recorded_values_private():
    """Edge-value inputs keep the other arguments of a recorded input: never shown unless shared."""
    res = {"failures": [
        {"origin": "recorded", "what": "result differs", "args_repr": "[SECRET1]", "expected": "1", "got": "2"},
        {"origin": "edge", "what": "result differs", "args_repr": "[SECRET2, 0]", "expected": "1", "got": "2"},
        {"origin": "hypothesis", "what": "result differs", "args_repr": "[7, 0]", "expected": "1", "got": "2"},
    ]}
    fb = _failure_feedback(res, share_inputs=False)
    assert "SECRET" not in fb and "[7, 0]" in fb
    assert "an edge value combined with a recorded input" in fb
    assert "SECRET2" in _failure_feedback(res, share_inputs=True)


def _git(d, *args):
    import subprocess

    subprocess.run(["git", "-C", str(d), *args], check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"})


def test_apply_writes_only_clean_validated_project_files(rit_home, tmp_path):
    import shutil
    import subprocess
    import sys

    proj = tmp_path / "proj"
    proj.mkdir()
    shutil.copy(REPO / "examples" / "primes.py", proj / "primes.py")
    _git(proj, "init", "-q")
    _git(proj, "add", "primes.py")
    _git(proj, "commit", "-q", "-m", "init")
    script = proj / "primes.py"
    rit("profile", str(script), "20000", cwd=proj)
    rit("optimize", str(script), "--provider", f"manual:{REPO / 'examples' / 'manual'}", "--strategies", "literal",
        cwd=proj)
    manual = tmp_path / "py"
    manual.mkdir()
    (manual / "count_primes.py").write_text(SIEVE)
    expected = subprocess.run([sys.executable, str(script), "20000"], capture_output=True, text=True).stdout

    def suggest(*extra):
        return rit("suggest", str(script), "--provider", f"manual:{manual}", "--only", "count_primes", "--apply",
                   *extra, cwd=proj).stdout

    # Uncommitted changes elsewhere in the file: refused.
    original = script.read_text()
    script.write_text(original + "\n# local edit\n")
    assert "not applied" in suggest() and "uncommitted changes" in script.read_text() + suggest()
    assert script.read_text() == original + "\n# local edit\n"
    script.write_text(original)

    # A threshold above the measured speedup: reported, not applied.
    out = suggest("--min-speedup", "1e9")
    assert script.read_text() == original and "## Applied" not in out

    # Clean and fast enough: written, still correct, and it runs.
    out = suggest("--min-speedup", "2")
    new = script.read_text()
    assert "## Applied" in out and "written to" in out, out
    assert "import math\n" in new and "sieve = bytearray" in new and "def is_prime(n):" in new
    assert new.index("import math") < new.index("def is_prime")  # imports go with the module's imports
    assert subprocess.run([sys.executable, str(script), "20000"], capture_output=True, text=True).stdout == expected

    # The function no longer matches what was validated: refused.
    _git(proj, "commit", "-q", "-am", "applied")
    assert "changed since it was validated" in suggest()


def test_patch_source_rules():
    from rust_in_time.candidates import node_hash
    from rust_in_time.suggest import is_local, patch_source

    src = '"""Doc."""\nimport os\n\nTABLE = 3\n\n\ndef f(x):\n    return x + TABLE\n\n\ndef main():\n    print(f(1))\n'
    import ast

    h = node_hash(next(n for n in ast.parse(src).body if getattr(n, "name", "") == "f"))
    new, why = patch_source(src, "f", h, "import os\nimport math\n\n\ndef _g(x):\n    return x\n\n\n"
                                         "def f(x):\n    return _g(x) + TABLE\n")
    assert why == "" and new.count("import os") == 1
    assert new.index("import math") < new.index("TABLE = 3") < new.index("def _g") < new.index("def f(x)")
    assert "def main():" in new
    assert patch_source(src, "f", "stale", "def f(x):\n    return x\n") == (None, "f() changed since it was validated")
    assert "already used" in patch_source(src, "f", h, "def main():\n    pass\n\n\ndef f(x):\n    return x\n")[1]
    assert "rebind" in patch_source(src, "f", h, "import os.path as TABLE\n\n\ndef f(x):\n    return x\n")[1]
    import sys

    assert is_local(__file__) and not is_local(sys.modules["json"].__file__)


def test_third_party_entries_are_upstream_not_rewritten(monkeypatch):
    """An active entry in an installed package (stdlib here) is never sent to the model: it is listed
    as an upstream bottleneck, served natively."""
    import json as json_mod

    from rust_in_time import suggest
    from rust_in_time.providers import Provider

    class Refuses(Provider):
        name = "refuses"

        def generate(self, system, prompt, *, context):
            raise AssertionError("a third-party function was sent to the model")

    third = {"key": "k1", "qualname": "dumps", "file": json_mod.__file__, "status": "active", "speedup": 3.0,
             "backend": "rust"}
    monkeypatch.setattr(suggest.cache, "all_entries", lambda: [third])
    monkeypatch.setattr("rust_in_time.providers.get_provider", lambda spec: Refuses())
    md = suggest.run(None, suggest.Options(provider="refuses"))
    assert "No function of the project itself" in md
    # Nothing goes to a model, so no provider (and no consent) is needed either.
    assert suggest.run(None, suggest.Options(provider=None)) == md
    assert "## Upstream bottlenecks" in md and "| `dumps` | `json/__init__.py` |" in md
    assert "served natively by RiT (3.0×, rust)" in md


SPLIT = '''from . import helper


def split_words(text):
    out, cur = [], []
    for ch in text:
        if ch == helper.SEP:
            if cur:
                out.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out
'''


def test_cython_function_unit_checked_in_its_module(rit_home, tmp_path):
    """A Cython function unit over plain data (context.py + pickled samples, no bundle) is covered:
    the suggestion runs in a copy of its real module's namespace, so a helper module imported
    relatively there resolves, and a wrong rewrite is caught on a recorded input."""
    import pickle

    from rust_in_time import suggest
    from rust_in_time.providers import get_provider

    pkg = tmp_path / "src" / "splitpkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "helper.py").write_text('SEP = " "\n')
    (pkg / "mod.py").write_text(SPLIT)
    meta = {"qualname": "split_words", "kind": "function", "backend": "cython", "strategy": "cython",
            "file": str(pkg / "mod.py"), "module": "splitpkg.mod", "line": 4, "signature": ["str"],
            "return_type": "list[str]", "params": ["text"], "status": "active", "speedup": 5.0}
    key = cache.make_key({"test": "split_words"})
    ed = cache.entry_dir(key)
    ed.mkdir(parents=True)
    (ed / "context.py").write_text(SPLIT)
    samples = ["a b  c", "tab\tinside word", "", "  lead and trail  "]
    (ed / "samples_obj.pkl").write_bytes(pickle.dumps([pickle.dumps([s], protocol=5) for s in samples], protocol=5))
    cache.save_meta(key, meta)
    meta = {**cache.load_meta(key), "key": key}
    assert suggest.eligible(meta) is None

    manual = tmp_path / "py"
    manual.mkdir()
    opts = suggest.Options(provider=f"manual:{manual}", retry=True, hypothesis_budget=5.0)
    # str.split() also splits on tabs: wrong on the second recorded input.
    (manual / "split_words.py").write_text("def split_words(text):\n    return text.split()\n")
    r = suggest.suggest_entry(meta, get_provider(opts.provider), opts)
    assert r["status"] == "incorrect", r
    # `helper` is not imported by the suggestion: it comes from the module's own namespace.
    (manual / "split_words.py").write_text(
        "def split_words(text):\n    return [w for w in text.split(helper.SEP) if w]\n")
    r = suggest.suggest_entry(meta, get_provider(opts.provider), opts)
    assert r["status"] in ("improved", "not_faster"), r
    assert r["check"]["counts"]["recorded"] == len(samples)

    # An object signature is not covered.
    assert suggest.eligible({**meta, "signature": ["Tokenizer"]}) is None  # objects: recorded values reused


def test_report_display_and_upstream_threshold(tmp_path):
    from rust_in_time import suggest

    f = tmp_path / "m.py"
    f.write_text("import unicodedata\nfrom os import path\n\n\ndef g():\n    pass\n")
    shown = suggest.without_present_imports("import unicodedata\nimport re\n\n\ndef g():\n    return 1\n", str(f))
    assert shown.startswith("import re\n") and "unicodedata" not in shown
    # A profile whose third-party functions are all negligible: one line, no table.
    assert "None: no function of an installed package" in suggest.render_upstream([], profiled=True)
    assert suggest.render_upstream([], profiled=False) == ""


BAG = '''class Bag:
    def __init__(self, words):
        self.words = list(words)
        self.calls = 0

    def overlap(self, other):
        n = 0
        for w in other:
            if w in self.words:
                n += 1
        return n
'''


def test_method_reviewed_with_its_recorded_instance(rit_home, tmp_path, monkeypatch):
    """A method is checked as a function of the recorded instance: the same result and the same state of
    `self` (compared pickled), with plain arguments generated around it. --apply leaves it alone."""
    import importlib
    import pickle

    from rust_in_time import suggest
    from rust_in_time.providers import get_provider

    pkg = tmp_path / "src" / "bagpkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "bag.py").write_text(BAG)
    monkeypatch.syspath_prepend(str(tmp_path / "src"))
    Bag = importlib.import_module("bagpkg.bag").Bag
    meta = {"qualname": "Bag.overlap", "kind": "method", "backend": "cython", "strategy": "cython",
            "file": str(pkg / "bag.py"), "module": "bagpkg.bag", "line": 6, "signature": ["Any", "list[str]"],
            "return_type": "int", "params": ["self", "other"], "status": "active", "speedup": 4.0}
    key = cache.make_key({"test": "Bag.overlap"})
    ed = cache.entry_dir(key)
    ed.mkdir(parents=True)
    (ed / "context.py").write_text(BAG)
    words = [f"w{i}" for i in range(300)]
    samples = [[Bag(words), ["w1", "x", "w299", "w1"]], [Bag(words[:5]), []], [Bag([]), ["a"]]]
    (ed / "samples_obj.pkl").write_bytes(pickle.dumps([pickle.dumps(s, protocol=5) for s in samples], protocol=5))
    cache.save_meta(key, meta)
    meta = {**cache.load_meta(key), "key": key}
    assert suggest.eligible(meta) is None and suggest.is_method(meta)

    manual = tmp_path / "py"
    manual.mkdir()
    opts = suggest.Options(provider=f"manual:{manual}", retry=True, hypothesis_budget=3.0)
    # Same result, but `self` is left in a different state: rejected.
    (manual / "Bag.overlap.py").write_text(
        "def overlap(self, other):\n    self.calls += 1\n    s = set(self.words)\n"
        "    return sum(1 for w in other if w in s)\n")
    r = suggest.suggest_entry(meta, get_provider(opts.provider), opts)
    assert r["status"] == "incorrect" and "state" in r["detail"], r
    (manual / "Bag.overlap.py").write_text(
        "def overlap(self, other):\n    s = set(self.words)\n    return sum(1 for w in other if w in s)\n")
    r = suggest.suggest_entry(meta, get_provider(opts.provider), opts)
    assert r["status"] in ("improved", "not_faster"), r
    assert r["check"]["counts"]["recorded"] == len(samples) and r["check"]["counts"]["hypothesis"] > 0
    # The diff keeps the method's indentation.
    md = suggest.render([{**r, "status": "improved"}], [])
    assert "+        s = set(self.words)" in md and "-    def overlap(self, other):" not in md
    # --apply patches top-level functions only.
    done = suggest.apply_all([{**r, "status": "improved"}], suggest.Options(provider=None, apply=True, force=True,
                                                                           min_speedup=0.0))
    assert not done[0]["applied"] and "method" in done[0]["reason"]
