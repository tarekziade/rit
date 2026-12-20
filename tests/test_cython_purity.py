"""Cython purity analysis: constructors reached through a module, and branches a None guard kills."""
import textwrap

from rust_in_time import cython_candidates as cc
from rust_in_time.config import settings

SRC = textwrap.dedent('''
    import collections
    import re

    WORD_RE = re.compile(r"[a-z]+")


    def count_ngrams(tokens, n):
        ngrams = collections.Counter()
        for ngram in (tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)):
            ngrams[ngram] += 1
        return ngrams


    def words(text, stemmer):
        toks = WORD_RE.findall(text.lower())
        if stemmer:
            toks = [stemmer.stem(t) for t in toks]
        return toks


    def words_else(text, stemmer):
        if stemmer is None:
            return WORD_RE.findall(text)
        else:
            return stemmer.stem(text)
''')


def _unit(tmp_path, name, sig, ret):
    path = tmp_path / "mod.py"
    path.write_text(SRC)
    line = next(i for i, x in enumerate(SRC.splitlines(), 1) if x.startswith(f"def {name}("))
    row = {"id": f"{path}:{line}:{name}", "file": str(path), "line": line, "name": name, "qualname": name,
           "module": "mod", "ncalls": 1000, "tottime": 1.0, "cumtime": 1.0, "argnames": [],
           "signatures": [{"sig": sig, "count": 1000}], "return_types": {ret: 1000}, "callers": [],
           "globals": {"WORD_RE": {"kind": "other", "type": "Pattern"},
                       "collections": {"kind": "module", "module": "collections"}}}
    return cc.analyze_unit(row, settings())


def test_collections_constructor_through_module_is_fresh(tmp_path):
    c = _unit(tmp_path, "count_ngrams", ["list[str]", "int"], "Any")
    assert c.eligible, c.reasons


def test_none_guard_kills_branch(tmp_path):
    c = _unit(tmp_path, "words", ["str", "None"], "list[str]")
    assert c.eligible, c.reasons
    assert c.signature == ["str", "None"] and c.path == "object"
    assert _unit(tmp_path, "words_else", ["str", "None"], "list[str]").eligible
    # Observed with a real stemmer, the branch is live and the unknown method is still rejected.
    c = _unit(tmp_path, "words", ["str", "Any"], "list[str]")
    assert not c.eligible and any(".stem()" in r for r in c.reasons)


NT_SRC = textwrap.dedent('''
    from collections import namedtuple

    Match = namedtuple("Match", "a b size")


    def best(xs, init):
        seen = dict.fromkeys(xs, init)
        for i, x in enumerate(xs):
            seen[x] += i
        k = max(seen, key=seen.get)
        return Match(k, seen[k], len(seen))
''')


def test_namedtuple_and_fromkeys(tmp_path):
    path = tmp_path / "nt.py"
    path.write_text(NT_SRC)
    line = next(i for i, x in enumerate(NT_SRC.splitlines(), 1) if x.startswith("def best("))
    row = {"id": f"{path}:{line}:best", "file": str(path), "line": line, "name": "best", "qualname": "best",
           "module": "nt", "ncalls": 1000, "tottime": 1.0, "cumtime": 1.0, "argnames": [],
           "signatures": [{"sig": ["list[int]", "int"], "count": 1000}], "return_types": {"Any": 1000},
           "callers": [], "globals": {"Match": {"kind": "namedtuple", "type": "Match"},
                                      "namedtuple": {"kind": "other", "type": "function"}}}
    c = cc.analyze_unit(row, settings())
    assert c.eligible, c.reasons
    # An arbitrary class is still not callable.
    row["globals"]["Match"] = {"kind": "other", "type": "type"}
    c = cc.analyze_unit(row, settings())
    assert not c.eligible and any("'Match'" in r for r in c.reasons)


def test_profiler_tags_plain_namedtuples():
    from collections import namedtuple

    from rust_in_time.profiler import _is_plain_namedtuple

    P = namedtuple("P", "x y")

    class Sub(P):
        pass

    assert _is_plain_namedtuple(P)
    assert not _is_plain_namedtuple(Sub) and not _is_plain_namedtuple(tuple) and not _is_plain_namedtuple(P(1, 2))
