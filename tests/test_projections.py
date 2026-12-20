"""Call-site projections: detection, type projection, caller rewrite, and end to end."""
import ast
import re
import subprocess
import sys

from conftest import REPO, rit

from rust_in_time import cache, projections


def _find(src, callee):
    return {p.index: callers for p, callers in projections.find(ast.parse(src), callee).items()}


def test_detects_pair_and_direct_sites():
    src = ("def f(a, b):\n    return [[a, b]]\n"
           "def g(a, b):\n    t = f(a, b)\n    n = t[-1][-1]\n    return n\n"
           "def h(a, b):\n    return f(a, b)[0] + 1\n")
    assert _find(src, "f") == {(-1, -1): ["g"], (0,): ["h"]}


def test_rejects_unsafe_sites():
    other_use = "def f(a):\n    return [a]\ndef g(a):\n    t = f(a)\n    n = t[0]\n    return n, t\n"
    not_adjacent = "def f(a):\n    return [a]\ndef g(a):\n    t = f(a)\n    print(a)\n    n = t[0]\n    return n\n"
    keywords = "def f(a):\n    return [a]\ndef g(a):\n    return f(a=a)[0]\n"
    variable_index = "def f(a):\n    return [a]\ndef g(a, i):\n    return f(a)[i]\n"
    introspects = "def f(a):\n    return [a]\ndef g(a):\n    t = f(a)\n    n = t[0]\n    return locals()\n"
    defaults = "def f(a, b=1):\n    return [a]\ndef g(a):\n    return f(a, 2)[0]\n"
    for src in (other_use, not_adjacent, keywords, variable_index, introspects, defaults):
        assert _find(src, "f") == {}, src


def test_project_type():
    assert projections.project_type("list[list[int]]", (-1, -1)) == "int"
    assert projections.project_type("tuple[int, str]", (1,)) == "str"
    assert projections.project_type("tuple[int, str]", (2,)) is None
    assert projections.project_type("dict[str, int]", (0,)) is None


def test_rewrite_keeps_semantics_when_callee_is_rebound():
    src = ("def f(a, b):\n    return [[a, b]]\n"
           "def g(a, b):\n    t = f(a, b)\n    n = t[-1][-1]\n    return n * 10\n")
    tree = ast.parse(src)
    (p,) = projections.find(tree, "f")
    assert projections.rewrite_callers(tree, p) == 1
    ns = {}
    exec(compile(tree, "<t>", "exec"), ns)
    exec(p.source(), ns)
    calls = []
    ns[p.name] = lambda a, b: calls.append((a, b)) or ns["f"](a, b)[-1][-1]
    ns[projections.PREFIX + p.name] = ns["f"]
    assert ns["g"](1, 2) == 20 and calls == [(1, 2)]
    ns["f"] = lambda a, b: [[a, b, 7]]  # rebound later: the projection is bypassed
    assert ns["g"](1, 2) == 70 and calls == [(1, 2)]


def test_projection_end_to_end(rit_home):
    """`score` reads one cell of `lcs_table`'s table: RiT optimizes that cell as its own function
    (bit-parallel wins on long inputs), rewrites the call site at import, and output is unchanged."""
    script = REPO / "tests" / "data" / "lcs_proj.py"
    rit("profile", str(script))
    rit("optimize", str(script), "--provider", f"manual:{REPO / 'tests' / 'manual'}",
        "--strategies", "literal,optimized")
    m = next(m for m in cache.all_entries() if m["qualname"] == "lcs_table__rit_at_m1_m1")
    assert m["status"] == "active", m.get("reason")
    assert m["projection"]["of"] == "lcs_table" and m["projection"]["callers"] == ["score"]
    assert m["return_type"] == "int"
    for arg in ("1", "4"):
        want = subprocess.run([sys.executable, str(script), arg], capture_output=True, text=True).stdout
        r = rit("run", str(script), arg, env={"RIT_STATS": "1", "RIT_QUIET": ""})
        assert r.stdout == want
        native = [int(x) for x in re.findall(r"lcs_table__rit_at_m1_m1: \d+ calls, (\d+) native", r.stderr)]
        assert sum(native) == 300, r.stderr  # every call native, across one or two size tiers
