import textwrap

from rust_in_time.candidates import analyze_function, module_facts
from rust_in_time.config import Settings


def analyze(tmp_path, src, name, sig, ret="int", globals_=None):
    p = tmp_path / f"m_{name}.py"
    p.write_text(textwrap.dedent(src))
    module_facts.cache_clear()
    facts = module_facts(str(p))
    node = facts.functions[name]
    row = {
        "id": name, "file": str(p), "line": node.lineno, "name": name, "qualname": name,
        "argnames": [a.arg for a in node.args.args], "has_varargs": False, "ncalls": 10, "tottime": 1.0,
        "cumtime": 1.0, "signatures": [{"sig": sig, "count": 10}], "return_types": {ret: 10},
        "globals": globals_ or {},
    }
    return analyze_function(row, Settings())


def test_pure_function_with_dependency_and_constant(tmp_path):
    src = """
    import math
    MOD = 1000003
    def sq(x):
        return x * x % MOD
    def f(xs):
        total = 0
        for x in xs:
            total += sq(x) + int(math.sqrt(x))
        return total
    """
    c = analyze(tmp_path, src, "f", ["list[int]"], globals_={"MOD": {"kind": "const", "value": 1000003},
                                                             "sq": {"kind": "function"}, "math": {"kind": "module"}})
    assert c.eligible, c.reasons
    assert c.deps == ["sq"]
    assert c.constants == {"MOD": 1000003}
    assert "MOD = 1000003" in c.bundle and "def sq" in c.bundle and "import math" in c.bundle


def test_rejects_side_effects(tmp_path):
    c = analyze(tmp_path, "def f(x):\n    print(x)\n    return x\n", "f", ["int"])
    assert not c.eligible and any("print" in r for r in c.reasons)


def test_rejects_argument_mutation_and_aliases(tmp_path):
    c = analyze(tmp_path, "def f(xs):\n    xs.append(1)\n    return len(xs)\n", "f", ["list[int]"])
    assert not c.eligible
    c = analyze(tmp_path, "def f(xs):\n    ys = xs\n    ys[0] = 1\n    return 0\n", "f", ["list[int]"])
    assert not c.eligible
    c = analyze(tmp_path, "def f(xs):\n    xs += [1]\n    return 0\n", "f", ["list[int]"])
    assert not c.eligible


def test_fresh_local_mutation_is_allowed(tmp_path):
    src = "def f(n):\n    out = []\n    for i in range(n):\n        out.append(i * i)\n    return out\n"
    c = analyze(tmp_path, src, "f", ["int"], ret="list[int]")
    assert c.eligible, c.reasons


def test_nested_aliasing(tmp_path):
    ok = "def f(h, w):\n    g = [[0] * w for _ in range(h)]\n    g[0][0] = 1\n    return g\n"
    bad = "def f(h, w):\n    g = [[0] * w] * h\n    g[0][0] = 1\n    return g\n"
    assert analyze(tmp_path, ok, "f", ["int", "int"], ret="list[list[int]]").eligible
    assert not analyze(tmp_path, bad, "f", ["int", "int"], ret="list[list[int]]").eligible


def test_rejects_recursion_generators_globals(tmp_path):
    rec = "def f(n):\n    return 1 if n < 2 else n * f(n - 1)\n"
    c = analyze(tmp_path, rec, "f", ["int"], globals_={"f": {"kind": "function"}})
    assert not c.eligible and any("recursive" in r for r in c.reasons)
    gen = "def f(n):\n    yield n\n"
    assert not analyze(tmp_path, gen, "f", ["int"]).eligible
    glob = "counter = 0\ndef f(n):\n    global counter\n    counter += n\n    return counter\n"
    assert not analyze(tmp_path, glob, "f", ["int"]).eligible


def test_rejects_unsupported_types(tmp_path):
    c = analyze(tmp_path, "def f(r):\n    return r['a']\n", "f", ["dict[str, Any]"])
    assert not c.eligible and any("signature" in r for r in c.reasons)


def test_tuple_assignment_of_fresh_containers(tmp_path):
    """``words, cur = [], []`` binds two fresh lists; ``a, b = xs, []`` does not make ``a`` fresh."""
    src = """
    def f(s):
        words, cur = [], []
        for ch in s:
            if ch == " ":
                words.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        words.append("".join(cur))
        return words
    """
    c = analyze(tmp_path, src, "f", ["str"], ret="list[str]")
    assert c.eligible, c.reasons
    c = analyze(tmp_path, "def f(xs):\n    a, b = xs, []\n    a.append(1)\n    return len(a)\n", "f", ["list[int]"])
    assert not c.eligible
