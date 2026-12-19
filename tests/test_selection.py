"""Selection details found on the datatrove FineWeb profile (RESEARCH.md §4.11)."""

import ast
import textwrap

from rust_in_time import cython_candidates as cc
from rust_in_time.candidates import busy_time, is_wait, module_facts, select_candidates
from rust_in_time.config import Settings


def _unit(tmp_path, src, qual, sig, ret="int", cumtime=1.0, tottime=1.0):
    p = tmp_path / "m_sel.py"
    p.write_text(textwrap.dedent(src))
    module_facts.cache_clear()
    tree = ast.parse(p.read_text())
    parts = qual.split(".")
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == parts[-1])
    row = {
        "id": qual, "file": str(p), "line": node.lineno, "name": parts[-1], "qualname": qual, "module": "m_sel",
        "argnames": [a.arg for a in node.args.args], "has_varargs": False, "ncalls": 1000, "tottime": tottime,
        "cumtime": cumtime, "signatures": [{"sig": sig, "count": 1000}], "return_types": {ret: 1000},
        "globals": {},
    }
    if len(parts) > 1:
        row["self_types"] = {f"m_sel.{parts[0]}": 1000}
    return cc.analyze_unit(row, Settings())


def test_wait_time_is_left_out_of_the_hotness_threshold():
    poll = "<method 'poll' of 'select.poll' objects>"
    assert is_wait(poll) and is_wait("<method 'acquire' of '_thread.lock' objects>")
    assert not is_wait("<method 'join' of 'str' objects>") and not is_wait("<built-in method posix.write>")
    # A parent that waits 86 s on a child process: 1 s of Python is 2.7 % of the busy time, not 1 %.
    row = {"file": "x.py", "line": 1, "name": "f", "id": "f", "ncalls": 1, "tottime": 1.0, "cumtime": 1.0}
    prof = {"python_tottime": 10.0, "native_tottime": 90.0, "functions": [row],
            "native_top": [{"name": poll, "tottime": 86.0}, {"name": "<method 'join' of 'str' objects>", "tottime": 4.0}]}
    assert busy_time(prof) == 14.0
    assert busy_time({**prof, "wait_tottime": 50.0}) == 50.0  # recorded by newer profiles
    assert [c.fid for c in select_candidates(prof, Settings())] == ["f"]
    assert select_candidates({**prof, "wait_tottime": 0.0}, Settings()) == []


def test_set_add_on_a_fresh_local_is_pure(tmp_path):
    src = """
    def dup(words, n):
        unique = set()
        rep = 0
        for i in range(len(words) - n + 1):
            g = "".join(words[i:i + n])
            if g in unique:
                rep += len(g)
            else:
                unique.add(g)
        return rep
    """
    c = _unit(tmp_path, src, "dup", ["list[str]", "int"])
    assert c.eligible, c.reasons
    c = _unit(tmp_path, "def dup(seen, x):\n    seen.add(x)\n    return len(seen)\n", "dup", ["Any", "str"])
    assert not c.eligible and any("seen" in r for r in c.reasons), c.reasons


SRC_METHOD_AS_VALUE = """
class Filter:
    def batch(self, docs):
        return list(map(self.check, docs))

    def check(self, doc):
        {body}
"""


def test_method_used_as_a_value_is_part_of_the_unit(tmp_path):
    """``map(self.check, docs)`` calls check: an impure check makes the unit impure (a fallback
    after a native error would run check's side effects twice)."""
    c = _unit(tmp_path, SRC_METHOD_AS_VALUE.format(body="return len(doc) > 3"), "Filter.batch", ["Any", "list[str]"],
              ret="list[bool]")
    assert c.eligible, c.reasons
    assert c.method_deps == ["check"]
    c = _unit(tmp_path, SRC_METHOD_AS_VALUE.format(body="self.seen = doc\n        return True"), "Filter.batch",
              ["Any", "list[str]"], ret="list[bool]")
    assert not c.eligible and any(r.startswith("in check():") for r in c.reasons), c.reasons


def test_callback_time_is_not_counted_as_saved(tmp_path):
    """A unit that calls a callable it received runs that callable in Python: the estimate may
    only count the unit's own time."""
    src = "def apply(f, xs):\n    out = []\n    for x in xs:\n        out.append(f(x))\n    return out\n"
    c = _unit(tmp_path, src, "apply", ["Any", "list[int]"], ret="list[int]", cumtime=10.0, tottime=0.5)
    assert c.eligible, c.reasons
    assert c.est_saving_per_run < 0.5
    pure = "def total(xs):\n    out = 0\n    for x in xs:\n        out += x * x\n    return out\n"
    c = _unit(tmp_path, pure, "total", ["list[int]"], cumtime=10.0, tottime=0.5)
    assert c.est_saving_per_run > 5


def test_report_verdict_covers_both_backends():
    """``rit report`` shows what ``rit optimize`` would do: Rust, else Cython (or a per-subclass
    unit), else the Cython reason, which binds because Cython is the more permissive backend."""
    from types import SimpleNamespace as NS

    from rust_in_time.report import _verdict

    def cand(ok, reasons=(), spec="", qual="f", worth=False):
        return NS(eligible=ok, reasons=list(reasons), specialized_from=spec, qualname=qual, worth_it=worth,
                  est_saving_per_run=0.5, est_break_even_runs=170)

    assert _verdict(cand(True), [cand(True)]).startswith("eligible (Rust)")
    assert _verdict(cand(False, ["unsupported construct: Assert"]), [cand(True, worth=True)]).startswith(
        "ELIGIBLE (Cython)")
    base = cand(False, ["receivers are always subclasses of Base (see the per-subclass units)"], qual="Base.m")
    assert _verdict(None, [base, cand(True, spec="Base.m", qual="Sub.m")]) == \
        "eligible (Cython, as Sub.m) but not worth it (est. save 0.5000s/run)"
    assert _verdict(None, [base, cand(False, ["in f(): mutates 'doc'"], spec="Base.m")]) == \
        "rejected: in f(): mutates 'doc'"
    assert _verdict(cand(False, ["methods unsupported"]), [cand(False, ["calls self.tok()"])]) == \
        "rejected: calls self.tok()"
    assert _verdict(cand(False, ["methods unsupported"]), []) == "rejected: methods unsupported"
    assert _verdict(None, []) == "below threshold"


def test_class_bindings_ignore_attribute_targets():
    import ast

    from rust_in_time.cython_candidates import _class_bindings

    cls = ast.parse(
        "class P:\n"
        "    def save(self, o):\n        return o\n"
        "    save.__doc__ = 'doc'\n"
        "    table[1] = 2\n"
        "    a, (b, *c) = 1, (2, 3)\n"
    ).body[0]
    b = _class_bindings(cls)
    assert isinstance(b["save"], ast.FunctionDef)
    assert {"a", "b", "c"} <= set(b) and "table" not in b
