"""Per-call overhead of RiT's dispatch paths (H8).

Builds two tiny natives with the real scaffold (no LLM):
    add(a: int, b: int) -> int        (boundary cost with scalar args)
    total(xs: list[int]) -> int       (conversion cost vs list length)
and measures, per call:
    python            the Python function
    native            the RiT dispatcher builtin (guards + conversion + body)
    trampoline        a Python function whose body calls the native (what a
                      __code__-swap interception of already-imported modules would cost)
    guard-fallback    dispatcher with a failing guard (bool arg) -> Python
    deopt-fallback    dispatcher disabled (deoptimised) -> Python
    shadowed          every call shadow-executed (worst case)

    python benchmarks/dispatch_overhead.py [--out benchmarks/results/dispatch.json]
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rust_in_time import compiler  # noqa: E402
from rust_in_time.validator import load_extension, time_call  # noqa: E402

ADD_RS = "use rit_runtime::*;\npub fn rit_impl(a: i64, b: i64) -> RitResult<i64> { ck_add(a, b) }\n"
TOTAL_RS = "use rit_runtime::*;\npub fn rit_impl(xs: Vec<i64>) -> RitResult<i64> { py_sum_i64(xs) }\n"


def add(a, b):
    return a + b


def total(xs):
    return sum(xs)


def build(td, name, rs, argtypes, py):
    crate = Path(td) / name
    compiler.scaffold(crate, name, argtypes, rs)
    r = compiler.build(crate, crate / "out", name)
    assert r.ok, r.log
    m = load_extension(str(r.so_path), name)
    m.set_fallback(py)
    m.set_shadow(0, 0)
    return m


def ns(t):
    return t * 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "dispatch.json"))
    a = ap.parse_args()
    os.environ.setdefault("RIT_TARGET_DIR", str(Path.home() / ".cache" / "rit-test-target"))
    res = {}
    with tempfile.TemporaryDirectory() as td:
        m_add = build(td, "rit_bench_add", ADD_RS, ["i64", "i64"], add)
        m_tot = build(td, "rit_bench_total", TOTAL_RS, ["Vec<i64>"], total)
        nat = m_add.dispatch

        def trampoline(a, b):
            return nat(a, b)

        r = {
            "python_ns": ns(time_call(add, (3, 4))),
            "native_ns": ns(time_call(nat, (3, 4))),
            "trampoline_ns": ns(time_call(trampoline, (3, 4))),
            "guard_fallback_ns": ns(time_call(nat, (True, 4))),
            "python_bool_ns": ns(time_call(add, (True, 4))),
        }
        m_add.set_disabled(True)
        r["deopt_fallback_ns"] = ns(time_call(nat, (3, 4)))
        m_add.set_disabled(False)
        m_add.set_shadow(0, 1)
        r["shadowed_ns"] = ns(time_call(nat, (3, 4)))
        m_add.set_shadow(0, 0)
        res["add"] = r
        conv = []
        for n in (0, 10, 100, 1000, 10000, 100000):
            xs = list(range(n))
            conv.append({"n": n, "python_ns": ns(time_call(total, (xs,))), "native_ns": ns(time_call(m_tot.dispatch, (xs,)))})
        res["total_vs_len"] = conv
    for k, v in res["add"].items():
        print(f"add  {k:18s} {v:8.1f} ns")
    for c in res["total_vs_len"]:
        print(f"sum  n={c['n']:<7d} python {c['python_ns']:10.1f} ns  native {c['native_ns']:10.1f} ns  "
              f"(x{c['python_ns'] / c['native_ns']:.2f})")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
