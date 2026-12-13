"""Rust vs Cython as RiT's native backend, on the 13 functions of RESEARCH.md section 4.2.

Variants per function, all on the same recorded inputs and called through their entry point:

    rust-literal / rust-optimized   archived, validated generated.rs (results/synthesized/), rebuilt
                                    with RiT's compiler: no new Rust synthesis
    cython-unsafe                   Claude, OPTIMIZED brief, any Cython feature (raw pointers, PyMem,
                                    boundscheck=False, cdivision, ...)
    cython-safe                     Claude, OPTIMIZED brief, memory-safe subset: no pointers, no manual
                                    memory, no noexcept/nogil; the build forces boundscheck,
                                    wraparound, overflowcheck, initializedcheck on and cdivision off

Cython candidates go through a scanner, a sandboxed build, and sandboxed validation (RiT's
validator stages: recorded replay, edge cases, Hypothesis, and for every candidate an N-version
oracle against the validated literal Rust at larger sizes). IndexError and OverflowError from a
candidate are treated as "fall back to Python" (candidates are pure, so re-running the original is
always correct); in the safe subset these are what bounds and overflow checks raise. Failing
candidates get up to 2 repair rounds (RiT's Rust loop uses 3 attempts in total).

    python compare.py inputs        # profile the benchmark programs, extract recorded inputs
    python compare.py rust          # rebuild archived Rust
    python compare.py cython [FN..] # synthesise + validate Cython candidates
    python compare.py bench         # time every variant (each in its own sandboxed child)
    python compare.py report        # table + geomeans -> benchmarks/results/backend_compare.json
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BUILD = HERE / "build"
ARCHIVE = REPO / "benchmarks" / "results" / "synthesized"
sys.path.insert(0, str(REPO))

FUNCTIONS = [  # archive dir name -> program that records its inputs
    ("inversions.count_inversions", "benchmarks/python/inversions.py"),
    ("lists.moving_average", "benchmarks/python/lists.py"),
    ("primes.count_primes", "benchmarks/python/primes.py"),
    ("inversions.pairs_with_sum", "benchmarks/python/inversions.py"),
    ("lists.run_length", "benchmarks/python/lists.py"),
    ("lists.histogram", "benchmarks/python/lists.py"),
    ("nested_loops.matmul", "benchmarks/python/nested_loops.py"),
    ("dicts.cooccurrence", "benchmarks/python/dicts.py"),
    ("strings.word_lengths", "benchmarks/python/strings.py"),
    ("nested_loops.blur", "benchmarks/python/nested_loops.py"),
    ("strings.caesar", "benchmarks/python/strings.py"),
    ("import_utils.fetch__all__", "IMPORT_TRANSFORMERS"),
    ("dicts.bigram_counts", "benchmarks/python/dicts.py"),
]
POLICIES = ("unsafe", "safe")
MAX_ATTEMPTS = 3


def meta(fid: str) -> dict:
    return json.loads((ARCHIVE / fid / "meta.json").read_text())


# ---------------------------------------------------------------------------
# 1. inputs
# ---------------------------------------------------------------------------

def cmd_inputs():
    from rust_in_time.rtypes import decode, encode, type_of, unify

    home = BUILD / "home"
    env = dict(os.environ, RIT_HOME=str(home))
    imp = BUILD / "import_transformers.py"
    imp.parent.mkdir(parents=True, exist_ok=True)
    imp.write_text("import transformers\nfrom transformers import pipeline\n")
    programs = sorted({p for _, p in FUNCTIONS})
    for prog in programs:
        path = str(imp) if prog == "IMPORT_TRANSFORMERS" else str(REPO / prog)
        print(f"profiling {prog}", flush=True)
        subprocess.run([sys.executable, "-m", "rust_in_time.cli", "profile", path], env=env, cwd=REPO,
                       check=True, capture_output=True)
    out = BUILD / "inputs"
    out.mkdir(exist_ok=True)
    for fid, _ in FUNCTIONS:
        m = meta(fid)
        found = []
        for pd in (home / "profiles").iterdir():
            prof = json.loads((pd / "profile.json").read_text())
            sp = pd / "samples.json"
            samples = json.loads(sp.read_text()) if sp.exists() else {}
            for row in prof["functions"]:
                if row.get("qualname") == m["qualname"] and os.path.basename(row["file"]) == os.path.basename(m["file"]):
                    found += samples.get(row["id"], [])
        sig = m["signature"]

        def fits(s):
            if len(s) != len(sig):
                return False
            return all(type_of(a) == t or unify(type_of(a), t) == t for a, t in zip(s, sig))

        good = [s for s in (decode(x) for x in found) if fits(s)][:12]
        (out / f"{fid}.json").write_text(json.dumps([encode(s) for s in good]))
        print(f"{fid:32s} {len(good)} inputs")


def load_inputs(fid: str) -> list:
    from rust_in_time.rtypes import decode
    return [decode(s) for s in json.loads((BUILD / "inputs" / f"{fid}.json").read_text())]


# ---------------------------------------------------------------------------
# 2. archived Rust
# ---------------------------------------------------------------------------

def rust_so(fid: str, strat: str) -> Path | None:
    d = BUILD / "rust" / fid / strat / "out"
    return next(d.glob("*.so"), None) if d.exists() else None


def cmd_rust():
    from rust_in_time import compiler
    from rust_in_time.rtypes import rust_type

    for fid, _ in FUNCTIONS:
        m = meta(fid)
        for strat in ("literal", "optimized"):
            if rust_so(fid, strat):
                continue
            src = (ARCHIVE / fid / f"{strat}-1" / "generated.rs").read_text()
            modname = re.sub(r"\W", "_", f"cmp_{fid}_{strat}")
            crate = BUILD / "rust" / fid / strat / "crate"
            compiler.scaffold(crate, modname, [rust_type(t) for t in m["signature"]], src)
            r = compiler.build(crate, BUILD / "rust" / fid / strat / "out", modname)
            print(f"{fid:32s} {strat:9s} {'ok' if r.ok else 'FAILED'} {r.seconds:.1f}s", flush=True)
            if not r.ok:
                print(r.log[-2000:])


# ---------------------------------------------------------------------------
# 3. Cython candidates
# ---------------------------------------------------------------------------

SYSTEM = """You are the code-synthesis backend of Rust in Time, a runtime that replaces hot, pure Python functions with native code.
You write one Cython 3 source file (.pyx) defining a function `rit_impl` that must be observably equivalent to the given Python function for every input of the stated types.
Your output is compiled, then differentially tested against CPython (recorded inputs, edge cases, property-based testing), then benchmarked. Wrong or slower code is discarded.
Reply with a single ```cython fenced code block and nothing else."""

RULES = """Semantic rules (CPython 3.13 is the specification):
- Define `def rit_impl({params})` (or cpdef) taking the same positional arguments as the Python function. Helpers, cdef functions and cdef classes are fine.
- Arguments always have exactly the stated types (exact int/float/str/list/dict/tuple, never subclasses).
- Your code may raise IndexError or OverflowError when it cannot handle an input (index out of range, C integer overflow): the runtime then re-runs the original Python function, which is always correct but slower. Make that rare on typical inputs. Any other exception must be the same type Python raises.
- Python ints are arbitrary precision. If you use C integer types, an overflow must never produce a wrong value.
- Python `//` and `%` floor towards negative infinity and raise ZeroDivisionError; C division truncates. Floats are IEEE double like Python; keep the floating-point operation order identical to the Python code (results are compared bit-for-bit) unless the reordering is exact. builtin sum() over floats uses compensated summation in CPython 3.12+; a manual `total += x` loop is plain left-to-right addition.
- str is a sequence of Unicode code points (use Py_UCS4 for characters); str.split()/strip() without arguments use Python's Unicode whitespace set.
- dict preserves insertion order. Returned values must have exactly the values and types (int vs float vs bool, list vs tuple) Python returns, and must be new objects (never return or keep an argument or part of it).
- Forbidden: I/O, printing, files, os/sys/subprocess/socket/ctypes, eval/exec, getattr/setattr, `cdef extern`, `include`, parallelism (prange/openmp), caching results across calls."""

POLICY_TEXT = {
    "unsafe": """Allowed Cython features: anything else, including C types, raw pointers, C arrays, PyMem_Malloc/PyMem_Free, cimports from cpython and libc (math, string, stdlib, stdint, limits), and compiler directives such as boundscheck=False, wraparound=False, cdivision=True where you have made them safe.""",
    "safe": """Memory-safe subset (enforced by a scanner; violations are rejected before compilation):
- no pointer types, address-of (&x) or pointer casts; no PyMem_*/malloc/calloc/realloc/free;
- no cimport of cpython or libc, except `from libc.math cimport ...`;
- no `noexcept`, no `nogil`;
- no directive that disables boundscheck, wraparound, initializedcheck or overflowcheck, or enables cdivision.
The build forces boundscheck=True, wraparound=True, overflowcheck=True, initializedcheck=True, cdivision=False: out-of-range indexing raises IndexError and C integer overflow raises OverflowError (both make the runtime fall back to Python).
Allowed: C scalar types (int, long, long long, double, Py_ssize_t, bint, Py_UCS4), typed Python containers (list, dict, str, tuple, set), typed memoryviews over array.array or cython.view.array, cdef functions and cdef classes.""",
}

STRATEGY = ("Strategy: OPTIMIZED. You are free to change the algorithm and data structures (e.g. replace a quadratic "
            "algorithm, precompute, avoid allocations, use better containers) as long as the result is identical "
            "for EVERY possible input of the specialised types, including edge cases (empty inputs, negatives, zero, "
            "huge values, NaN/inf, non-ASCII text) and including which exception is raised. Correctness beats speed: "
            "when unsure, stay literal. The input profile below describes typical calls; optimize for it but stay "
            "correct for all inputs.")

COMMON_FORBIDDEN = [
    (r"\bcdef\s+extern\b|\bextern\s+from\b", "cdef extern"),
    (r"^\s*(import|from|cimport)\s+(os|sys|subprocess|socket|shutil|pathlib|ctypes|cffi|importlib|builtins|io|posix)\b", "forbidden module"),
    (r"\bopen\s*\(|\bprint\s*\(", "I/O"),
    (r"\b(eval|exec|compile|__import__|globals|locals|getattr|setattr|delattr)\s*\(", "reflection/dynamic evaluation"),
    (r"^\s*include\s+['\"]", "include"),
    (r"libc\.stdio|libc\.signal|libc\.setjmp|cython\.parallel|\bprange\b|openmp", "forbidden C library / parallelism"),
    (r"\b(lru_cache|functools)\b", "caching"),
]
SAFE_FORBIDDEN = [
    (r"\b(cdef|ctypedef|cpdef)\b[^#\n]*\*", "pointer type"),
    (r"<[^<>()\n]*\*\s*>", "pointer cast"),
    (r"(^|[=(,\[\s])&\s*[A-Za-z_]", "address-of"),
    (r"PyMem_|\bmalloc\b|\bcalloc\b|\brealloc\b|\bfree\s*\(", "manual memory"),
    (r"cimport\s+cpython|from\s+cpython|from\s+libc\.(?!math\b)\w+\s+cimport|cimport\s+libc\.(?!math\b)", "cimport outside libc.math"),
    (r"\bnoexcept\b", "noexcept"),
    (r"\bnogil\b", "nogil"),
    (r"(boundscheck|wraparound|initializedcheck|overflowcheck|nonecheck)\s*[=(]\s*False", "disables a safety check"),
    (r"cdivision\s*[=(]\s*True", "cdivision"),
]
FORCED_SAFE = ["boundscheck=True", "wraparound=True", "overflowcheck=True", "initializedcheck=True", "cdivision=False"]


def scan(src: str, policy: str) -> list[str]:
    rules = COMMON_FORBIDDEN + (SAFE_FORBIDDEN if policy == "safe" else [])
    code = "\n".join(line.split("#", 1)[0] if not line.lstrip().startswith("# cython:") else line
                     for line in src.splitlines())
    code = re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', "", code)  # docstrings
    out = []
    for pat, why in rules:
        mm = re.search(pat, code, re.M)
        if mm:
            out.append(f"{why}: `{mm.group(0).strip()}`")
    return out


def build_prompt(fid: str, policy: str) -> str:
    from rust_in_time.transpiler import input_profile
    m = meta(fid)
    bundle = (ARCHIVE / fid / "bundle.py").read_text()
    sig = "\n".join(f"  {p}: {t}" for p, t in zip(m["params"], m["signature"]))
    parts = [
        f"Python function to implement: `{m['qualname']}` (module-level constants and helper functions it uses are included).",
        "```python\n" + bundle.rstrip() + "\n```",
        "Observed runtime specialization (only these exact argument types reach your code):\n" + sig
        + f"\n  return: {m['return_type']}",
        RULES.replace("{params}", ", ".join(m["params"])),
        POLICY_TEXT[policy],
        STRATEGY,
    ]
    prof = input_profile(m["params"], load_inputs(fid))
    if prof:
        parts.append("Observed input profile (aggregate statistics only):\n" + prof)
    return "\n\n".join(parts)


def cython_build(pyx: Path, policy: str) -> tuple[Path | None, str]:
    from rust_in_time import sandbox
    work = pyx.parent
    cmd = [sys.executable, "-m", "Cython.Build.Cythonize", "-3", "-i", "-q"]
    if policy == "safe":
        cmd += ["-X", ",".join(FORCED_SAFE)]
    cmd.append(pyx.name)
    p, mech = sandbox.run(cmd, writable=[work], readable=[REPO], cwd=work, timeout=600)
    so = next(work.glob(pyx.stem + ".*.so"), None)
    if p.returncode != 0 or so is None:
        return None, (p.stdout + p.stderr)[-3000:]
    return so, ""


def run_child(job: dict, timeout: float = 900) -> dict:
    from rust_in_time import sandbox
    jp = Path(job["workdir"]) / f"job-{job['mode']}.json"
    jp.write_text(json.dumps(job))
    try:
        p, _ = sandbox.run([sys.executable, str(Path(__file__).resolve()), "child", str(jp)],
                           writable=[Path(job["workdir"])], readable=[REPO, BUILD], cwd=Path(job["workdir"]),
                           timeout=timeout, memory_limit=6 << 30, env=dict(os.environ, PYTHONPATH=str(REPO)))
    except sandbox.MemoryLimitExceeded as e:
        return {"ok": False, "error": f"memory limit: {e}"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout"}
    if p.returncode != 0:
        return {"ok": False, "error": f"child crashed (exit {p.returncode}): {p.stderr[-2000:]}"}
    return json.loads(p.stdout.strip().splitlines()[-1])


def cmd_cython(only: list[str]):
    from rust_in_time.providers.claude_cli import ClaudeCLIProvider
    prov = ClaudeCLIProvider(None)
    for fid, _ in FUNCTIONS:
        if only and fid not in only:
            continue
        for policy in POLICIES:
            d = BUILD / "cython" / fid / policy
            if (d / "result.json").exists():
                continue
            d.mkdir(parents=True, exist_ok=True)
            prompt = build_prompt(fid, policy)
            history, src, res = [], None, None
            for attempt in range(1, MAX_ATTEMPTS + 1):
                text = prompt if src is None else (
                    prompt + "\n\nYour previous attempt:\n```cython\n" + src.strip() + "\n```\n\nIt was rejected:\n"
                    + problem[:6000] + "\n\nFix the problem and reply with the complete corrected file in a single ```cython block.")
                r = prov.generate(SYSTEM, text, context={})
                mm = re.search(r"```(?:cython|pyx|python)?\n(.*?)```", r.text, re.S)
                src = mm.group(1) if mm else r.text
                stem = re.sub(r"\W", "_", f"cy_{policy}_{fid}_{attempt}")
                pyx = d / f"{stem}.pyx"
                pyx.write_text(src)
                step = {"attempt": attempt, "synth_s": r.seconds, "cost_usd": r.cost_usd}
                history.append(step)
                bad = scan(src, policy)
                if bad:
                    problem = "Scanner rejected the file: " + "; ".join(bad)
                    step["stage"] = "scan"
                    step["problem"] = problem
                    continue
                t0 = time.perf_counter()
                so, log = cython_build(pyx, policy)
                step["build_s"] = time.perf_counter() - t0
                if so is None:
                    problem = "Cython/C compilation failed:\n" + log
                    step["stage"] = "build"
                    step["problem"] = problem[-1500:]
                    continue
                res = run_child({"mode": "validate", "workdir": str(d), "fid": fid, "kind": "cython",
                                 "so_path": str(so), "modname": stem})
                step["validate"] = {k: res.get(k) for k in ("ok", "error", "counts", "failures", "seconds")}
                if res.get("ok"):
                    step["stage"] = "ok"
                    break
                step["stage"] = "validate"
                problem = res.get("error") or json.dumps(res.get("failures", [])[:3], indent=1)
            final = history[-1]
            out = {"fid": fid, "policy": policy, "ok": final.get("stage") == "ok", "attempts": len(history),
                   "history": history, "pyx": pyx.name if final.get("stage") == "ok" else None,
                   "cost_usd": sum(h.get("cost_usd") or 0 for h in history),
                   "synth_s": sum(h.get("synth_s") or 0 for h in history)}
            (d / "result.json").write_text(json.dumps(out, indent=1))
            print(f"{fid:32s} {policy:6s} {'OK' if out['ok'] else 'FAILED'} after {out['attempts']} attempt(s), "
                  f"${out['cost_usd']:.3f}", flush=True)


# ---------------------------------------------------------------------------
# child: validation / timing of one variant (runs sandboxed)
# ---------------------------------------------------------------------------

class _CythonShim:
    """Presents a Cython rit_impl like RiT's Rust dispatcher to the validator."""

    def __init__(self, fn, py):
        self.fn, self.py = fn, py

    def raw(self, *args):
        try:
            return self.fn(*args)
        except (IndexError, OverflowError):
            raise LookupError("rit-fallback") from None

    def dispatch(self, *args):
        try:
            return self.fn(*args)
        except (IndexError, OverflowError):
            return self.py(*args)


def child(job_path: str):
    import copy
    from rust_in_time import validator as V
    from rust_in_time.rtypes import parse, strict_equal

    job = json.loads(Path(job_path).read_text())
    fid = job["fid"]
    m = meta(fid)
    ns: dict = {"__name__": "rit_bundle"}
    exec(compile((ARCHIVE / fid / "bundle.py").read_text(), "<bundle>", "exec"), ns)
    py = ns[m["qualname"]]
    samples = load_inputs(fid)
    mod = V.load_extension(job["so_path"], job["modname"])
    if job["kind"] == "rust":
        mod.set_fallback(py)
        mod.set_shadow(0, 0)
        fn = mod.dispatch
    else:
        fn = _CythonShim(mod.rit_impl, py).dispatch

    if job["mode"] == "validate":
        v = V.Validator.__new__(V.Validator)
        v.job, v.py, v.mod = job, py, _CythonShim(mod.rit_impl, py)
        v.sig, v.sig_str = [parse(t) for t in m["signature"]], m["signature"]
        v.timeout, v.failures, v.impure, v.marker = 2.0, [], None, None
        v.counts = {"checked": 0, "skipped_timeout": 0, "native_fallback": 0, "panics": 0, "exceptions_matched": 0}
        t0 = time.perf_counter()
        v.replay(samples)
        v.edges(samples[0] if samples else None, samples)
        if not v.failures and not v.impure:
            v.hypothesis(samples, 15.0, 0)
        if not v.failures:
            omod = V.load_extension(str(rust_so(fid, "literal")), re.sub(r"\W", "_", f"cmp_{fid}_literal"))
            v.oracle(samples, omod, 10.0)
        # fallbacks on the recorded inputs would make the timing comparison meaningless
        fb = sum(1 for s in samples if _falls_back(mod.rit_impl, s))
        out = {"ok": not v.failures and fb == 0, "counts": v.counts, "failures": v.failures[:3],
               "recorded_fallbacks": fb, "seconds": time.perf_counter() - t0}
        if fb:
            out["error"] = f"{fb} of {len(samples)} recorded inputs fall back to Python (IndexError/OverflowError)"
        print(json.dumps(out, default=str))
        return

    # bench: strict equality on every input, then python vs variant in this same process
    expected = [py(*copy.deepcopy(s)) for s in samples]
    correct = all(strict_equal(fn(*copy.deepcopy(s)), e) for s, e in zip(samples, expected))
    py_s = sum(V.time_call(py, s) for s in samples)
    nat_s = sum(V.time_call(fn, s) for s in samples)
    print(json.dumps({"ok": True, "correct": correct, "python_s": py_s, "native_s": nat_s,
                      "speedup": py_s / nat_s if nat_s else 0.0, "n_inputs": len(samples)}))


def _falls_back(fn, s) -> bool:
    import copy
    try:
        fn(*copy.deepcopy(s))
    except (IndexError, OverflowError):
        return True
    except Exception:  # noqa: BLE001 - matched against Python during validation
        return False
    return False


# ---------------------------------------------------------------------------
# 4. bench + report
# ---------------------------------------------------------------------------

def cmd_bench():
    results = {}
    for fid, _ in FUNCTIONS:
        row = {}
        variants = [("rust-literal", "rust", rust_so(fid, "literal")), ("rust-optimized", "rust", rust_so(fid, "optimized"))]
        for policy in POLICIES:
            rp = BUILD / "cython" / fid / policy / "result.json"
            if rp.exists() and json.loads(rp.read_text())["ok"]:
                r = json.loads(rp.read_text())
                variants.append((f"cython-{policy}", "cython", BUILD / "cython" / fid / policy /
                                 next(p.name for p in (BUILD / "cython" / fid / policy).glob(Path(r["pyx"]).stem + ".*.so"))))
        for name, kind, so in variants:
            if so is None:
                continue
            wd = BUILD / "bench" / fid / name
            wd.mkdir(parents=True, exist_ok=True)
            modname = so.name.split(".")[0]
            res = run_child({"mode": "bench", "workdir": str(wd), "fid": fid, "kind": kind,
                             "so_path": str(so), "modname": modname})
            row[name] = res
        results[fid] = row
        print(f"{fid:32s} " + " | ".join(f"{k} {v.get('speedup', 0):8.1f}x{'' if v.get('correct') else ' WRONG'}"
                                         for k, v in row.items()), flush=True)
    (BUILD / "bench.json").write_text(json.dumps(results, indent=1))


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def cmd_report():
    bench = json.loads((BUILD / "bench.json").read_text())
    names = ["rust-literal", "rust-optimized", "cython-unsafe", "cython-safe"]
    rows, synth = [], {}
    for fid, _ in FUNCTIONS:
        r = {"function": fid}
        for n in names:
            v = bench.get(fid, {}).get(n)
            r[n] = v["speedup"] if v and v.get("correct") else None
        for policy in POLICIES:
            rp = BUILD / "cython" / fid / policy / "result.json"
            if rp.exists():
                s = json.loads(rp.read_text())
                r[f"cython-{policy}-attempts"] = s["attempts"] if s["ok"] else f"failed({s['attempts']})"
                r[f"cython-{policy}-cost"] = s["cost_usd"]
                r[f"cython-{policy}-synth_s"] = s["synth_s"]
        rows.append(r)
    print(f"{'function':30s} " + " ".join(f"{n:>15s}" for n in names) + "   attempts u/s")
    for r in rows:
        print(f"{r['function']:30s} " + " ".join(f"{(r[n] or float('nan')):14.1f}x" for n in names)
              + f"   {r.get('cython-unsafe-attempts')}/{r.get('cython-safe-attempts')}")
    gm = {n: geomean([r[n] for r in rows]) for n in names}
    both = [r for r in rows if all(r[n] for n in names)]
    gm_common = {n: geomean([r[n] for r in both]) for n in names}
    best_rust = [max(r["rust-literal"] or 0, r["rust-optimized"] or 0) for r in both]
    ratio_safe = geomean([r["cython-safe"] / b for r, b in zip(both, best_rust)])
    ratio_unsafe = geomean([r["cython-unsafe"] / b for r, b in zip(both, best_rust)])
    ratio_safe_unsafe = geomean([r["cython-safe"] / r["cython-unsafe"] for r in both])
    print("geomean (all available):  " + "  ".join(f"{n} {gm[n]:.1f}x" for n in names))
    print(f"geomean (on {len(both)} functions with all 4): " + "  ".join(f"{n} {gm_common[n]:.1f}x" for n in names))
    print(f"cython-safe / best Rust: {ratio_safe:.2f}   cython-unsafe / best Rust: {ratio_unsafe:.2f}   "
          f"safe / unsafe: {ratio_safe_unsafe:.2f}")
    cost = sum((r.get("cython-unsafe-cost") or 0) + (r.get("cython-safe-cost") or 0) for r in rows)
    print(f"Cython synthesis cost: ${cost:.2f}")
    out = {"rows": rows, "geomean_all": gm, "geomean_common": gm_common, "n_common": len(both),
           "cython_safe_over_best_rust": ratio_safe, "cython_unsafe_over_best_rust": ratio_unsafe,
           "cython_safe_over_unsafe": ratio_safe_unsafe, "cython_cost_usd": cost}
    (REPO / "benchmarks" / "results" / "backend_compare.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "inputs":
        cmd_inputs()
    elif cmd == "rust":
        cmd_rust()
    elif cmd == "cython":
        cmd_cython(sys.argv[2:])
    elif cmd == "bench":
        cmd_bench()
    elif cmd == "report":
        cmd_report()
    elif cmd == "child":
        child(sys.argv[2])
