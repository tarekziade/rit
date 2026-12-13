"""Deterministic baselines vs agentic synthesis (RQ2).

For every function RiT optimised, time on the *same recorded inputs*:

    python      the original function (CPython 3.13)
    mypyc       the same source compiled by mypyc, annotated with the observed runtime
                types (a deterministic, type-specialised Python->C compiler: no LLM).
                Unannotated empty locals (`d = {}`) become dict[Any, Any]
                (--disable-error-code var-annotated): no manual annotations are added.
    literal     RiT's literal-strategy Rust (validated)
    optimized   RiT's optimized-strategy Rust (validated)

All variants are called through their normal Python entry point (argument
conversion included). Each result is checked for strict equality with Python.

    python benchmarks/baselines.py --rit-home DIR [--out benchmarks/results/baselines.json]
"""

from __future__ import annotations

import argparse
import ast
import importlib.machinery
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rust_in_time.rtypes import decode, strict_equal  # noqa: E402
from rust_in_time.validator import load_extension, time_call  # noqa: E402


def annotate(bundle: str, qualname: str, params: list, sig: list, ret: str) -> str:
    tree = ast.parse(bundle)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == qualname:
            for a, t in zip(node.args.args, sig):
                a.annotation = ast.parse(t.replace("|None", " | None"), mode="eval").body
            node.returns = ast.parse(ret.replace("|None", " | None"), mode="eval").body
    return ast.unparse(tree)


def build_mypyc(src: str, name: str, workdir: Path):
    mod = workdir / f"{name}.py"
    mod.write_text(src)
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-m", "mypyc", "--disable-error-code", "var-annotated", mod.name], cwd=workdir, capture_output=True, text=True,
                       env=dict(os.environ, MYPYC_OPT_LEVEL="3"))
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        return None, dt, (p.stdout + p.stderr)[-1500:]
    so = next(workdir.glob(f"{name}.*.so"), None)
    if so is None:
        return None, dt, "no extension produced"
    sys.path.insert(0, str(workdir))
    try:
        spec = importlib.util.spec_from_file_location(name, so)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    finally:
        sys.path.pop(0)
    return m, dt, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rit-home", required=True)
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "baselines.json"))
    a = ap.parse_args()
    home = Path(a.rit_home)
    rows = []
    for meta_p in sorted(home.glob("entries/*/meta.json")):
        m = json.loads(meta_p.read_text())
        if m.get("status") not in ("active", "deopt") or not m.get("strategy_results"):
            continue
        ed = meta_p.parent
        samples = [decode(s) for s in json.loads((ed / "candidates" / "samples.json").read_text())] \
            if (ed / "candidates" / "samples.json").exists() else None
        if samples is None:
            # older entries embedded samples in the job files: fall back to the profile
            prof_samples = home / "profiles"
            samples = []
            for sp in prof_samples.glob("*/samples.json"):
                d = json.loads(sp.read_text())
                for fid, ss in d.items():
                    pj = json.loads((sp.parent / "profile.json").read_text())
                    for f in pj["functions"]:
                        if f["id"] == fid and f.get("qualname") == m["qualname"] and f["file"] == m["file"]:
                            samples = [decode(s) for s in ss]
        samples = [s for s in samples if len(s) == len(m["signature"])][:12]
        if not samples:
            continue
        bundle = (ed / "bundle.py").read_text()
        ns: dict = {}
        exec(compile(bundle, "<bundle>", "exec"), ns)
        py = ns[m["qualname"]]
        row = {"function": m["qualname"], "file": os.path.basename(m["file"]), "signature": m["signature"],
               "n_inputs": len(samples)}
        expected = [py(*s) for s in samples]
        row["python_s"] = sum(time_call(py, s) for s in samples)
        # mypyc
        with tempfile.TemporaryDirectory(prefix="rit-mypyc-") as td:
            name = f"mypyc_{m['qualname']}_{ed.name[:8]}"
            src = annotate(bundle, m["qualname"], m["params"], m["signature"], m["return_type"])
            mod, build_s, err = build_mypyc(src, name, Path(td))
            row["mypyc_build_s"] = build_s
            if mod is None:
                row["mypyc_error"] = err
            else:
                f = getattr(mod, m["qualname"])
                ok = all(strict_equal(f(*s), e) for s, e in zip(samples, expected))
                row["mypyc_correct"] = ok
                row["mypyc_s"] = sum(time_call(f, s) for s in samples)
        # RiT strategies (validated artifacts kept in candidates/)
        for strat in ("literal", "optimized"):
            r = (m.get("strategy_results") or {}).get(strat)
            if not r:
                continue
            outdir = ed / "candidates" / f"{strat}-{r['attempt']}" / "out"
            so = next(outdir.glob("*.so"), None)
            if so is None:
                continue
            modname = so.name.split(".")[0]
            ext = load_extension(str(so), modname)
            ext.set_fallback(py)
            ext.set_shadow(0, 0)
            ok = all(strict_equal(ext.dispatch(*s), e) for s, e in zip(samples, expected))
            row[f"{strat}_correct"] = ok
            row[f"{strat}_s"] = sum(time_call(ext.dispatch, s) for s in samples)
        for k in ("mypyc", "literal", "optimized"):
            if f"{k}_s" in row:
                row[f"{k}_speedup"] = row["python_s"] / row[f"{k}_s"]
        rows.append(row)
        print(f"{row['file']:16s} {row['function']:18s} python 1.00x | " + " | ".join(
            f"{k} {row.get(k + '_speedup', float('nan')):8.2f}x" for k in ("mypyc", "literal", "optimized")),
              flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
