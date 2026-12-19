"""Reproducible end-to-end benchmark runner.

For every workload it measures, with N repeated runs (median, min, stdev):

    python        plain CPython
    rit-off       `rit run` with natives disabled (RIT_DISABLE=1): launcher overhead
    rit-profile   `rit profile` (profiling overhead; types + cProfile)
    rit           `rit run` with the cached natives active
    rit-cold      first `rit run` after the extension files are rewritten (cold load)

and checks that stdout is byte-identical across configurations. Optimisation
costs (synthesis, build, validation, USD), measured speedups per strategy and
break-even points are read from the RiT cache.

    python benchmarks/run.py --rit-home DIR [--repeat 7] [--only primes,strings] [--out results.json]

The script never synthesises: run `rit profile` + `rit optimize` first (see
benchmarks/README.md). It only measures.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

WORKLOADS = {
    "primes": "python/primes.py",
    "nested_loops": "python/nested_loops.py",
    "strings": "python/strings.py",
    "dicts": "python/dicts.py",
    "lists": "python/lists.py",
    "inversions": "python/inversions.py",
    "json_transform": "python/json_transform.py",
    "torch_small_ops": "pytorch/small_ops.py",
    "torch_preprocess": "pytorch/preprocess.py",
    "torch_orchestration": "pytorch/orchestration.py",
    # needs `datasets` + `rouge-score` and the CNN/DM test split (downloaded on first run)
    "rouge_lead3": "ml/rouge_lead3.py",
}


def run(cmd, env):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=REPO)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{p.stderr[-2000:]}")
    return dt, p.stdout, p.stderr


def stats(xs):
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs),
            "stdev": statistics.stdev(xs) if len(xs) > 1 else 0.0, "n": len(xs)}


def touch_extensions(rit_home: Path, script: str):
    """Rewrite the active extension files (same bytes, new inode) to measure a cold load."""
    idx = json.loads((rit_home / "index.json").read_text())
    for e in idx["files"].get(os.path.realpath(script), []):
        so = Path(e["so"])
        tmp = so.with_suffix(".tmp")
        shutil.copy(so, tmp)
        os.replace(tmp, so)


def entries_for(rit_home: Path, script: str):
    out = []
    for meta in (rit_home / "entries").glob("*/meta.json"):
        m = json.loads(meta.read_text())
        if os.path.realpath(m.get("file", "")) == os.path.realpath(script):
            out.append({k: m.get(k) for k in ("qualname", "signature", "status", "strategy", "speedup", "reason",
                                              "strategy_results", "costs", "economics", "provider", "updated")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rit-home", required=True)
    ap.add_argument("--repeat", type=int, default=7)
    ap.add_argument("--only")
    ap.add_argument("--out", default=str(HERE / "results" / "pure_python.json"))
    a = ap.parse_args()
    home = Path(a.rit_home).resolve()
    base_env = dict(os.environ, RIT_HOME=str(home), RIT_QUIET="1", PYTHONHASHSEED="0")
    py = sys.executable
    rit = [py, "-m", "rust_in_time.cli"]
    names = a.only.split(",") if a.only else list(WORKLOADS)
    results = {"machine": machine_info(), "repeat": a.repeat, "workloads": {}}
    for name in names:
        script = str(HERE / WORKLOADS[name])
        print(f"== {name}", flush=True)
        res: dict = {"script": WORKLOADS[name]}
        outs = {}
        cfgs = {
            "python": ([py, script], base_env),
            "rit-off": ([*rit, "run", script], dict(base_env, RIT_DISABLE="1")),
            "rit": ([*rit, "run", script], dict(base_env, RIT_STATS="1", RIT_QUIET="")),
        }
        # warm-up (file system caches, first-load verification of extensions)
        for cmd, env in cfgs.values():
            run(cmd, env)
        times = {k: [] for k in cfgs}
        for _ in range(a.repeat):  # interleave configurations to spread drift/noise evenly
            for k, (cmd, env) in cfgs.items():
                dt, out, err = run(cmd, env)
                times[k].append(dt)
                outs[k] = out
                if k == "rit":
                    res["native_stats"] = [line for line in err.splitlines() if " calls, " in line]
        for k, v in times.items():
            res[k] = stats(v)
        # profiling overhead (does not modify the cache: profiles go to a scratch RIT_HOME copy)
        prof_home = home.parent / (home.name + "-profbench")
        prof_home.mkdir(exist_ok=True)
        pt = [run([*rit, "profile", script], dict(base_env, RIT_HOME=str(prof_home)))[0] for _ in range(max(3, a.repeat // 2))]
        res["rit-profile"] = stats(pt)
        # cold start: first load of a freshly written extension
        cold = []
        for _ in range(3):
            touch_extensions(home, script)
            cold.append(run(*cfgs["rit"])[0])
        res["rit-cold"] = stats(cold)
        res["identical_output"] = len(set(outs.values())) == 1
        res["speedup_end_to_end"] = res["python"]["median"] / res["rit"]["median"]
        res["launcher_overhead_s"] = res["rit-off"]["median"] - res["python"]["median"]
        res["profiling_overhead_x"] = res["rit-profile"]["median"] / res["python"]["median"]
        res["entries"] = entries_for(home, script)
        results["workloads"][name] = res
        print(f"   python {res['python']['median']:.3f}s  rit-off {res['rit-off']['median']:.3f}s  "
              f"rit {res['rit']['median']:.3f}s  (x{res['speedup_end_to_end']:.2f})  cold {res['rit-cold']['median']:.3f}s  "
              f"profile x{res['profiling_overhead_x']:.2f}  identical={res['identical_output']}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=1))
    print(f"wrote {a.out}")


def machine_info():
    import platform

    info = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine()}
    try:
        info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                     text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        info["torch"] = torch.__version__
    except Exception:  # noqa: BLE001
        pass
    return info


if __name__ == "__main__":
    main()
