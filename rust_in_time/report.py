"""Human-readable report: profile, candidates, active optimisations, run history."""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

from . import cache
from .candidates import busy_time, select_candidates
from .config import settings
from .profiler import load_profile


def _short(path: str, n: int = 48) -> str:
    p = path.replace(os.path.expanduser("~"), "~")
    return p if len(p) <= n else "..." + p[-(n - 3):]


def report(pd: Path) -> str:
    prof, _ = load_profile(pd)
    s = settings()
    out = []
    t = prof["target"]
    out.append(f"Target: {t.get('arg0') or t.get('path') or '-m ' + t.get('module', '')}")
    out.append(f"Profiled wall time: {prof['wall_time']:.3f}s | profiled self-time: Python "
               f"{prof['python_tottime']:.3f}s ({prof['python_share']:.0%}), native {prof['native_tottime']:.3f}s")
    wait = prof["native_tottime"] + prof["python_tottime"] - busy_time(prof)
    if wait > 0.01:
        out.append(f"  of which {wait:.3f}s blocked in native waits (poll, locks, sleep): left out of the "
                   "hotness threshold")
    out.append("")
    out.append("Top native (C/C++/Rust extension) entries by self time:")
    for r in prof["native_top"][:5]:
        out.append(f"  {r['tottime']:8.3f}s {r['ncalls']:>9} calls  {r['name'][:90]}")
    out.append("")
    out.append("Hot Python functions (self time = Python overhead RiT could remove):")
    out.append(f"  {'self':>8} {'incl':>8} {'calls':>9}  {'function':40s} verdict")
    cands = {c.fid: c for c in select_candidates(prof, s, limit=60)}
    for row in prof["functions"][:15]:
        c = cands.get(row["id"])
        if c is None:
            verdict = "below threshold"
        elif c.eligible:
            verdict = (f"ELIGIBLE est. save {c.est_saving_per_run:.3f}s/run, break-even ~{c.est_break_even_runs:.0f} runs"
                       if c.worth_it else f"eligible but not worth it (est. save {c.est_saving_per_run:.4f}s/run)")
        else:
            verdict = "rejected: " + (c.reasons[0] if c.reasons else "?")
        name = f"{row.get('qualname', row['name'])} ({_short(row['file'], 30)}:{row['line']})"
        out.append(f"  {row['tottime']:8.3f} {row['cumtime']:8.3f} {row['ncalls']:>9}  {name[:40]:40s} {verdict[:110]}")
    out.append("")
    if os.environ.get("RIT_METHOD_WHATIF", "1") != "0":
        from .methods import method_whatif, summarize

        verdicts = method_whatif(prof, s)
        if verdicts:
            out.extend(summarize(verdicts, prof))
            out.append("")
    files = {f["file"] for f in prof["functions"]}
    entries = [m for m in cache.all_entries() if m.get("file") in files]
    out.append(f"Cache entries for this target: {len(entries)}")
    for m in entries:
        econ = m.get("economics", {})
        be = econ.get("break_even_runs")
        costs = m.get("costs", {})
        sp = f"{m['speedup']:.2f}x" if m.get("speedup") else "-"
        out.append(f"  {m['key']} {m.get('status'):8s} {m.get('qualname')}({', '.join(m.get('signature', []))}) "
                   f"strategy={m.get('strategy', '-')} speedup={sp} "
                   f"cost={costs.get('synth_seconds', 0):.0f}s synth + {costs.get('build_seconds', 0):.0f}s build + "
                   f"{costs.get('validate_seconds', 0):.0f}s validate, ${costs.get('cost_usd', 0):.3f}"
                   + (f", break-even ~{be:.1f} runs" if be else "")
                   + (f" | reason: {m['reason']}" if m.get("reason") else ""))
        for strat, r in (m.get("strategy_results") or {}).items():
            out.append(f"      {strat:10s} {r['speedup']:.2f}x (attempt {r['attempt']})")
    runs_p = pd / "runs.jsonl"
    if runs_p.exists():
        runs = [json.loads(l) for l in runs_p.read_text().splitlines() if l.strip()]
        prof_runs = [r["wall"] for r in runs if r["mode"] == "profile"]
        plain = [r["wall"] for r in runs if r["mode"] == "run" and not r.get("natives")]
        nat = [r["wall"] for r in runs if r["mode"] == "run" and r.get("natives")]
        out.append("")
        out.append(f"Runs: {len(runs)} total")
        if prof_runs:
            out.append(f"  profiled runs:            median {statistics.median(prof_runs):.3f}s (n={len(prof_runs)})")
        if plain:
            out.append(f"  runs without natives:     median {statistics.median(plain):.3f}s (n={len(plain)})")
        if nat:
            out.append(f"  runs with natives active: median {statistics.median(nat):.3f}s (n={len(nat)})")
        if prof_runs and plain:
            out.append(f"  profiling overhead:       {statistics.median(prof_runs) / statistics.median(plain):.2f}x")
        last = next((r for r in reversed(runs) if r.get("natives")), None)
        if last:
            for st in last["natives"]:
                out.append(f"  last run {st['qualname']}: {st['calls']} calls, {st['native_ok']} native, "
                           f"{st['guard_fallbacks']} guard fallbacks, {st['runtime_fallbacks']} overflow fallbacks, "
                           f"{st['shadow_checks']} shadow checks, {st['shadow_mismatches']} mismatches")
    return "\n".join(out)
