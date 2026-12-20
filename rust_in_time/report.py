"""Human-readable report: profile, candidates, active optimisations, run history."""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

from . import cache
from .candidates import OTHER_THREAD, busy_time, select_candidates
from .config import settings
from .profiler import load_profile


def _short(path: str, n: int = 48) -> str:
    p = path.replace(os.path.expanduser("~"), "~")
    return p if len(p) <= n else "..." + p[-(n - 3):]


def _economics(c, backend: str) -> str:
    if c.worth_it:
        return (f"ELIGIBLE ({backend}) est. save {c.est_saving_per_run:.3f}s/run, "
                f"break-even ~{c.est_break_even_runs:.0f} runs")
    return f"eligible ({backend}) but not worth it (est. save {c.est_saving_per_run:.4f}s/run)"


def _verdict(rust, units: list) -> str:
    """One row's verdict over both backends, as ``rit optimize`` sees it: Rust first; otherwise
    the Cython unit (or a per-subclass specialisation of it); otherwise the binding reason, which
    is the Cython one when Cython analysed the row (it is the more permissive backend)."""
    if rust is not None and rust.eligible:
        return _economics(rust, "Rust")
    ok = [u for u in units if u.eligible]
    if ok:
        best = max(ok, key=lambda u: (u.worth_it, u.est_saving_per_run))
        return _economics(best, "Cython" + (f", as {best.qualname}" if best.specialized_from else ""))
    if units:
        base = units[0]
        specs = [u for u in units if u.specialized_from]
        if base.reasons and base.reasons[0].startswith("receivers are always subclasses") and specs:
            base = specs[0]
        return "rejected: " + (base.reasons[0] if base.reasons else "?")
    if rust is None:
        return "below threshold"
    return "rejected: " + (rust.reasons[0] if rust.reasons else "?")


def report(pd: Path, strategies: tuple | None = None) -> str:
    """``strategies``: the configured synthesis strategies; the verdicts cover Cython only when
    it is among them and installed, as in ``rit optimize``."""
    from .optimizer import _cython_available

    prof, _ = load_profile(pd)
    use_cython = "cython" in (strategies or ("cython",)) and _cython_available()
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
    if prof.get("other_threads"):
        out.append(f"  Python also ran on {prof['other_threads']} other thread(s). cProfile keeps one call stack "
                   "for all threads, so self times are mixed across them: functions seen on another thread are "
                   "rejected, and the main thread's hottest rows may include time spent waiting for them.")
    out.append("")
    out.append("Top native (C/C++/Rust extension) entries by self time:")
    for r in prof["native_top"][:5]:
        out.append(f"  {r['tottime']:8.3f}s {r['ncalls']:>9} calls  {r['name'][:90]}")
    out.append("")
    out.append("Hot Python functions (self time = Python overhead RiT could remove):")
    out.append(f"  {'self':>8} {'incl':>8} {'calls':>9}  {'function':40s} verdict")
    from .cli import conf

    provider = conf("provider")
    cands = {c.fid: c for c in select_candidates(prof, s, limit=60, provider=provider)}
    units: dict = {}
    if use_cython:
        from .cython_candidates import select_units

        for u in select_units(prof, s, limit=60, provider=provider):
            units.setdefault(u.fid, []).append(u)
    for row in prof["functions"][:15]:
        verdict = _verdict(cands.get(row["id"]), units.get(row["id"], []))
        if verdict == "below threshold" and row.get("other_thread_calls"):
            verdict = "rejected: " + OTHER_THREAD  # its profiled time is not its own: say why, not "small"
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
        runs = [json.loads(line) for line in runs_p.read_text().splitlines() if line.strip()]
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
