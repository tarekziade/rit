"""The optimisation lifecycle ("persistent agentic compilation").

profile -> candidates -> for each worthwhile candidate and observed signature:
    for each strategy: synthesise -> static check -> sandboxed build ->
                       sandboxed validation -> (repair loop on failure)
    select the fastest correct implementation above the speedup threshold
    -> cache (active) or record the rejection with reasons and costs.

The agent is never on the application's critical path: this runs after a
profiled execution (in the background by default) and its results are used by
later executions.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import cache, compiler, sandbox
from .candidates import Candidate, select_candidates
from .config import abi_key, build_fingerprint, log, settings, sha256
from .profiler import load_profile
from .providers import Provider, ProviderError, get_provider
from .rtypes import decode, encode, rust_type
from .transpiler import (
    SYSTEM_PROMPT, SynthesisRequest, build_prompt, extract_rust, input_profile, repair_prompt, static_check,
)


class ConsentError(RuntimeError):
    pass


@dataclass
class Options:
    provider: str
    allow_remote: bool = False
    share_inputs: bool = False
    strategies: tuple = ("literal", "optimized")
    max_candidates: int = 5
    max_attempts: int = 3
    retry: bool = False
    hypothesis_budget: float = 20.0
    only: list = field(default_factory=list)  # restrict to these qualnames


@dataclass
class AttemptLog:
    strategy: str
    attempt: int
    stage: str  # static | build | validate | ok
    ok: bool
    detail: str = ""
    synth_seconds: float = 0.0
    cost_usd: float | None = None
    build_seconds: float = 0.0
    validate_seconds: float = 0.0
    speedup: float | None = None


def _validate(so: Path, modname: str, c: Candidate, sig: list, samples: list, workdir: Path, budget: float,
              oracle: dict | None = None) -> dict:
    # Samples are written once per entry (they can be large) and referenced by path.
    samples_path = workdir.parent / "samples.json"
    if not samples_path.exists():
        samples_path.write_text(json.dumps(samples))
    job = {
        "bundle": c.bundle, "qualname": c.qualname, "so_path": str(so), "modname": modname,
        "signature": sig, "samples_path": str(samples_path), "hypothesis_budget": budget, "seed": 0,
    }
    if oracle and oracle["modname"] != modname:
        job["oracle"] = oracle
    marker = workdir / "validate_current.txt"
    job["marker"] = str(marker)
    jp, op = workdir / "validate_job.json", workdir / "validate_out.json"
    jp.write_text(json.dumps(job))
    if op.exists():
        op.unlink()
    env = {"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin", "HOME": str(workdir),
           "HYPOTHESIS_STORAGE_DIRECTORY": str(workdir / ".hypothesis")}
    def where() -> str:
        return marker.read_text() if marker.exists() else "an unknown input"

    try:
        p, mech = sandbox.run([sys.executable, "-m", "rust_in_time.validator", str(jp), str(op)],
                              writable=[workdir], readable=[samples_path.parent], cwd=workdir, env=env, timeout=budget * 6 + 120,
                              memory_limit=settings().validator_memory_mb << 20)
    except subprocess.TimeoutExpired:
        return {"correct": False, "error": f"validation timed out (possible native hang) on {where()}",
                "failures": []}
    except sandbox.MemoryLimitExceeded as e:
        return {"correct": False, "failures": [],
                "error": f"validator {e} while checking {where()}. If this input is legitimately expensive for the "
                         "Python reference too, it is not your fault; otherwise avoid unbounded allocation."}
    if not op.exists():
        return {"correct": False, "error": f"validator crashed (exit {p.returncode}): {p.stderr[-3000:]}",
                "failures": []}
    res = json.loads(op.read_text())
    res["sandbox"] = mech
    return res


def _failure_feedback(res: dict, share_inputs: bool) -> str:
    if res.get("error"):
        return res["error"]
    lines = []
    for f in res.get("failures", [])[:6]:
        if f["origin"] == "recorded" and not share_inputs:
            lines.append(f"- on a recorded input (not shown, inputs not shared): {f['what']}")
            continue
        lines.append(f"- [{f['origin']}] input {f['args_repr']}: {f['what']}; Python: {f['expected']}; yours: {f['got']}")
    if res.get("impure"):
        lines.append(f"- {res['impure']}")
    return "Differential testing found mismatches against CPython:\n" + "\n".join(lines)


def synthesize_candidate(c: Candidate, sig: list, strategy: str, provider: Provider, opts: Options,
                         samples: list, workroot: Path, oracle: dict | None = None) -> tuple[dict | None, list[AttemptLog]]:
    """Returns (best result for this strategy or None, attempt logs)."""
    decoded = [decode(s) for s in samples]
    req = SynthesisRequest(
        qualname=c.qualname, bundle=c.bundle, params=c.params, signature=sig, return_type=c.return_type,
        strategy=strategy,
        input_profile=input_profile(c.params, decoded) if strategy != "literal" else "",
        examples="\n".join(repr(s)[:400] for s in decoded[:5]) if opts.share_inputs else "",
    )
    argtypes = [rust_type(t) for t in sig]
    logs: list[AttemptLog] = []
    prompt = build_prompt(req)
    for attempt in range(1, opts.max_attempts + 1):
        wd = workroot / f"{strategy}-{attempt}"
        wd.mkdir(parents=True, exist_ok=True)
        (wd / "prompt.md").write_text(prompt)
        al = AttemptLog(strategy, attempt, "synthesize", False)
        logs.append(al)
        try:
            pr = provider.generate(SYSTEM_PROMPT, prompt, context={"qualname": c.qualname, "strategy": strategy})
        except ProviderError as e:
            al.detail = str(e)
            log(f"  {strategy}#{attempt}: provider error: {e}")
            return None, logs
        al.synth_seconds, al.cost_usd = pr.seconds, pr.cost_usd
        (wd / "response.md").write_text(pr.text)
        src = extract_rust(pr.text)
        if src is None:
            al.stage, al.detail = "static", "no Rust code block in response"
            prompt = repair_prompt(req, pr.text[:4000], al.detail)
            continue
        (wd / "generated.rs").write_text(src)
        problems = static_check(src, req)
        if problems:
            al.stage, al.detail = "static", "; ".join(problems)
            log(f"  {strategy}#{attempt}: static check rejected: {al.detail}")
            prompt = repair_prompt(req, src, "Static capability check failed:\n" + "\n".join(problems))
            continue
        modname = f"rit_{sha256(src + ','.join(sig))[:16]}"
        crate = wd / "crate"
        compiler.scaffold(crate, modname, argtypes, src)
        br = compiler.build(crate, wd / "out", modname)
        al.build_seconds = br.seconds
        (wd / "build.log").write_text(br.log)
        if not br.ok and "--> src/lib.rs" in br.log and "--> src/generated.rs" not in br.log:
            # The fixed scaffold failed: a RiT bug the model cannot fix. Do not burn attempts.
            al.stage, al.detail = "build", "scaffold error (RiT bug): " + br.log[-3000:]
            log(f"  {strategy}#{attempt}: scaffold build error (not sent to the model)")
            return None, logs
        if not br.ok:
            al.stage, al.detail = "build", br.log[-3000:]
            log(f"  {strategy}#{attempt}: build failed ({br.seconds:.1f}s)")
            prompt = repair_prompt(req, src, "rustc/cargo errors:\n" + br.log[-5000:])
            continue
        al.stage = "validate"
        res = _validate(br.so_path, modname, c, sig, samples, wd, opts.hypothesis_budget, oracle)
        al.validate_seconds = res.get("seconds", 0.0)
        (wd / "validation.json").write_text(json.dumps(res, indent=1, default=str))
        if not res.get("correct"):
            al.detail = _failure_feedback(res, opts.share_inputs)
            log(f"  {strategy}#{attempt}: validation failed: {al.detail.splitlines()[1] if len(al.detail.splitlines()) > 1 else al.detail[:200]}")
            if res.get("impure"):  # not fixable by the agent: the Python function itself is unsuitable
                return {"impure": res["impure"], "validation": res}, logs
            prompt = repair_prompt(req, src, al.detail)
            continue
        bench = res.get("bench", {})
        al.ok, al.stage, al.speedup = True, "ok", bench.get("speedup")
        log(f"  {strategy}#{attempt}: correct; speedup {bench.get('speedup', 0):.2f}x "
            f"(native fraction {bench.get('native_fraction', 0):.0%})")
        return {"strategy": strategy, "attempt": attempt, "src": src, "so": br.so_path, "modname": modname,
                "validation": res, "speedup": bench.get("speedup", 0.0), "workdir": str(wd)}, logs
    return None, logs


def optimize(profile_dir: Path, opts: Options) -> dict:
    s = settings()
    prof, samples = load_profile(profile_dir)
    provider = get_provider(opts.provider)
    ok, why = provider.available()
    if not ok:
        raise ProviderError(f"provider {provider.describe()} unavailable: {why}")
    if provider.remote and not opts.allow_remote:
        raise ConsentError(
            f"provider {provider.describe()} sends function source code to a remote service. "
            "Re-run with --allow-remote (or `rit config set allow_remote true`) to consent."
        )
    t_start = time.perf_counter()
    cands = select_candidates(prof, s, provider=opts.provider, n_strategies=len(opts.strategies), only=opts.only)
    report: dict = {"created": time.time(), "provider": provider.describe(), "strategies": list(opts.strategies),
                    "candidates": [], "optimized": [], "rejected": []}
    if opts.only:
        # An explicit request overrides the cost model, never the eligibility analysis.
        selected = [c for c in cands if c.eligible and c.qualname in opts.only]
        for c in selected:
            if not c.worth_it:
                log(f"{c.qualname}: cost model says not worth it; optimising anyway (--only)")
    else:
        selected = [c for c in cands if c.eligible and c.worth_it]
    selected = selected[: opts.max_candidates]
    log(f"{len(cands)} hot functions analysed, {sum(c.eligible for c in cands)} eligible, "
        f"{len(selected)} selected for synthesis with {provider.describe()}")
    for c in cands:
        report["candidates"].append(c.to_json())
    total_calls = 0
    for c in selected:
        sig_counts = {}
        for row in prof["functions"]:
            if row.get("id") == c.fid:
                for x in row.get("signatures", []):
                    sig_counts[tuple(x["sig"])] = x["count"]
                    total_calls += x["count"]
        fsamples = samples.get(c.fid, [])
        for sig in c.signatures[:2]:  # specialise for up to two observed signatures
            material = c.key_material(sig)
            key = cache.make_key(material)
            existing = cache.load_meta(key)
            if existing and not opts.retry:
                log(f"{c.qualname}{tuple(sig)}: cached ({existing.get('status')}), skipping")
                continue
            log(f"{c.qualname}({', '.join(sig)}) -> {c.return_type}: synthesising "
                f"[{', '.join(opts.strategies)}]")
            ed = cache.entry_dir(key)
            if ed.exists():
                shutil.rmtree(ed)
            work = ed / "candidates"
            work.mkdir(parents=True)
            results, logs = [], []
            oracle = None
            for strat in opts.strategies:
                r, lg = synthesize_candidate(c, sig, strat, provider, opts, fsamples, work, oracle)
                if r and strat == "literal" and r.get("so"):
                    # The validated literal translation becomes the N-version oracle
                    # for algorithmically different strategies.
                    oracle = {"so_path": str(r["so"]), "modname": r["modname"]}
                logs.extend(lg)
                if r and r.get("impure"):
                    results = []
                    break
                if r:
                    results.append(r)
            share = sig_counts.get(tuple(sig), 0) / max(1, sum(sig_counts.values()))
            meta = {
                "qualname": c.qualname, "file": c.file, "module": c.module if c.module != "__main__" else
                (prof["target"].get("module") or "__main__"),
                "line": c.line, "signature": sig, "return_type": c.return_type, "params": c.params,
                "source_hash": c.source_hash, "deps": c.deps, "deps_hash": c.deps_hash, "constants": c.constants,
                "material": material, "build": build_fingerprint(), "abi": abi_key(), "provider": provider.describe(),
                "call_share": share, "target": prof["target"],
                "economics": {"est_saving_per_run": c.est_saving_per_run, "profiled_cumtime": c.cumtime,
                              "profiled_ncalls": c.ncalls},
                "attempts": [a.__dict__ for a in logs],
                "costs": {
                    "synth_seconds": sum(a.synth_seconds for a in logs),
                    "cost_usd": sum(a.cost_usd or 0 for a in logs),
                    "build_seconds": sum(a.build_seconds for a in logs),
                    "validate_seconds": sum(a.validate_seconds for a in logs),
                },
                "strategy_results": {r["strategy"]: {"speedup": r["speedup"], "attempt": r["attempt"]} for r in results},
            }
            (ed / "bundle.py").write_text(c.bundle)
            best = max(results, key=lambda r: r["speedup"], default=None)
            if best and best["speedup"] >= s.min_speedup:
                so_dst = ed / Path(best["so"]).name
                shutil.copy(best["so"], so_dst)
                (ed / "generated.rs").write_text(best["src"])
                bench = best["validation"].get("bench", {})
                meta.update({
                    "status": "active", "strategy": best["strategy"], "modname": best["modname"], "so": str(so_dst),
                    "so_sha256": compiler.file_sha256(so_dst), "src_sha256": sha256(best["src"]),
                    "speedup": best["speedup"], "bench": bench, "validation": _summary(best["validation"]),
                })
                # Measured economics: break-even in runs of the profiled workload.
                per_run_saving = c.cumtime * share * (1 - 1 / best["speedup"]) if best["speedup"] > 0 else 0
                opt_cost = meta["costs"]["synth_seconds"] + meta["costs"]["build_seconds"] + meta["costs"]["validate_seconds"]
                meta["economics"].update({"measured_speedup": best["speedup"], "opt_seconds": opt_cost,
                                          "est_saving_per_run_measured": per_run_saving,
                                          "break_even_runs": opt_cost / per_run_saving if per_run_saving > 0 else None})
                log(f"{c.qualname}: ACTIVE ({best['strategy']}, {best['speedup']:.2f}x, "
                    f"{meta['costs']['synth_seconds']:.0f}s synthesis, ${meta['costs']['cost_usd']:.3f})")
                report["optimized"].append({"key": key, "qualname": c.qualname, "signature": sig,
                                            "strategy": best["strategy"], "speedup": best["speedup"]})
            else:
                if not results:
                    reason = "no strategy produced a correct implementation"
                elif not best["validation"].get("bench"):
                    reason = "no recorded inputs to benchmark on (inputs were not plain data or too large)"
                else:
                    reason = f"best speedup {best['speedup']:.2f}x below threshold {s.min_speedup}x"
                impure = next((a.detail for a in logs if "mutat" in a.detail or "alias" in a.detail), None)
                meta.update({"status": "rejected", "reason": impure or reason})
                log(f"{c.qualname}: rejected ({meta['reason']})")
                report["rejected"].append({"key": key, "qualname": c.qualname, "signature": sig, "reason": meta["reason"]})
            cache.save_meta(key, meta)
    cache.rebuild_index()
    report["seconds"] = time.perf_counter() - t_start
    (profile_dir / "optimize.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def _summary(v: dict) -> dict:
    return {k: v.get(k) for k in ("counts", "stages", "seconds", "sandbox", "stats")}
