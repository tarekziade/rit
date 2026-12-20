"""`rit suggest`: turn what RiT learned into suggestions for the Python source itself.

For each active cache entry, the model sees the original function, the validated native code that
replaced it and the measured speedups, and is asked whether the native version relies on an
algorithm or data-structure change that would also make the *Python* faster under CPython. A
suggestion is reported only if, in a sandboxed process, it agrees with the original on every
recorded input, on edge values and on Hypothesis-generated inputs, and is measurably faster on the
recorded inputs. Testing is not proof: the report says so.

Function entries over plain data are covered, from either backend (a Rust entry's bundle, or a
Cython unit checked in its real module), and so are Cython methods and units that take objects:
the recorded instances and objects are reused, and argument state is compared by pickled state.
Functions of installed packages and the standard library are reviewed only with `upstream`: the
report lists them apart, as changes to propose to their maintainers, and `--apply` never writes
them (nor methods, which it cannot patch yet).
"""

from __future__ import annotations

import ast
import difflib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from . import cache, sandbox
from .config import log, settings
from .providers import ProviderError
from .rtypes import is_supported
from .transpiler import input_profile

NO_CHANGE = "NO_PYTHON_IMPROVEMENT"
MIN_SPEEDUP = 1.1

SYSTEM_PROMPT = """You review hot Python functions for Rust in Time, a runtime that replaces them with \
validated native code. Your job is the opposite direction: decide whether what made the native version \
fast can be brought back into the Python source, so that every user of the library benefits, with no \
native code. You only write Python 3.13 using the standard library."""

PROMPT = """The function `{name}` (from `{file}`) is hot in a real program. RiT replaced it with native code \
({lang}, strategy `{strategy}`), validated against CPython and measured at {speedup:.1f}x the Python \
original on recorded inputs.{other}

Original Python (with the helpers and constants it uses):
```python
{bundle}
```

Native implementation that replaced it:
```{fence}
{native}
```

Observed arguments:
{profile}

Question: does the native version rely on an algorithm or data-structure change (complexity, a better \
data structure, avoiding repeated work, moving work into C-implemented builtins) that would also make the \
Python itself meaningfully faster under CPython? A speedup that only comes from compilation (typed loops, \
no boxing) does not count.

If not, reply with exactly `{no_change}` followed by one sentence saying why.

If yes, reply with one ```python block defining `{name}` with the same parameters.{method_note} Requirements:
- it returns exactly what the original returns for every input, including edge cases (empty inputs, \
zero, negative numbers, NaN, non-ASCII text), and raises the same exception types where the original raises;
- it leaves its arguments (and `self`, for a method) in exactly the state the original leaves them in;
- standard library only; helpers and imports may be defined in the same block; no global state.
After the block, at most three sentences: what changed and the complexity before and after."""

REPAIR = """{prompt}

Your previous answer:
```python
{previous}
```

It was rejected by differential testing against the original:
{problem}

Reply again following the same instructions (or `{no_change}` if no faster correct version exists)."""

_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


@dataclass
class Options:
    provider: str | None
    allow_remote: bool = False
    share_inputs: bool = False
    retry: bool = False
    only: tuple = ()
    max_attempts: int = 2
    min_speedup: float = MIN_SPEEDUP
    apply: bool = False
    force: bool = False
    upstream: bool = False
    hypothesis_budget: float = 20.0


def extract_python(text: str, name: str) -> str | None:
    blocks = [b for b in _FENCE.findall(text) if re.search(rf"^\s*def {re.escape(name)}\s*\(", b, re.M)]
    return max(blocks, key=len).strip() + "\n" if blocks else None


def _explanation(text: str) -> str:
    tail = text.rsplit("```", 1)[-1].strip() if "```" in text else text.strip()
    return " ".join(tail.split()).lstrip(" .:;,-")[:600]


def strip_known(suggestion: str, bundle: str) -> str:
    """Drop top-level definitions the suggestion repeats unchanged from the original bundle (helpers
    and constants that already exist in the module): they are context, not part of the change."""
    from .candidates import node_hash

    known = {node_hash(n) for n in ast.parse(bundle).body}
    tree = ast.parse(suggestion)
    keep = [n for n in tree.body if node_hash(n) not in known or isinstance(n, (ast.Import, ast.ImportFrom))]
    if len(keep) == len(tree.body):
        return suggestion
    lines = suggestion.splitlines(keepends=True)
    out, prev = [], 0
    for n in tree.body:
        if n in keep:
            continue
        out.append("".join(lines[prev:n.lineno - 1]))
        prev = n.end_lineno
    out.append("".join(lines[prev:]))
    return re.sub(r"\n{3,}", "\n\n\n", "".join(out)).strip("\n") + "\n"


def without_present_imports(suggestion: str, file: str) -> str:
    """The suggestion without the top-level imports its module already has (for display: the diff is
    against the function alone, and `--apply` adds only imports the module lacks)."""
    try:
        mod = ast.parse(Path(file).read_text())
        tree = ast.parse(suggestion)
    except (OSError, SyntaxError, ValueError):
        return suggestion
    have = {ast.dump(n) for n in mod.body if isinstance(n, (ast.Import, ast.ImportFrom))}
    drop = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) and ast.dump(n) in have]
    if not drop:
        return suggestion
    lines = suggestion.splitlines(keepends=True)
    for n in sorted(drop, key=lambda n: n.lineno, reverse=True):
        del lines[n.lineno - 1:n.end_lineno]
    return "".join(lines).lstrip("\n")


def function_source(file: str, qualname: str, line: int) -> str | None:
    """Source of the original definition, as written in its file."""
    try:
        src = Path(file).read_text()
    except OSError:
        return None
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == qualname.split(".")[-1] and node.lineno == line:
            seg = ast.get_source_segment(src, node, padded=True)
            return seg + "\n" if seg else None
    return None


def _feedback(res: dict, share_inputs: bool) -> str:
    if res.get("error"):
        return res["error"][-2000:]
    from .optimizer import PRIVATE_ORIGINS

    lines = []
    for f in res.get("failures", [])[:6]:
        if f["origin"] in PRIVATE_ORIGINS and not share_inputs:
            lines.append(f"- on {PRIVATE_ORIGINS[f['origin']]} (not shown, inputs not shared): {f['what']}")
        else:
            lines.append(f"- [{f['origin']}] input {f['args_repr']}: {f['what']}; original: {f['expected']}; "
                         f"yours: {f['got']}")
    return "\n".join(lines)


def _check(job: dict, workdir: Path) -> dict:
    jp, op = workdir / "check_job.json", workdir / "check_out.json"
    jp.write_text(json.dumps(job))
    if op.exists():
        op.unlink()
    roots = [p for p in job.get("sys_path") or [] if p]
    env = {"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin", "HOME": str(workdir),
           "HYPOTHESIS_STORAGE_DIRECTORY": str(workdir / ".hypothesis")}
    if roots:
        env["PYTHONPATH"] = os.pathsep.join(roots)
    readable = [Path(job["samples_path"]).parent] + [Path(p) for p in roots]
    try:
        p, _ = sandbox.run([sys.executable, "-m", "rust_in_time.suggest_check", str(jp), str(op)],
                           writable=[workdir], readable=readable, cwd=workdir, env=env,
                           timeout=job["hypothesis_budget"] * 6 + 300,
                           memory_limit=settings().validator_memory_mb << 20)
    except subprocess.TimeoutExpired:
        return {"correct": False, "error": "check timed out", "failures": []}
    except sandbox.MemoryLimitExceeded as e:
        return {"correct": False, "error": f"check {e}", "failures": []}
    if not op.exists():
        return {"correct": False, "error": f"checker crashed (exit {p.returncode}): {p.stderr[-2000:]}", "failures": []}
    return json.loads(op.read_text())


def _plain_signature(meta: dict) -> bool:
    sig, ret = meta.get("signature") or [], meta.get("return_type") or ""
    return bool(ret) and all(is_supported(t) for t in sig) and is_supported(ret, as_return=True)


def eligible(meta: dict) -> str | None:
    """Why an entry cannot be covered, or None."""
    ed = cache.entry_dir(meta["key"])
    if meta.get("status") != "active":
        return f"entry is {meta.get('status')}"
    if (ed / "bundle.py").exists() and (ed / "candidates" / "samples.json").exists():
        return None
    if meta.get("backend") == "cython" and (ed / "context.py").exists() and (ed / "samples_obj.pkl").exists():
        return None
    return "no recorded samples"


def is_method(meta: dict) -> bool:
    return meta.get("kind") == "method" or "." in meta.get("qualname", "")


def unit_material(meta: dict) -> tuple[str, list, dict]:
    """(original source shown to the model, decoded samples, checker job fields) for an entry."""
    from .optimizer import _import_root
    from .suggest_check import load_samples

    ed = cache.entry_dir(meta["key"])
    if (ed / "bundle.py").exists():
        job = {"bundle": (ed / "bundle.py").read_text(), "samples_path": str(ed / "candidates" / "samples.json")}
        return job["bundle"], load_samples(job), job
    roots = []
    for mod, f in [(meta.get("module"), meta["file"])] + [(x["module"], x["file"]) for x in
                                                          (meta.get("layers") or []) + (meta.get("external") or [])]:
        r = _import_root(mod, f)
        if r and r not in roots:
            roots.append(r)
    cwd = (meta.get("target") or {}).get("cwd")
    if cwd and cwd not in roots:
        roots.append(cwd)
    job = {"module_ref": True, "module": meta.get("module"), "file": meta["file"], "sys_path": roots,
           "kind": "method" if is_method(meta) else "function",
           "samples_path": str(ed / "samples_obj.pkl"), "samples_format": "pickle"}
    return (ed / "context.py").read_text(), load_samples(job), job


def suggest_entry(meta: dict, provider, opts: Options) -> dict:
    ed = cache.entry_dir(meta["key"])
    out_p = ed / "suggestion.json"
    if out_p.exists() and not opts.retry:
        r = json.loads(out_p.read_text())
        if r.get("suggestion"):
            r["suggestion"] = strip_known(r["suggestion"], unit_material(meta)[0])
        return r
    name = meta["qualname"].rsplit(".", 1)[-1]
    bundle, samples, job_base = unit_material(meta)
    method_note = ""
    if is_method(meta):
        method_note = (f" `{name}` is a method of `{meta['qualname'].rsplit('.', 1)[0]}`: write it as a plain "
                       "top-level function taking `self` first, exactly as the method's body would use it (it is "
                       "checked by calling it with the real recorded instance).")
    backend = meta.get("backend", "rust")
    native_p = ed / ("generated.pyx" if backend == "cython" else "generated.rs")
    native = native_p.read_text() if native_p.exists() else "(not available)"
    sr = meta.get("strategy_results") or {}
    other = ""
    if len(sr) > 1:
        other = " Per strategy: " + ", ".join(f"{k} {v['speedup']:.1f}x" for k, v in sr.items()) + "."
    prompt = PROMPT.format(name=name, file=Path(meta["file"]).name, lang="Cython" if backend == "cython" else "Rust",
                           strategy=meta.get("strategy", "?"), speedup=meta.get("speedup") or 0.0, other=other,
                           bundle=bundle.strip(), fence="cython" if backend == "cython" else "rust",
                           native=native.strip(), profile=input_profile(meta.get("params", []), samples) or "  (none)",
                           no_change=NO_CHANGE, method_note=method_note)
    work = ed / "suggest"
    work.mkdir(exist_ok=True)
    result: dict = {"key": meta["key"], "qualname": meta["qualname"], "file": meta["file"], "line": meta.get("line"),
                    "native_speedup": meta.get("speedup"), "native_strategy": meta.get("strategy"),
                    "backend": backend, "attempts": [], "cost_usd": 0.0, "provider": provider.describe()}
    p = prompt
    for attempt in range(1, opts.max_attempts + 1):
        wd = work / f"attempt-{attempt}"
        wd.mkdir(exist_ok=True)
        (wd / "prompt.md").write_text(p)
        try:
            pr = provider.generate(SYSTEM_PROMPT, p, context={"qualname": meta["qualname"], "strategy": "python"})
        except ProviderError as e:
            result.update(status="error", detail=str(e))
            break
        result["cost_usd"] += pr.cost_usd or 0.0
        result["model"] = pr.model
        (wd / "response.md").write_text(pr.text)
        src = extract_python(pr.text, name)
        if src is None:
            if NO_CHANGE in pr.text:
                result.update(status="no_change", detail=_explanation(pr.text.split(NO_CHANGE, 1)[1]))
            else:
                result.update(status="error", detail="no Python block defining the function in the answer")
            break
        (wd / "suggestion.py").write_text(src)
        job = {**job_base, "qualname": meta["qualname"], "suggestion": src, "signature": meta["signature"],
               "hypothesis_budget": opts.hypothesis_budget}
        res = _check(job, wd)
        (wd / "check.json").write_text(json.dumps(res, indent=1, default=str))
        result["attempts"].append({"attempt": attempt, "correct": res.get("correct"), "counts": res.get("counts"),
                                   "speedup": (res.get("bench") or {}).get("speedup")})
        if res.get("correct"):
            sp = res["bench"]["speedup"]
            result.update(status="improved" if sp >= opts.min_speedup else "not_faster",
                          suggestion=strip_known(src, bundle),
                          explanation=_explanation(pr.text), check=res)
            break
        problem = _feedback(res, opts.share_inputs)
        result.update(status="incorrect", detail=problem)
        log(f"  {name}: suggestion #{attempt} rejected: {problem.splitlines()[0] if problem else '?'}")
        p = REPAIR.format(prompt=prompt, previous=src.strip(), problem=problem, no_change=NO_CHANGE)
    result["created"] = time.time()
    out_p.write_text(json.dumps(result, indent=1, default=str))
    return result


def as_shown(suggestion: str, file: str, original: str) -> str:
    """The suggestion as it would sit in the file: imports the module has dropped, and for a method
    the function indented to the original's column (other top-level statements stay at the top)."""
    shown = without_present_imports(suggestion, file)
    col = len(original) - len(original.lstrip(" "))
    if not col:
        return shown
    try:
        tree = ast.parse(shown)
    except SyntaxError:
        return shown
    lines = shown.splitlines(keepends=True)
    out = []
    for n in tree.body:
        seg = "".join(lines[n.lineno - 1 - len(getattr(n, "decorator_list", [])):n.end_lineno])
        if isinstance(n, ast.FunctionDef) and n.name == original.lstrip().split("(")[0].split()[-1]:
            seg = "".join(" " * col + ln if ln.strip() else ln for ln in seg.splitlines(keepends=True))
        out.append(seg)
    return "\n".join(x.rstrip("\n") + "\n" for x in out)


def render(results: list[dict], skipped: list[tuple[str, str]], upstream: bool = False) -> str:
    imp = sorted((r for r in results if r.get("status") == "improved"),
                 key=lambda r: -r["check"]["bench"]["speedup"])
    where = "of installed packages" if upstream else "of the project itself"
    h = "##" if upstream else "#"
    out = [f"{h} Improvements to propose upstream" if upstream else "# Python improvements found by RiT", ""]
    if upstream:
        out += ["Changes to libraries and the standard library, for their maintainers: RiT never writes them "
                "into an installed package. Run the library's own test suite on a change before proposing it.", ""]
    if not results:
        out.append(f"No function {where} has an active RiT optimisation to review"
                   + (" (" + "; ".join(f"`{q}`: {w}" for q, w in skipped) + ")." if skipped else "."))
        return "\n".join(out) + "\n"
    out.append(f"{len(results)} hot functions {'of installed packages' if upstream else 'of the project'} reviewed: {len(imp)} with a faster pure-Python version, "
               f"{sum(r.get('status') == 'not_faster' for r in results)} correct but not faster, "
               f"{sum(r.get('status') == 'no_change' for r in results)} where only compilation helps, "
               f"{sum(r.get('status') in ('incorrect', 'error') for r in results)} without a correct suggestion. "
               f"Model cost ${sum(r.get('cost_usd') or 0 for r in results):.2f}.")
    out.append("")
    out.append("Each suggestion agreed with the original on every recorded input, on edge values and on "
               "Hypothesis-generated inputs (same result, same exception type, same effect on arguments), and "
               "was timed under CPython on the recorded inputs. That is testing, not proof: review each diff "
               "before applying it.")
    if imp:
        out += ["", "| function | Python speedup | native speedup | checked inputs |", "|---|---|---|---|"]
        for r in imp:
            c, b = r["check"]["counts"], r["check"]["bench"]
            out.append(f"| `{r['qualname']}` ({_short_path(r['file']) if upstream else Path(r['file']).name}:"
                       f"{r['line']}) | **{b['speedup']:.1f}×** | "
                       f"{r['native_speedup'] or 0:.1f}× ({r['native_strategy']}) | "
                       f"{c['recorded']} recorded, {c['edge']} edge, {c['hypothesis']} generated |")
    for r in imp:
        b = r["check"]["bench"]
        out += ["", f"{h}# `{r['qualname']}`: {b['speedup']:.1f}× in plain Python", ""]
        rng = f", {min(b['per_input']):.1f}×–{max(b['per_input']):.1f}× per input" if len(b["per_input"]) > 1 else ""
        out.append(f"`{_short_path(r['file']) if upstream else r['file']}:{r['line']}`. Timed on {b['n_inputs']} recorded inputs: "
                   f"{b['python_seconds'] * 1e3:.3g} ms → {b['suggestion_seconds'] * 1e3:.3g} ms{rng}. "
                   f"The native version RiT installed runs at {r['native_speedup'] or 0:.1f}×.")
        if r.get("explanation"):
            out += ["", r["explanation"]]
        before = function_source(r["file"], r["qualname"], r["line"]) or ""
        shown = as_shown(r["suggestion"], r["file"], before)
        name = _short_path(r["file"]) if upstream else Path(r["file"]).name
        diff = difflib.unified_diff(before.splitlines(keepends=True), shown.splitlines(keepends=True),
                                    fromfile=f"a/{name}", tofile=f"b/{name}")
        out += ["", "```diff", "".join(diff).rstrip(), "```"]
    rest = [r for r in results if r.get("status") != "improved"]
    if rest:
        out += ["", f"{h}# No Python change suggested", ""]
        for r in sorted(rest, key=lambda r: r["qualname"]):
            if r.get("status") == "not_faster":
                why = f"correct, but only {r['check']['bench']['speedup']:.2f}× under CPython"
            else:
                why = {"no_change": "only compilation helps", "incorrect": "no suggestion passed the checks",
                       "error": "error"}.get(r.get("status"), r.get("status"))
                if r.get("detail") and r.get("status") != "incorrect":
                    why += f": {r['detail']}"
            out.append(f"- `{r['qualname']}` ({Path(r['file']).name}): {why}")
    if skipped:
        out += ["", "Not reviewed: " + "; ".join(f"`{q}` ({why})" for q, why in skipped) + "."]
    return "\n".join(out) + "\n"


def _short_path(path: str) -> str:
    """Package-relative path for installed files (``rouge_score/rouge_scorer.py``)."""
    parts = os.path.realpath(path).split(os.sep)
    for marker in ("site-packages", "dist-packages"):
        if marker in parts:
            return "/".join(parts[parts.index(marker) + 1:])
    import sysconfig

    std = os.path.realpath(sysconfig.get_paths()["stdlib"])
    if os.path.realpath(path).startswith(std + os.sep):
        return os.path.relpath(os.path.realpath(path), std)
    return path


UPSTREAM_MIN_SHARE = 0.01  # of profiled Python self time; below it a third-party function is not a bottleneck


def upstream_bottlenecks(profile: dict | None, entries: list[dict], limit: int = 10) -> list[dict]:
    """Third-party hotspots: active RiT entries in installed code, plus the hottest installed
    functions of the profile (at least UPSTREAM_MIN_SHARE of its Python self time) with RiT's verdict
    on each (as `rit report` gives it)."""
    rows: dict = {}
    for m in entries:
        if m.get("status") == "active" and not is_local(m.get("file", "")):
            rows[(m["file"], m["qualname"])] = {"qualname": m["qualname"], "file": m["file"], "self": None,
                                                "verdict": f"served natively by RiT ({m.get('speedup') or 0:.1f}×, "
                                                           f"{m.get('backend', 'rust')})"}
    if profile:
        from .candidates import select_candidates
        from .config import settings as _settings
        from .optimizer import _cython_available
        from .report import _verdict

        st = _settings()
        third = [r for r in profile["functions"] if r.get("file", "").endswith(".py") and not is_local(r["file"])]
        third.sort(key=lambda r: -r["tottime"])
        cands = {c.fid: c for c in select_candidates(profile, st, limit=60)}
        units: dict = {}
        if _cython_available():
            from .cython_candidates import select_units

            for u in select_units(profile, st, limit=60):
                units.setdefault(u.fid, []).append(u)
        py = profile.get("python_tottime") or 1e-9
        for r in [r for r in third if r["tottime"] / py >= UPSTREAM_MIN_SHARE][:limit]:
            q = r.get("qualname") or r["name"]
            key = (r["file"], q)
            row = rows.get(key) or {"qualname": q, "file": r["file"],
                                    "verdict": _verdict(cands.get(r["id"]), units.get(r["id"], []))}
            row["self"], row["share"] = r["tottime"], r["tottime"] / py
            rows[key] = row
    return sorted(rows.values(), key=lambda r: -(r.get("self") or 0))


def render_upstream(rows: list[dict], profiled: bool = False) -> str:
    if not rows:
        if not profiled:
            return ""
        return ("\n## Upstream bottlenecks (third-party code)\n\nNone: no function of an installed package or "
                f"the standard library takes {UPSTREAM_MIN_SHARE:.0%} or more of the profiled Python time.\n")
    out = ["", "## Upstream bottlenecks (third-party code)", "",
           "Hot functions in installed packages and the standard library. `rit suggest` does not rewrite them "
           "(no model call, no patch against `.venv/` or `site-packages`): RiT's native hot-swapping serves them "
           "in place, and an algorithmic fix belongs upstream.", "",
           "| function | file | Python self time | RiT |", "|---|---|---|---|"]
    for r in rows:
        t = f"{r['self']:.3f} s ({r['share']:.0%})" if r.get("self") is not None else "-"
        out.append(f"| `{r['qualname']}` | `{_short_path(r['file'])}` | {t} | {r['verdict'][:140]} |")
    return "\n".join(out) + "\n"


def run(files: set | None, opts: Options, profile: dict | None = None) -> str:
    from .optimizer import ConsentError
    from .providers import get_provider

    results, skipped, todo = [], [], []
    entries = [m for m in cache.all_entries() if files is None or m.get("file") in files]
    for meta in entries:
        if opts.only and meta.get("qualname") not in opts.only:
            continue
        if not is_local(meta.get("file", "")) and not opts.upstream:
            continue  # third-party: listed under upstream bottlenecks unless --upstream asks for a review
        why = eligible(meta)
        if why:
            skipped.append((meta.get("qualname", "?"), why, is_local(meta.get("file", ""))))
            continue
        todo.append((meta, (cache.entry_dir(meta["key"]) / "suggestion.json").exists() and not opts.retry))

    # A provider is needed, and consent to it checked, only when a review calls the model.
    provider = None
    if any(not cached for _, cached in todo):
        if not opts.provider:
            raise ProviderError("no provider: pass --provider (claude, anthropic, ollama:<model>, manual:<dir>)")
        provider = get_provider(opts.provider)
        ok, why = provider.available()
        if not ok:
            raise ProviderError(f"provider {provider.describe()} unavailable: {why}")
        if provider.remote and not opts.allow_remote:
            raise ConsentError(f"provider {provider.describe()} sends function source and native code off this "
                               "machine. Re-run with --allow-remote (or `rit config set allow_remote true`) to "
                               "consent.")
    for meta, cached in todo:
        log(f"{meta['qualname']}: " + ("cached review" if cached else f"reviewing with {provider.describe()}"))
        r = suggest_entry(meta, provider, opts)
        sp = (r.get("check") or {}).get("bench", {}).get("speedup")
        log(f"  {meta['qualname']}: {r.get('status')}" + (f" ({sp:.2f}x in Python)" if sp else ""))
        if r.get("status") in ("improved", "not_faster"):  # cached results: re-judge at this threshold
            r["status"] = "improved" if r["check"]["bench"]["speedup"] >= opts.min_speedup else "not_faster"
        results.append(r)
    local = [r for r in results if is_local(r["file"])]
    md = render(local, [(q, w) for q, w, loc in skipped if loc])
    if opts.upstream:
        md += "\n" + render([r for r in results if not is_local(r["file"])],
                            [(q, w) for q, w, loc in skipped if not loc], upstream=True)
    if opts.apply:
        md += render_applied(apply_all(results, opts))
    md += render_upstream(upstream_bottlenecks(profile, entries), profiled=profile is not None)
    return md


# ---------------------------------------------------------------------------
# --apply: write validated suggestions into local project files
# ---------------------------------------------------------------------------

def is_local(path: str) -> bool:
    """A project file: not inside the interpreter's installation or an installed package."""
    rp = os.path.realpath(path)
    for pre in {sys.prefix, sys.base_prefix, sys.exec_prefix}:
        if rp.startswith(os.path.realpath(pre) + os.sep):
            return False
    parts = rp.split(os.sep)
    return "site-packages" not in parts and "dist-packages" not in parts


def git_problem(path: str) -> str | None:
    """None if the file is tracked by git and has no uncommitted changes (so `git diff` shows exactly
    what --apply wrote and `git checkout` undoes it)."""
    d, name = os.path.dirname(os.path.abspath(path)), os.path.basename(path)
    p = subprocess.run(["git", "-C", d, "ls-files", "--error-unmatch", name], capture_output=True, text=True)
    if p.returncode != 0:
        return "not tracked by git"
    p = subprocess.run(["git", "-C", d, "status", "--porcelain", "--", name], capture_output=True, text=True)
    if p.returncode != 0:
        return "git status failed"
    return "has uncommitted changes" if p.stdout.strip() else None


def _bound_names(stmts: list) -> dict:
    """Top-level name -> statement source kind ("import:<dump>" for imports, else "def")."""
    out: dict = {}
    for n in stmts:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                out[(a.asname or a.name).split(".")[0]] = "import:" + ast.dump(n)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[n.name] = "def"
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                for x in ast.walk(t):
                    if isinstance(x, ast.Name):
                        out[x.id] = "def"
    return out


def patch_source(src: str, name: str, source_hash: str, suggestion: str) -> tuple[str | None, str]:
    """(new module source, "") or (None, reason). Replaces the top-level ``def name`` (which must still
    hash to what was validated) with the suggestion's function, puts the suggestion's helpers right
    before it and its new imports after the module's last top-level import."""
    from .candidates import node_hash

    tree = ast.parse(src)
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(defs) != 1:
        return None, f"{len(defs)} top-level definitions of {name}()"
    node = defs[0]
    if node_hash(node) != source_hash:
        return None, f"{name}() changed since it was validated"
    if node.decorator_list:
        return None, "decorated function"
    stree = ast.parse(suggestion)
    targets = [n for n in stree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(targets) != 1:
        return None, "the suggestion does not define the function exactly once"
    imports = [n for n in stree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    helpers = [n for n in stree.body if n is not targets[0] and n not in imports]
    have = _bound_names(tree.body)
    have.pop(name, None)
    new_imports = []
    for imp in imports:
        bound = _bound_names([imp])
        if all(have.get(k) == v for k, v in bound.items()):
            continue  # already imported the same way
        if any(k in have for k in bound):
            return None, f"import of {', '.join(bound)} would rebind a module-level name"
        new_imports.append(imp)
    clash = sorted(set(_bound_names(helpers)) & set(have))
    if clash:
        return None, f"helper names already used in the module: {', '.join(clash)}"

    def seg(n) -> str:
        return ast.get_source_segment(suggestion, n, padded=False) or ast.unparse(n)

    lines = src.splitlines(keepends=True)
    body = "".join(seg(n) + ("\n\n\n" if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else "\n")
                   for n in helpers) + seg(targets[0]) + "\n"
    lines[node.lineno - 1:node.end_lineno] = [body]
    if new_imports:
        tops = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        if tops:
            at = max(n.end_lineno for n in tops)
        else:
            doc = tree.body[0] if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(
                getattr(tree.body[0], "value", None), ast.Constant) and isinstance(tree.body[0].value.value, str) else None
            at = doc.end_lineno if doc else 0
        text = "".join(seg(n) + "\n" for n in new_imports)
        lines[at:at] = [("\n" if at and not tops else "") + text]
    out = "".join(lines)
    try:
        ast.parse(out)
    except SyntaxError as e:
        return None, f"patched file does not parse: {e}"
    return out, ""


def apply_all(results: list[dict], opts: Options) -> list[dict]:
    """Write every improvement at or above the threshold into its file; returns one record each."""
    done = []
    by_file: dict = {}
    for r in results:
        if r.get("status") == "improved" and r["check"]["bench"]["speedup"] >= opts.min_speedup:
            by_file.setdefault(r["file"], []).append(r)
    for file, rs in sorted(by_file.items()):
        why = None if is_local(file) else "installed package, not a project file: propose it upstream"
        if why is None and not opts.force:
            why = git_problem(file)
            if why:
                why += " (commit first, or pass --force)"
        for r in rs:
            if why or "." in r["qualname"]:
                done.append({"qualname": r["qualname"], "file": file, "applied": False,
                             "reason": why or "a method: --apply patches top-level functions only, edit it by hand"})
                continue
            meta = cache.load_meta(r["key"]) or {}
            src = Path(file).read_text()
            new, reason = patch_source(src, r["qualname"], meta.get("source_hash", ""), r["suggestion"])
            if new is None:
                done.append({"qualname": r["qualname"], "file": file, "applied": False, "reason": reason})
                continue
            Path(file).write_text(new)
            log(f"applied {r['qualname']} ({r['check']['bench']['speedup']:.2f}x) to {file}")
            done.append({"qualname": r["qualname"], "file": file, "applied": True,
                         "speedup": r["check"]["bench"]["speedup"]})
    return done


def render_applied(done: list[dict]) -> str:
    if not done:
        return ""
    out = ["", "## Applied", ""]
    for d in done:
        if d["applied"]:
            out.append(f"- `{d['qualname']}` ({d['speedup']:.1f}×) written to `{d['file']}`")
        else:
            out.append(f"- `{d['qualname']}` not applied ({d['file']}): {d['reason']}")
    if any(d["applied"] for d in done):
        out += ["", "Review with `git diff`, undo with `git checkout -- <file>`. RiT's native entries for these "
                "functions no longer match their source and stop being used; run `rit profile` and "
                "`rit optimize` again to optimise the new code."]
    return "\n".join(out) + "\n"
