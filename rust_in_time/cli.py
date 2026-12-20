"""``rit`` command line.

    rit app.py [args]          adaptive lifecycle: profile on first run, optimise
                               (background), use cached natives on later runs
    rit -m module [args]       same for a module
    rit run app.py             run with cached optimisations only
    rit profile app.py         profile (types, inputs, hotspots) without optimising
    rit optimize [app.py]      synthesise / build / validate / cache
    rit tune app.py [args]     profile, optimise, re-profile with the natives installed, repeat
                               until no new hotspot is worth optimising (RIT_TUNE_ROUNDS, default 3)
    rit report [app.py]        profile, candidates, active optimisations, runs
    rit suggest [app.py]       report faster pure-Python versions of the functions RiT optimised
    rit cache list|show|disable|enable|rm|clear|gc
    rit config get|set KEY [VALUE]
    rit providers              list synthesis backends and availability
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from . import cache
from .config import env_flag, log, rit_home, sha256

SUBCOMMANDS = {"run", "profile", "tune", "optimize", "report", "suggest", "cache", "config", "providers", "help", "--help", "-h"}


# ---------------------------------------------------------------------------
# Targets and configuration
# ---------------------------------------------------------------------------

def target_of(argv: list[str]) -> tuple[dict, list[str]]:
    if not argv:
        raise SystemExit("rit: missing target (script path or -m module)")
    if argv[0] == "-m":
        if len(argv) < 2:
            raise SystemExit("rit: -m requires a module name")
        return {"kind": "module", "module": argv[1], "id": sha256("module:" + argv[1] + ":" + os.getcwd())[:16]}, argv[2:]
    path = os.path.realpath(argv[0])
    if not os.path.exists(path):
        raise SystemExit(f"rit: can't open file '{argv[0]}': No such file")
    return {"kind": "script", "path": path, "arg0": argv[0], "id": sha256("script:" + path)[:16]}, argv[1:]


def profile_dir(target: dict) -> Path:
    return rit_home() / "profiles" / target["id"]


def config_path() -> Path:
    return rit_home() / "config.json"


def load_config() -> dict:
    try:
        return json.loads(config_path().read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def conf(key: str, default=None):
    env = os.environ.get("RIT_" + key.upper())
    if env is not None:
        if env.lower() in ("1", "true", "yes", "on"):
            return True
        if env.lower() in ("0", "false", "no", "off"):
            return False
        return env
    return load_config().get(key, default)


# ---------------------------------------------------------------------------
# Execution modes
# ---------------------------------------------------------------------------

def _execute(target: dict, args: list[str]) -> int:
    from . import runtime

    runtime.install_import_hook()
    try:
        if target["kind"] == "module":
            runtime.run_module(target["module"], args)
        else:
            runtime.run_script(target["arg0"], args)
        return 0
    except SystemExit as e:
        code = e.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        print(code, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except BaseException:  # noqa: BLE001 - mirror the interpreter's behaviour
        etype, value, tb = sys.exc_info()
        # drop RiT's own frames from the traceback
        while tb is not None and "rust_in_time" in tb.tb_frame.f_code.co_filename:
            tb = tb.tb_next
        traceback.print_exception(etype, value, tb)
        return 1


def cmd_run(target: dict, args: list[str]) -> int:
    from . import runtime

    t0 = time.perf_counter()
    code = _execute(target, args)
    _flush()
    runtime.record_run(profile_dir(target), "run", time.perf_counter() - t0, code)
    return code


def cmd_profile(target: dict, args: list[str]) -> int:
    from . import runtime  # noqa: F401 - import RiT itself before profiling starts
    from . import optimizer, report  # noqa: F401
    from .profiler import Profile, save_profile

    with Profile() as p:
        code = _execute(target, args)
        _flush()
    prof, samples = p.collect(target)
    pd = profile_dir(target)
    save_profile(prof, samples, pd, getattr(p, "obj_samples", None))
    runtime.record_run(pd, "profile", p.wall, code)
    n_typed = sum(1 for f in prof["functions"] if "qualname" in f)
    log(f"profiled in {p.wall:.2f}s: Python {prof['python_share']:.0%} / native {1 - prof['python_share']:.0%} "
        f"of profiled time, {len(prof['functions'])} hot functions ({n_typed} with runtime types) -> {pd}")
    return code


def _flush():
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


def _optimize_options(ns_provider=None, allow_remote=None, share_inputs=None, strategies=None, only=None,
                      retry=False, max_candidates=None):
    from .optimizer import Options

    provider = ns_provider or conf("provider")
    if not provider:
        return None
    return Options(
        provider=provider,
        allow_remote=bool(allow_remote if allow_remote is not None else conf("allow_remote", False)),
        share_inputs=bool(share_inputs if share_inputs is not None else conf("share_inputs", False)),
        strategies=tuple((strategies or conf("strategies", "literal,optimized,cython")).split(",")),
        only=[q for o in (only or []) for q in o.split(",") if q],
        retry=retry,
        max_candidates=int(max_candidates or conf("max_candidates", 5)),
    )


def cmd_auto(target: dict, args: list[str]) -> int:
    pd = profile_dir(target)
    if (pd / "profile.json").exists() and not env_flag("RIT_REPROFILE"):
        return cmd_run(target, args)
    code = cmd_profile(target, args)
    opts = _optimize_options()
    if opts is None:
        log("no synthesis provider configured; run `rit optimize --provider claude --allow-remote "
            f"{target.get('arg0') or '-m ' + target.get('module', '')}` (or `rit config set provider ...`)")
        return code
    mode = conf("optimize_mode", "background")
    if mode == "sync":
        _run_optimize(pd, opts)
    else:
        logf = pd / "optimize.log"
        cmdline = [sys.executable, "-m", "rust_in_time.cli", "optimize", "--profile-dir", str(pd)]
        with open(logf, "ab") as lf:
            subprocess.Popen(cmdline, stdout=lf, stderr=lf, stdin=subprocess.DEVNULL, start_new_session=True)
        log(f"optimising in the background with {opts.provider} (log: {logf}); later runs use the results")
    return code


def _run_optimize(pd: Path, opts) -> int:
    from .optimizer import ConsentError, optimize
    from .providers import ProviderError

    try:
        rep = optimize(pd, opts)
    except (ConsentError, ProviderError) as e:
        log(str(e))
        return 2
    log(f"optimisation finished in {rep['seconds']:.0f}s: {len(rep['optimized'])} active, "
        f"{len(rep['rejected'])} rejected")
    return 0


_WARM = """
import importlib.machinery, importlib.util, sys
for so, mod in zip(sys.argv[1::2], sys.argv[2::2]):
    try:
        spec = importlib.util.spec_from_file_location(mod, so, loader=importlib.machinery.ExtensionFileLoader(mod, so))
        importlib.util.module_from_spec(spec)
    except Exception:
        pass
"""


def _warm_natives(entries: list[dict]) -> None:
    """Load every cached native once in a throwaway interpreter. The first load of a newly written
    extension can take seconds (macOS checks its signature), which would otherwise land in the next
    round's profile and shrink every remaining hotspot's share below the cost model's floor."""
    pairs = []
    for e in entries:
        for t in e.get("tiers") or [e]:
            if t.get("so") and t.get("modname"):
                pairs += [t["so"], t["modname"]]
    if pairs:
        subprocess.call([sys.executable, "-c", _WARM, *pairs], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def cmd_tune(target: dict, args: list[str]) -> int:
    """Profile and optimise in rounds. Each round profiles with the previous rounds' natives
    installed, so the functions that dominate what is left get their turn; it stops when a round
    synthesises nothing new (everything worth it is cached) or after RIT_TUNE_ROUNDS rounds."""
    from .optimizer import ConsentError, optimize
    from .providers import ProviderError

    opts = _optimize_options()
    if opts is None:
        log("no synthesis provider configured (`rit config set provider ...`)")
        return 2
    rounds = int(os.environ.get("RIT_TUNE_ROUNDS") or conf("tune_rounds", 3))
    pd = profile_dir(target)
    history = []
    code = 0
    for r in range(1, rounds + 1):
        if (pd / "profile.json").exists():
            os.replace(pd / "profile.json", pd / f"profile.before-round{r}.json")
        entries = [e for v in cache.load_index()["files"].values() for e in v]
        n_native = len(entries)
        _warm_natives(entries)
        log(f"tune round {r}/{rounds}: profiling with {n_native} cached native(s) installed")
        # A fresh interpreter per round: the target's modules must be imported again for the
        # natives synthesised by the previous round to be wired in.
        tgt = ["-m", target["module"]] if target["kind"] == "module" else [target["arg0"]]
        code = subprocess.call([sys.executable, "-m", "rust_in_time.cli", "profile", *tgt, *args])
        if code:
            log(f"tune: the program exited with {code}; stopping")
            break
        prof = json.loads((pd / "profile.json").read_text())
        try:
            rep = optimize(pd, opts)
        except (ConsentError, ProviderError) as e:
            log(str(e))
            return 2
        rejected = [o for o in rep["rejected"] if not o.get("skipped")]
        history.append({"round": r, "profiled_wall": prof.get("wall_time"), "natives_installed": n_native, "python_share": prof.get("python_share"),
                        "new_active": [o["qualname"] for o in rep["optimized"]],
                        "new_rejected": [o["qualname"] for o in rejected], "seconds": rep["seconds"]})
        log(f"tune round {r}: {len(rep['optimized'])} new active, {len(rejected)} rejected "
            f"({rep['seconds']:.0f}s)")
        if not rep["optimized"] and not rejected:
            log("tune: nothing new worth optimising; converged")
            break
    (pd / "tune.json").write_text(json.dumps(history, indent=1))
    return code


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def _latest_profile_dir() -> Path | None:
    root = rit_home() / "profiles"
    dirs = [d for d in root.glob("*") if (d / "profile.json").exists()] if root.exists() else []
    return max(dirs, key=lambda d: (d / "profile.json").stat().st_mtime) if dirs else None


def cmd_optimize(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="rit optimize")
    ap.add_argument("target", nargs="*", help="script path or -m module (default: most recent profile)")
    ap.add_argument("--profile-dir")
    ap.add_argument("--provider", help="claude[:model] | anthropic[:model] | ollama:<model> | manual:<dir>")
    ap.add_argument("--allow-remote", action="store_true", default=None,
                    help="consent to sending function source to a remote model")
    ap.add_argument("--share-inputs", action="store_true", default=None,
                    help="also send representative recorded inputs (off by default)")
    ap.add_argument("--strategies", help="comma separated: literal,optimized,cython (cython also enables methods and object-taking functions)")
    ap.add_argument("--only", action="append", help="optimise only these functions (comma-separated or repeatable); overrides the cost model")
    ap.add_argument("--retry", action="store_true", help="re-synthesise even if a cache entry exists")
    ap.add_argument("--max-candidates", type=int)
    ns = ap.parse_args(argv)
    if ns.profile_dir:
        pd = Path(ns.profile_dir)
    elif ns.target:
        t = ns.target if ns.target[0] != "-m" else ns.target
        pd = profile_dir(target_of(t)[0])
    else:
        pd = _latest_profile_dir()
    if pd is None or not (pd / "profile.json").exists():
        log("no profile found; run `rit profile <script>` first")
        return 2
    opts = _optimize_options(ns.provider, ns.allow_remote, ns.share_inputs, ns.strategies, ns.only, ns.retry,
                             ns.max_candidates)
    if opts is None:
        log("no provider: pass --provider (claude, anthropic, ollama:<model>, manual:<dir>)")
        return 2
    return _run_optimize(pd, opts)


def cmd_report(argv: list[str]) -> int:
    from .report import report

    pd = profile_dir(target_of(argv)[0]) if argv else _latest_profile_dir()
    if pd is None or not (pd / "profile.json").exists():
        log("no profile found")
        return 2
    print(report(pd, tuple(conf("strategies", "literal,optimized,cython").split(","))))
    return 0


def cmd_suggest(argv: list[str]) -> int:
    import argparse

    from .optimizer import ConsentError
    from .providers import ProviderError
    from .suggest import Options, run

    ap = argparse.ArgumentParser(prog="rit suggest", description="For each active optimisation, ask the model "
                                 "whether the native version's algorithm would also speed up the Python, and "
                                 "report suggestions that pass differential testing and are faster under CPython.")
    ap.add_argument("target", nargs="*", help="script path or -m module (default: every active cache entry)")
    ap.add_argument("--provider", help="claude[:model] | anthropic[:model] | ollama:<model> | manual:<dir>")
    ap.add_argument("--allow-remote", action="store_true", default=None,
                    help="consent to sending function source and native code to a remote model")
    ap.add_argument("--share-inputs", action="store_true", default=None,
                    help="show failing recorded inputs to the model when a suggestion is rejected")
    ap.add_argument("--only", action="append", help="review only these functions (comma-separated or repeatable)")
    ap.add_argument("--retry", action="store_true", help="ask again even if a suggestion is cached")
    ap.add_argument("--out", help="also write the Markdown report to this file")
    ap.add_argument("--min-speedup", type=float, default=1.1,
                    help="speedup under CPython a suggestion needs to count (and to be applied); default 1.1")
    ap.add_argument("--apply", action="store_true",
                    help="write suggestions at or above --min-speedup into local project files (never installed "
                         "packages); each file must be tracked by git with no uncommitted changes")
    ap.add_argument("--force", action="store_true", help="with --apply: skip the git checks")
    ap.add_argument("--upstream", action="store_true",
                    help="also review optimised functions of installed packages and the standard library, "
                         "reported apart as changes to propose to their maintainers (never applied)")
    ns = ap.parse_args(argv)
    provider = ns.provider or conf("provider")  # needed only if a function has no cached review
    files, profile = None, None
    if ns.target:
        pd = profile_dir(target_of(ns.target)[0])
        if not (pd / "profile.json").exists():
            log("no profile found for this target; run `rit profile` first")
            return 2
        profile = json.loads((pd / "profile.json").read_text())
        files = {f["file"] for f in profile["functions"]}
    opts = Options(provider=provider,
                   allow_remote=bool(ns.allow_remote if ns.allow_remote is not None else conf("allow_remote", False)),
                   share_inputs=bool(ns.share_inputs if ns.share_inputs is not None else conf("share_inputs", False)),
                   retry=ns.retry, only=tuple(q for o in (ns.only or []) for q in o.split(",") if q),
                   min_speedup=ns.min_speedup, apply=ns.apply, force=ns.force, upstream=ns.upstream)
    try:
        md = run(files, opts, profile)
    except (ConsentError, ProviderError) as e:
        log(str(e))
        return 2
    if ns.out:
        Path(ns.out).write_text(md)
        log(f"report written to {ns.out}")
    print(md)
    return 0


def cmd_cache(argv: list[str]) -> int:
    sub = argv[0] if argv else "list"
    rest = argv[1:]
    if sub == "list":
        rows = cache.all_entries()
        if not rows:
            print("cache is empty")
        for m in rows:
            sig = ", ".join(m.get("signature", []))
            sp = f"{m['speedup']:.2f}x" if m.get("speedup") else "-"
            print(f"{m['key']}  {m.get('status', '?'):8s} {sp:>8s}  {m.get('qualname')}({sig})  "
                  f"[{m.get('strategy', '-')}]  {m.get('file')}")
        return 0
    if sub in ("show", "disable", "enable", "rm") and not rest:
        log(f"usage: rit cache {sub} KEY")
        return 2
    if sub == "show":
        m = cache.load_meta(rest[0])
        if m is None:
            log("no such entry")
            return 1
        print(json.dumps({k: v for k, v in m.items() if k != "attempts"}, indent=1, default=str))
        gen = cache.entry_dir(rest[0]) / "generated.rs"
        if gen.exists():
            print(f"\n// ---- generated.rs ({gen}) ----\n" + gen.read_text())
        return 0
    if sub == "disable":
        return 0 if cache.set_status(rest[0], "disabled", "user") else 1
    if sub == "enable":
        m = cache.load_meta(rest[0])
        if not m or not m.get("so"):
            log("entry has no artifact to enable")
            return 1
        return 0 if cache.set_status(rest[0], "active", "user") else 1
    if sub == "rm":
        return 0 if cache.remove(rest[0]) else 1
    if sub == "clear":
        n = cache.clear()
        log(f"removed {n} entries")
        return 0
    if sub == "gc":
        n = cache.gc_stale()
        log(f"removed {n} stale entries")
        return 0
    log(f"unknown cache command {sub!r}")
    return 2


def cmd_config(argv: list[str]) -> int:
    c = load_config()
    if not argv or argv[0] == "get":
        print(json.dumps(c if len(argv) < 2 else c.get(argv[1]), indent=1))
        return 0
    if argv[0] == "set" and len(argv) == 3:
        v: object = argv[2]
        if argv[2].lower() in ("true", "false"):
            v = argv[2].lower() == "true"
        c[argv[1]] = v
        config_path().write_text(json.dumps(c, indent=1))
        return 0
    if argv[0] == "unset" and len(argv) == 2:
        c.pop(argv[1], None)
        config_path().write_text(json.dumps(c, indent=1))
        return 0
    log("usage: rit config get [KEY] | set KEY VALUE | unset KEY")
    return 2


def cmd_providers() -> int:
    from .providers import PROVIDERS

    for name, cls in PROVIDERS.items():
        p = cls(None)
        ok, why = p.available()
        print(f"{name:10s} {'remote' if p.remote else 'local ':6s} {'available' if ok else 'unavailable: ' + why}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("help", "--help", "-h"):
        print(__doc__)
        return 0
    if argv[0] == "--version":
        from . import __version__

        print(f"rit {__version__}")
        return 0
    cmd = argv[0]
    if cmd not in SUBCOMMANDS:
        t, a = target_of(argv)
        return cmd_auto(t, a)
    rest = argv[1:]
    if cmd == "run":
        t, a = target_of(rest)
        return cmd_run(t, a)
    if cmd == "profile":
        t, a = target_of(rest)
        return cmd_profile(t, a)
    if cmd == "tune":
        t, a = target_of(rest)
        return cmd_tune(t, a)
    if cmd == "optimize":
        return cmd_optimize(rest)
    if cmd == "report":
        return cmd_report(rest)
    if cmd == "suggest":
        return cmd_suggest(rest)
    if cmd == "cache":
        return cmd_cache(rest)
    if cmd == "config":
        return cmd_config(rest)
    if cmd == "providers":
        return cmd_providers()
    return 2


def entry() -> None:
    sys.exit(main())


if __name__ == "__main__":
    entry()
