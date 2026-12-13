"""Same task as synthesize.py, under the memory-safe Cython policy of section 4.9: scanner,
forced checks (boundscheck/wraparound/overflowcheck/initializedcheck on, cdivision off),
up to 2 repairs on scanner, build or validation failure. Writes build/porter_safe.pyx."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks" / "backend_compare"))
from compare import FORCED_SAFE, POLICY_TEXT, scan  # noqa: E402
from rust_in_time import sandbox  # noqa: E402
from rust_in_time.providers.claude_cli import ClaudeCLIProvider  # noqa: E402
from synthesize import PROMPT, SYSTEM  # noqa: E402

BUILD = HERE / "build"
OLD = ("- Self-contained: no nltk imports. Only `cimport cython` / `cpython` declarations are allowed;\n"
       "  no libc I/O, no os/sys/subprocess/socket, no file access, no extern blocks.")
assert OLD in PROMPT
NEW_PROMPT = PROMPT.replace(OLD, "- Self-contained: no nltk imports; no I/O, no os/sys/subprocess/socket, no file access, "
                                 "no extern blocks.\n- " + POLICY_TEXT["safe"].replace("\n", "\n  "))
NEW_PROMPT = NEW_PROMPT.replace("Compiler directives you may use: language_level=3, boundscheck=False, wraparound=False only where\n"
                                "indices are provably in range.", "Compiler directive you may set: language_level=3.")


def main():
    src_py = (BUILD / "porter_orig.py").read_text()
    src_py = src_py[: src_py.index("\ndef demo():")]
    prompt = NEW_PROMPT.format(source=src_py)
    prov = ClaudeCLIProvider(None)
    history, code, problem = [], None, ""
    for attempt in range(1, 4):
        text = prompt if code is None else (
            prompt + "\n\nYour previous attempt:\n```cython\n" + code.strip() + "\n```\n\nIt was rejected:\n"
            + problem[:6000] + "\n\nFix the problem and reply with the complete corrected file in a single ```cython block.")
        r = prov.generate(SYSTEM, text, context={})
        m = re.search(r"```(?:cython|pyx|python)?\n(.*?)```", r.text, re.S)
        code = m.group(1) if m else r.text
        step = {"attempt": attempt, "synth_s": r.seconds, "cost_usd": r.cost_usd}
        history.append(step)
        pyx = BUILD / "porter_safe.pyx"
        for old in BUILD.glob("porter_safe.*.so"):
            old.unlink()
        pyx.write_text(code)
        bad = scan(code, "safe")
        if bad:
            step["stage"], problem = "scan", "Scanner rejected the file: " + "; ".join(bad)
            print(attempt, problem, flush=True)
            continue
        t0 = time.perf_counter()
        p, _ = sandbox.run([sys.executable, "-m", "Cython.Build.Cythonize", "-3", "-i", "-q", "-X", ",".join(FORCED_SAFE),
                            pyx.name], writable=[BUILD], readable=[REPO], cwd=BUILD, timeout=600)
        step["build_s"] = time.perf_counter() - t0
        if p.returncode != 0 or not list(BUILD.glob("porter_safe.*.so")):
            step["stage"], problem = "build", "Cython/C compilation failed:\n" + (p.stdout + p.stderr)[-3000:]
            print(attempt, "build failed", flush=True)
            continue
        p, _ = sandbox.run([sys.executable, str(HERE / "validate.py"), "porter_safe"], writable=[BUILD],
                           readable=[REPO], cwd=REPO, timeout=1800, memory_limit=6 << 30)
        step["validate"] = (p.stdout + p.stderr)[-1500:]
        if p.returncode == 0:
            step["stage"] = "ok"
            print(attempt, "ok", flush=True)
            break
        step["stage"] = "validate"
        problem = f"Differential testing against the original failed (exit {p.returncode}):\n" + p.stdout[-3000:]
        print(attempt, "validation failed:", p.stdout[-500:], flush=True)
    meta = {"attempts": history, "ok": history[-1].get("stage") == "ok",
            "cost_usd": sum(h.get("cost_usd") or 0 for h in history), "synth_s": sum(h["synth_s"] for h in history)}
    (BUILD / "synth_safe.json").write_text(json.dumps(meta, indent=2))
    print({k: meta[k] for k in ("ok", "cost_usd", "synth_s")}, len(history), "attempt(s)")


if __name__ == "__main__":
    main()
