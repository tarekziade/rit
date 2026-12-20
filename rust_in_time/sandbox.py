"""Process isolation for untrusted generated code (build and validation).

macOS: ``sandbox-exec`` with a profile that denies all network access, denies
writes outside an explicit allowlist, and denies reads of the user's home
directory except toolchain / interpreter locations.
Linux: ``bwrap`` (bubblewrap) when it can start a process here, otherwise ``unshare -rn``
(network namespace only); both need user namespaces, so each is tried once first. If no
mechanism works the command runs unsandboxed, with a warning, and the result is marked as such.

The sandbox protects the *machine* during build and validation. It does not
make an extension safe to load into the application process later; see
RESEARCH.md ("Trust model").
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .config import PACKAGE_DIR, rit_home, runtime_crate_dir


def _sbpl_quote(p: str) -> str:
    return '"' + p.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _real(p: Path | str) -> str:
    return os.path.realpath(str(p))


def macos_profile(writable: list[Path], readable: list[Path]) -> str:
    home = _real(Path.home())
    w = " ".join(f"(subpath {_sbpl_quote(_real(p))})" for p in writable)
    r = " ".join(f"(subpath {_sbpl_quote(_real(p))})" for p in readable)
    return f"""(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* {w} (literal "/dev/null") (literal "/dev/stdout") (literal "/dev/stderr") (regex #"^/dev/tty") (regex #"^/dev/fd/"))
(deny file-read-data (subpath {_sbpl_quote(home)}))
(allow file-read-data {w} {r} (literal {_sbpl_quote(home)}))
"""


def default_readable() -> list[Path]:
    home = Path.home()
    cands = [
        home / ".cargo", home / ".rustup", Path(sys.prefix), Path(sys.base_prefix), Path(sys.exec_prefix),
        PACKAGE_DIR, runtime_crate_dir(), rit_home(),
    ]
    # interpreter symlink targets (uv-managed pythons live under ~/.local/share/uv)
    cands.append(Path(os.path.realpath(sys.executable)).parent.parent)
    for p in sys.path:
        if p and Path(p).is_dir() and ("site-packages" in p or p.startswith(sys.base_prefix)):
            cands.append(Path(p))
    cargo_home = os.environ.get("CARGO_HOME")
    if cargo_home:
        cands.append(Path(cargo_home))
    rustup_home = os.environ.get("RUSTUP_HOME")
    if rustup_home:
        cands.append(Path(rustup_home))
    seen, out = set(), []
    for c in cands:
        rp = _real(c)
        if rp not in seen and Path(rp).exists():
            seen.add(rp)
            out.append(Path(rp))
    return out


_BWRAP_BASE = ["bwrap", "--unshare-net", "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]


def _works(cmd: list[str]) -> bool:
    """Whether a sandbox launcher can actually start a process here: bwrap and unshare need user
    namespaces, which containers and some distributions (Ubuntu 24.04's AppArmor policy) refuse."""
    try:
        return subprocess.run([*cmd, "true"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@functools.lru_cache(maxsize=1)
def _linux_mechanism() -> str:
    if shutil.which("bwrap") and _works(_BWRAP_BASE):
        return "bwrap"
    if shutil.which("unshare") and _works(["unshare", "-rn"]):
        return "unshare"
    from .config import log

    log("warning: no working sandbox (bwrap and unshare cannot create namespaces here): generated code "
        "is built and validated unsandboxed, and results are marked sandbox=none")
    return "none"


def mechanism() -> str:
    if os.environ.get("RIT_NO_SANDBOX"):
        return "none"
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return "sandbox-exec"
    if sys.platform.startswith("linux"):
        return _linux_mechanism()
    return "none"


def wrap(cmd: list[str], writable: list[Path], readable: list[Path] | None = None) -> tuple[list[str], str]:
    mech = mechanism()
    readable = (readable or []) + default_readable()
    if mech == "sandbox-exec":
        return ["sandbox-exec", "-p", macos_profile(writable, readable), *cmd], mech
    if mech == "bwrap":
        args = list(_BWRAP_BASE)
        for w in writable:
            args += ["--bind", str(w), str(w)]
        return [*args, *cmd], mech
    if mech == "unshare":
        return ["unshare", "-rn", *cmd], mech
    return cmd, mech


class MemoryLimitExceeded(RuntimeError):
    pass


def rss_bytes(pid: int) -> int:
    if sys.platform.startswith("linux"):
        try:
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        except OSError:
            return 0
        return 0
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=5).stdout
        return int(out.strip() or 0) * 1024
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0


def run(cmd: list[str], *, writable: list[Path], readable: list[Path] | None = None, cwd: Path | None = None,
        env: dict | None = None, timeout: float = 600, memory_limit: int | None = None
        ) -> tuple[subprocess.CompletedProcess, str]:
    """Run sandboxed. With `memory_limit` (bytes), the child's RSS is polled and the
    child is killed (MemoryLimitExceeded) when it exceeds the limit: macOS does not
    enforce RLIMIT_AS/RLIMIT_DATA, and an in-process watchdog cannot run while a C
    loop holds the GIL."""
    import time

    full, mech = wrap(cmd, writable, readable)
    if memory_limit is None:
        p = subprocess.run(full, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        return p, mech
    proc = subprocess.Popen(full, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t_end = time.monotonic() + timeout
    import threading

    outs: dict = {}

    def drain(name, stream):
        outs[name] = stream.read()

    th = [threading.Thread(target=drain, args=(n, s), daemon=True) for n, s in (("out", proc.stdout), ("err", proc.stderr))]
    for t in th:
        t.start()
    while proc.poll() is None:
        if time.monotonic() > t_end:
            proc.kill()
            proc.wait()
            raise subprocess.TimeoutExpired(full, timeout)
        if rss_bytes(proc.pid) > memory_limit:
            proc.kill()
            proc.wait()
            raise MemoryLimitExceeded(f"exceeded {memory_limit >> 20} MiB")
        time.sleep(0.1)
    for t in th:
        t.join(timeout=5)
    return subprocess.CompletedProcess(full, proc.returncode, outs.get("out", ""), outs.get("err", "")), mech
