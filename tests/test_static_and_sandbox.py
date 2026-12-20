import sys
from pathlib import Path

import pytest

from rust_in_time import sandbox
from rust_in_time.transpiler import SynthesisRequest, extract_rust, static_check

REQ = SynthesisRequest("f", "def f(n): return n", ["n"], ["int"], "int", "literal")
OK = "use rit_runtime::*;\npub fn rit_impl(n: i64) -> RitResult<i64> { Ok(n) }\n"


def test_static_check_accepts_plain_code():
    assert static_check(OK, REQ) == []


@pytest.mark.parametrize("snippet", [
    "unsafe { }", "std::fs::read(\"/etc/passwd\")", "std :: net :: TcpStream::connect(\"x\")",
    "std::process::Command::new(\"sh\")", "include_str!(\"/etc/passwd\")", "println!(\"x\")",
    "extern \"C\" { fn f(); }", "static mut X: i32 = 0;", "#[no_mangle] fn g() {}", "mod evil;",
])
def test_static_check_rejects_capabilities(snippet):
    assert static_check(OK + "\nfn x() { " + snippet + " }\n", REQ)


def test_static_check_rejects_foreign_crates():
    assert static_check("use reqwest::get;\n" + OK, REQ)


@pytest.mark.parametrize("imports", [
    "use std::{fs};",
    "use std::{io, process};",
    "use std::{\n    collections::HashMap,\n    net,\n};",
    "use core::ptr;",
    "use std as s;",
])
def test_static_check_rejects_grouped_and_renamed_imports(imports):
    # Regression: grouped imports used to slip past the `std::fs` path regex.
    assert static_check(imports + "\n" + OK, REQ)


def test_static_check_allows_grouped_collections():
    assert static_check("use std::collections::{HashMap, HashSet};\nuse std::cmp::Ordering;\n" + OK, REQ) == []


def test_extract_rust():
    assert extract_rust("blah\n```rust\n" + OK + "```\n") == OK


@pytest.mark.skipif(sandbox.mechanism() != "sandbox-exec", reason="macOS sandbox only")
def test_sandbox_blocks_writes_reads_and_network(tmp_path):
    victim = Path.home() / ".rit-sandbox-probe"
    code = (
        "import socket, pathlib, sys\n"
        "r = []\n"
        f"try:\n  open({str(victim)!r}, 'w').write('x'); r.append('write-home')\nexcept OSError: pass\n"
        f"try:\n  open({str(tmp_path / 'ok.txt')!r}, 'w').write('x'); r.append('write-allowed')\nexcept OSError: pass\n"
        "try:\n  open(str(pathlib.Path.home() / '.zshrc')).read(); r.append('read-home')\nexcept OSError: pass\n"
        "try:\n  socket.create_connection(('1.1.1.1', 80), timeout=2); r.append('net')\nexcept OSError: pass\n"
        "print(','.join(r))\n"
    )
    p, mech = sandbox.run([sys.executable, "-I", "-c", code], writable=[tmp_path], timeout=60)
    assert mech == "sandbox-exec"
    assert p.stdout.strip() == "write-allowed", p.stdout + p.stderr
    assert not victim.exists()


@pytest.mark.parametrize("bwrap_ok,unshare_ok,expected", [(True, True, "bwrap"), (False, True, "unshare"),
                                                          (False, False, "none")])
def test_linux_sandbox_is_probed(monkeypatch, bwrap_ok, unshare_ok, expected):
    """An installed bwrap that cannot create namespaces (containers, Ubuntu 24.04's AppArmor policy)
    is not used: every build would fail and read as the model's mistake."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("RIT_NO_SANDBOX", raising=False)
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(sandbox, "_works", lambda cmd: bwrap_ok if cmd[0] == "bwrap" else unshare_ok)
    sandbox._linux_mechanism.cache_clear()
    try:
        assert sandbox.mechanism() == expected
    finally:
        sandbox._linux_mechanism.cache_clear()


@pytest.mark.skipif(sandbox.mechanism() != "bwrap", reason="Linux bwrap sandbox only")
def test_bwrap_blocks_writes_and_network(tmp_path):
    """bwrap mounts / read-only and unshares the network. Unlike the macOS profile, it does not hide
    the home directory from reads (docs/limitations.md)."""
    victim = Path.home() / ".rit-sandbox-probe"
    code = (
        "import socket\n"
        "r = []\n"
        f"try:\n  open({str(victim)!r}, 'w').write('x'); r.append('write-home')\nexcept OSError: pass\n"
        f"try:\n  open({str(tmp_path / 'ok.txt')!r}, 'w').write('x'); r.append('write-allowed')\nexcept OSError: pass\n"
        "try:\n  socket.create_connection(('1.1.1.1', 80), timeout=2); r.append('net')\nexcept OSError: pass\n"
        "print(','.join(r))\n"
    )
    p, mech = sandbox.run([sys.executable, "-I", "-c", code], writable=[tmp_path], timeout=60)
    assert mech == "bwrap"
    assert p.stdout.strip() == "write-allowed", p.stdout + p.stderr
    assert not victim.exists()
