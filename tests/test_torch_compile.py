"""RiT natives must not break torch.compile(fullgraph=True)."""
import subprocess
import sys

import pytest

from conftest import REPO, rit

torch = pytest.importorskip("torch")

SCRIPT = '''
import torch


def bucket(n):
    total = 0
    for i in range(n):
        total += (i * i) % 7
    return total


@torch.compile(fullgraph=True)
def scaled(x, n):
    return x * bucket(n)


def main():
    acc = 0
    for k in range(3000):
        acc += bucket(200 + k % 50)          # eager: native
    x = torch.ones(2)
    print(acc, scaled(x, 64).tolist())       # compiled: Dynamo traces the Python source


main()
'''


def test_fullgraph_compile_with_active_native(rit_home, tmp_path):
    script = tmp_path / "compiled_app.py"
    script.write_text(SCRIPT)
    manual = tmp_path / "manual"
    manual.mkdir()
    (manual / "bucket.rs").write_text(
        "use rit_runtime::*;\npub fn rit_impl(n: i64) -> RitResult<i64> {\n"
        "    let mut t: i64 = 0;\n    let mut i: i64 = 0;\n"
        "    while i < n { t = ck_add(t, py_mod(ck_mul(i, i)?, 7)?)?; i += 1; }\n    Ok(t)\n}\n")
    expected = subprocess.run([sys.executable, str(script)], capture_output=True, text=True).stdout
    rit("profile", str(script))
    opt = rit("optimize", str(script), "--provider", f"manual:{manual}", "--strategies", "literal",
              "--only", "bucket", env={"RIT_QUIET": ""})
    out = rit("run", str(script), env={"RIT_STATS": "1", "RIT_QUIET": ""})
    assert out.stdout == expected
    assert "bucket: 3000 calls, 3000 native" in out.stderr, opt.stderr + out.stderr  # eager calls went native
