import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def rit_home(tmp_path_factory):
    home = tmp_path_factory.mktemp("rithome")
    os.environ["RIT_HOME"] = str(home)
    # Share compiled dependencies across test runs (pyo3 takes ~20s to build once).
    os.environ.setdefault("RIT_TARGET_DIR", str(Path.home() / ".cache" / "rit-test-target"))
    os.environ["RIT_QUIET"] = "1"
    # Pipeline tests exercise mechanics on tiny inputs; the cost model would (rightly)
    # decline them at the default horizon. test_cost_model_declines covers that path.
    os.environ["RIT_FUTURE_RUNS"] = "100000"
    return home


def rit(*args, env=None, cwd=REPO, check=True):
    e = dict(os.environ)
    e.update(env or {})
    p = subprocess.run([sys.executable, "-m", "rust_in_time.cli", *args], cwd=cwd, env=e, capture_output=True,
                       text=True, timeout=1200)
    if check and p.returncode != 0:
        raise AssertionError(f"rit {' '.join(args)} failed ({p.returncode}):\n{p.stdout}\n{p.stderr}")
    return p
