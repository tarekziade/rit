import json
import textwrap

from conftest import rit

SCRIPT = textwrap.dedent('''
    import threading

    def worker_loop(n):            # runs on a second thread
        s = 0
        for i in range(n):
            s += i * i
        return s

    def main_loop(n):
        s = 0
        for i in range(n):
            s += i % 7
        return s

    t = threading.Thread(target=worker_loop, args=(2_000_000,))
    t.start()
    main_loop(2_000_000)
    t.join()
''')


def test_functions_on_other_threads_are_flagged(rit_home, tmp_path):
    """cProfile mixes threads' call stacks: a function seen on another thread is rejected with that
    reason, and the report says other threads ran Python."""
    script = tmp_path / "threads.py"
    script.write_text(SCRIPT)
    rit("profile", str(script))
    prof = _profile_for(rit_home, script)
    rows = {r["name"]: r for r in prof["functions"]}
    assert prof["other_threads"] >= 1
    assert rows["worker_loop"]["other_thread_calls"] == 1
    assert "other_thread_calls" not in rows["main_loop"]
    out = rit("report", str(script)).stdout
    assert "Python also ran on 1 other thread(s)" in out
    line = next(ln for ln in out.splitlines() if " worker_loop " in ln)
    assert "runs on another thread" in line


def _profile_for(home, script):
    for p in (home / "profiles").glob("*/profile.json"):
        prof = json.loads(p.read_text())
        if str(script) in json.dumps(prof["target"]):
            return prof
    raise AssertionError(f"no profile for {script}")


MAIN_CONST = textwrap.dedent('''
    LIMIT = 7
    try:
        import not_a_module_for_rit as accel
    except ImportError:
        accel = None

    def f(n):
        s = 0
        for i in range(n):
            s += accel.g(i) if accel else i % LIMIT
        return s

    print(sum(f(2000) for _ in range(50)))
''')


def test_script_functions_record_module_globals(rit_home, tmp_path):
    """Functions of the __main__ script outlive the run, so their module constants are recorded."""
    script = tmp_path / "mainconst.py"
    script.write_text(MAIN_CONST)
    rit("profile", str(script))
    row = next(r for r in _profile_for(rit_home, script)["functions"] if r["name"] == "f")
    assert row["globals"]["LIMIT"] == {"value": 7, "kind": "const"}
    assert row["globals"]["accel"]["kind"] == "const" and row["globals"]["accel"]["value"] is None
