"""Size-dispatched tiers: when two validated candidates win at different input sizes.

The best implementation of a function can depend on how big its inputs are: a bit-parallel LCS
loses to the table DP on 40-token sentences and wins by 70x on 4,096-token documents
(RESEARCH §4.17). After every candidate of an entry has passed validation on its own, RiT times
them side by side:

- on recorded inputs spread over the observed sizes, and
- on *scaled* inputs, built by repeating every sequence argument of the largest recorded inputs
  4x and 16x. They keep the real values, show what happens beyond the observed sizes, and serve as
  an extra N-version check: candidates that disagree on any of them never become tiers.

``plan`` then keeps the single best candidate unless a two-tier split (candidate A up to a size
threshold, B above) is clearly better. At run time the outer dispatcher declines inputs above the
threshold before converting them, so the call falls through to the next tier with no Python in
between (``set_max_size`` in both dispatchers).

The size of a call is the sum of ``len()`` over arguments that are exact built-in containers;
the same rule is implemented in the Rust runtime and the Cython dispatcher.
"""
from __future__ import annotations

import time

SIZED = (str, bytes, list, tuple, dict, set, frozenset)
SCALE_FACTORS = (4, 16)
MAX_RECORDED = 24
MIN_GAIN = 0.05  # a split must save at least 5% on the recorded inputs...
TAIL_RATIO = 1.5  # ...or keep them as fast and be 1.5x faster on every scaled input


def input_size(args) -> int:
    return sum(len(a) for a in args if type(a) in SIZED)


def _repeat(a, k: int):
    if type(a) in (list, tuple, str, bytes):
        return a * k
    return a


def scaled_inputs(samples: list, factors=SCALE_FACTORS, bases: int = 3) -> list:
    """Repeat every sequence argument of the largest recorded inputs by each factor."""
    largest = sorted(samples, key=input_size, reverse=True)[:bases]
    out = []
    for s in largest:
        if input_size(s) == 0:
            continue
        for k in factors:
            out.append([_repeat(a, k) for a in s])
    return out


def spread(samples: list, n: int = MAX_RECORDED) -> list:
    """Up to n distinct recorded inputs, spread evenly over the observed sizes."""
    uniq, seen = [], set()
    for s in samples:
        k = repr(s)[:2000]
        if k not in seen:
            seen.add(k)
            uniq.append(s)
    uniq.sort(key=input_size)
    if len(uniq) <= n:
        return uniq
    step = (len(uniq) - 1) / (n - 1)
    return [uniq[round(i * step)] for i in range(n)]


def plan(sizes: list[int], times: dict[str, list[float]], scaled_sizes: list[int],
         scaled_times: dict[str, list[float]], best: str, min_gain: float = MIN_GAIN,
         tail_ratio: float = TAIL_RATIO) -> dict | None:
    """A two-tier plan ``{"tiers": [{"strategy", "max_size"}, {"strategy", "max_size": None}], ...}``,
    or None to keep the single best candidate. ``times[c][i]`` is candidate c's time on recorded
    input i (of size ``sizes[i]``); ``scaled_times`` the same on scaled inputs."""
    names = [c for c in times if len(times[c]) == len(sizes)]
    if best not in names or len(names) < 2 or not sizes:
        return None
    total = {c: sum(times[c]) for c in names}
    max_seen = max(sizes)
    # 1. a split inside the observed sizes that saves time on the recorded inputs
    cut = None
    for a in names:
        for b in names:
            if a == b:
                continue
            for t in sorted(set(sizes))[:-1]:
                cost = sum(times[a][i] if sizes[i] <= t else times[b][i] for i in range(len(sizes)))
                if cut is None or cost < cut[0]:
                    cut = (cost, a, b, t)
    if cut and (total[best] - cut[0]) / total[best] >= min_gain:
        cost, a, b, t = cut
        return {"tiers": [{"strategy": a, "max_size": t}, {"strategy": b, "max_size": None}],
                "reason": f"{a} up to size {t}, {b} above: {(total[best] - cost) / total[best]:.0%} faster "
                          "on the recorded inputs",
                "recorded_gain": (total[best] - cost) / total[best]}
    # 2. the best candidate for the observed sizes, another one beyond them
    if not scaled_sizes:
        return None
    tail = [c for c in names if c != best and len(scaled_times.get(c) or []) == len(scaled_sizes)
            and len(scaled_times.get(best) or []) == len(scaled_sizes)
            and all(sb >= tail_ratio * sc for sb, sc in zip(scaled_times[best], scaled_times[c]))]
    if not tail:
        return None
    b = min(tail, key=lambda c: sum(scaled_times[c]))
    ratio = min(sb / sc for sb, sc in zip(scaled_times[best], scaled_times[b]))
    return {"tiers": [{"strategy": best, "max_size": max_seen}, {"strategy": b, "max_size": None}],
            "reason": f"{best} up to the largest recorded size ({max_seen}), {b} above: at least {ratio:.1f}x "
                      f"faster on inputs {min(scaled_sizes)}-{max(scaled_sizes)} long",
            "recorded_gain": 0.0, "tail_ratio": ratio}


# ---------------------------------------------------------------------------
# Measurement (runs inside the validator sandbox: ``validator`` job with mode "tiers")
# ---------------------------------------------------------------------------

def _time(fn, args, budget: float = 0.01) -> float:
    n, t0 = 1, time.perf_counter()
    fn(*args)
    dt = time.perf_counter() - t0
    if dt >= budget:
        return dt
    n = max(1, min(1 << 16, int(budget / max(dt, 1e-7))))
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(n):
            fn(*args)
        best = min(best, (time.perf_counter() - t0) / n)
    return best


def measure(job: dict, samples: list) -> dict:
    """Time every candidate (``job["candidates"]``: strategy, so_path, modname) on recorded and
    scaled inputs, through ``raw``: the native path only, guards and conversions included."""
    from .rtypes import strict_equal
    from .validator import load_extension

    mods = {c["strategy"]: load_extension(c["so_path"], c["modname"]) for c in job["candidates"]}

    def run_all(args) -> dict | None:
        out = {}
        for name, m in mods.items():
            try:
                out[name] = m.raw(*args)
            except Exception:  # noqa: BLE001 - guard miss, fallback or error: not comparable
                return None
        return out

    res: dict = {"sizes": [], "times": {n: [] for n in mods}, "scaled_sizes": [], "scaled_times": {n: [] for n in mods},
                 "disagreements": 0, "dropped": 0}
    for args in spread(samples):
        if run_all(args) is None:
            res["dropped"] += 1
            continue
        res["sizes"].append(input_size(args))
        for name, m in mods.items():
            res["times"][name].append(_time(m.raw, args))
    deadline = time.perf_counter() + job.get("scaled_budget", 20.0)
    for args in scaled_inputs(samples):
        if time.perf_counter() > deadline:
            break
        outs = run_all(args)
        if outs is None:
            res["dropped"] += 1
            continue
        vals = list(outs.values())
        if not all(strict_equal(vals[0], v) for v in vals[1:]):
            res["disagreements"] += 1
            continue
        res["scaled_sizes"].append(input_size(args))
        for name, m in mods.items():
            res["scaled_times"][name].append(_time(m.raw, args))
    return res
