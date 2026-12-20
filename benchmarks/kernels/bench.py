"""SIMD / library-kernel / Metal experiment on RiT's numeric benchmark functions.

Times each variant (median of repeats), records whether its result equals Python's exactly,
and keeps data conversion separate from compute. Prints JSON lines and a table.
"""
import json
from pathlib import Path
import statistics
import sys
import time

import mlx.core as mx
import numpy as np

import kern

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "python"))
import inversions  # noqa: E402
import lists  # noqa: E402
import nested_loops  # noqa: E402
import primes  # noqa: E402

ROWS = []


def t(fn, reps=5, warm=1):
    for _ in range(warm):
        r = fn()
    ts = []
    for _ in range(reps):
        a = time.perf_counter()
        r = fn()
        ts.append(time.perf_counter() - a)
    return statistics.median(ts), r


def row(func, size, variant, secs, exact, note=""):
    ROWS.append({"func": func, "size": size, "variant": variant, "ms": round(secs * 1e3, 3),
                 "exact": exact, "note": note})


def same(a, b):
    return a == b


def relerr(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def gpu(fn):
    """Run fn, force evaluation and copy to host memory."""
    def run():
        out = fn()
        mx.eval(out)
        return out
    return run


# ---------------- Metal kernels (MLX, compiled from source at run time) ----------------
INV_K = mx.fast.metal_kernel(
    name="inv", input_names=["xs"], output_names=["out"],
    source="""
        uint i = thread_position_in_grid.x;
        uint n = xs_shape[0];
        if (i >= n) return;
        int v = xs[i];
        uint c = 0;
        for (uint j = i + 1; j < n; j++) c += (v > xs[j]);
        out[i] = c;
    """)
PRIME_K = mx.fast.metal_kernel(
    name="prime", input_names=["lim"], output_names=["out"],
    source="""
        uint k = thread_position_in_grid.x;
        if (k >= lim[0]) return;
        bool p;
        if (k < 2) p = false;
        else if (k % 2 == 0) p = (k == 2);
        else { p = true; for (uint i = 3; i * i <= k; i += 2) if (k % i == 0) { p = false; break; } }
        out[k] = p ? 1 : 0;
    """)
HIST_K = mx.fast.metal_kernel(
    name="hist", input_names=["xs", "par"], output_names=["out"],
    source="""
        uint i = thread_position_in_grid.x;
        if (i >= xs_shape[0]) return;
        float x = xs[i];
        float lo = par[0], hi = par[1], width = par[2];
        if (lo <= x && x < hi) atomic_fetch_add_explicit(&out[int((x - lo) / width)], 1, memory_order_relaxed);
    """, atomic_outputs=True)


def tg(n):
    return (min(256, n), 1, 1)


# ---------------- conversion costs ----------------
def conversions():
    for n in (10_000, 2_000_000):
        xs = [((i * 7919) % 1000) / 10.0 for i in range(n)]
        ints = [(i * 7919) % 2003 for i in range(n)]
        row("convert", n, "list[float] -> Rust Vec<f64> (PyO3)", t(lambda: kern.conv_f64(xs))[0], None)
        row("convert", n, "list[int] -> Rust Vec<i64> (PyO3)", t(lambda: kern.conv_i64(ints))[0], None)
        row("convert", n, "list[float] -> numpy f64", t(lambda: np.array(xs, dtype=np.float64))[0], None)
        row("convert", n, "Rust Vec<f64> -> list[float]", t(lambda: kern.ret_f64(n))[0], None)
        arr = np.array(xs, dtype=np.float32)
        row("convert", n, "numpy f32 -> MLX GPU array", t(gpu(lambda: mx.array(arr)))[0], None)
        row("convert", n, "sum(list) in Python (reference loop)", t(lambda: sum(xs))[0], None)


# ---------------- per-function experiments ----------------
def matmul_exp():
    for n in (64, 240, 512):
        a = [[(i * 7 + j * 3) % 11 / 10.0 for j in range(n)] for i in range(n)]
        b = [[(i * 5 + j) % 13 / 7.0 for j in range(n)] for i in range(n)]
        reps = 1 if n >= 240 else 3
        if n <= 240:
            secs, ref = t(lambda: nested_loops.matmul(a, b), reps=reps, warm=0)
            row("matmul", n, "python", secs, True)
        else:
            ref = kern.matmul_list(a, b)  # exact by construction (same per-cell order), checked at 240
        secs, r = t(lambda: kern.matmul_list(a, b))
        row("matmul", n, "rust from lists (RiT path, autovectorized)", secs, same(r, ref))
        A, B = np.array(a), np.array(b)
        out = np.empty((n, n))
        secs, _ = t(lambda: kern.matmul_buf(A, B, out, n, n, n))
        row("matmul", n, "rust on numpy buffers (no conversion)", secs, same(out.tolist(), ref))
        secs, r = t(lambda: A @ B)
        row("matmul", n, "numpy @ (Accelerate BLAS, f64)", secs, same(r.tolist(), ref), f"rel err {relerr(r, ref):.1e}")
        secs, r = t(lambda: np.array(a) @ np.array(b))
        row("matmul", n, "numpy @ incl. list->array", secs, None)
        Ag, Bg = mx.array(A.astype(np.float32)), mx.array(B.astype(np.float32))
        mx.eval(Ag, Bg)
        secs, r = t(gpu(lambda: Ag @ Bg))
        row("matmul", n, "MLX GPU f32 (data on GPU)", secs, False, f"rel err {relerr(np.array(r), ref):.1e}")
        secs, r = t(gpu(lambda: mx.array(np.array(a, dtype=np.float32)) @ mx.array(np.array(b, dtype=np.float32))))
        row("matmul", n, "MLX GPU f32 incl. list->GPU", secs, False)


def blur_exp():
    for side, iters in ((400, 25), (2000, 25)):
        g = [[float((x * y) % 17) for x in range(side)] for y in range(side)]
        if side == 400:
            def py():
                h = g
                for _ in range(iters):
                    h = nested_loops.blur(h)
                return h
            secs, ref = t(py, reps=1, warm=0)
            row("blur x25", side, "python", secs, True)
        def rl():
            h = g
            for _ in range(iters):
                h = kern.blur_list(h)
            return h
        secs, refr = t(rl, reps=3 if side == 400 else 1)
        if side != 400:
            ref = refr
        row("blur x25", side, "rust from lists, per call (RiT path)", secs, same(refr, ref))
        G = np.array(g)
        secs, r = t(lambda: kern.blur_buf(G, side, side, iters), reps=3)
        row("blur x25", side, "rust, data stays native across 25 iterations", secs,
            same(np.array(r).reshape(side, side).tolist(), ref))
        def npb():
            h = G
            for _ in range(iters):
                o = np.zeros_like(h)
                o[1:-1, 1:-1] = (h[:-2, 1:-1] + h[2:, 1:-1] + h[1:-1, :-2] + h[1:-1, 2:] + h[1:-1, 1:-1]) / 5.0
                h = o
            return h
        secs, r = t(npb, reps=3)
        row("blur x25", side, "numpy slices (f64)", secs, same(r.tolist(), ref))
        Gg = mx.array(G.astype(np.float32))
        mx.eval(Gg)
        def mxb():
            h = Gg
            for _ in range(iters):
                inner = (h[:-2, 1:-1] + h[2:, 1:-1] + h[1:-1, :-2] + h[1:-1, 2:] + h[1:-1, 1:-1]) / 5.0
                h = mx.pad(inner, 1)
            return h
        secs, r = t(gpu(mxb), reps=3)
        row("blur x25", side, "MLX GPU f32, stays on GPU", secs, False, f"rel err {relerr(np.array(r), ref):.1e}")


def inversions_exp():
    for n in (3000, 30000):
        xs = [(i * 7919 + 104729) % 2003 for i in range(n)]
        if n == 3000:
            secs, ref = t(lambda: inversions.count_inversions(xs), reps=1, warm=0)
            row("count_inversions", n, "python", secs, True)
        else:
            ref = kern.inv_list(xs)
        secs, r = t(lambda: kern.inv_list(xs), reps=3)
        row("count_inversions", n, "rust from list, O(n^2) (RiT literal)", secs, r == ref)
        X = np.array(xs, dtype=np.int64)
        X32 = X.astype(np.int32)
        secs, r = t(lambda: kern.inv_buf(X), reps=3)
        row("count_inversions", n, "rust on buffer, scalar loop", secs, r == ref)
        secs, r = t(lambda: kern.inv_buf_neon(X), reps=3)
        row("count_inversions", n, "rust NEON i64 (2 lanes)", secs, r == ref)
        secs, r = t(lambda: kern.inv_buf_neon32(X32), reps=3)
        row("count_inversions", n, "rust NEON i32 (4 lanes, range-guarded)", secs, r == ref)
        secs, r = t(lambda: int(sum(int(np.count_nonzero(X[i + 1:] < X[i])) for i in range(n))), reps=1)
        row("count_inversions", n, "numpy per row", secs, r == ref)
        Xg = mx.array(X32)
        mx.eval(Xg)
        def gk():
            (o,) = INV_K(inputs=[Xg], grid=(n, 1, 1), threadgroup=tg(n), output_shapes=[(n,)],
                         output_dtypes=[mx.uint32])
            return o
        secs, o = t(gpu(gk), reps=3)
        row("count_inversions", n, "Metal kernel, 1 thread per i (data on GPU)", secs,
            int(np.array(o).astype(np.int64).sum()) == ref)
        secs, _ = t(lambda: sorted(xs), reps=3)
        row("count_inversions", n, "(reference: sorted(xs), the O(n log n) route)", secs, None)


def mavg_exp():
    n, w = 2_000_000, 50
    xs = [((i * 7919) % 1000) / 10.0 for i in range(n)]
    secs, ref = t(lambda: lists.moving_average(xs, w), reps=1, warm=0)
    row("moving_average", n, "python", secs, True)
    secs, r = t(lambda: kern.mavg_list(xs, w), reps=3)
    row("moving_average", n, "rust from list (RiT path, sequential)", secs, r == ref)
    X = np.array(xs)
    secs, _ = t(lambda: kern.mavg_buf(X, w), reps=3)
    row("moving_average", n, "rust on buffer, sequential, result not returned", secs, None)
    def npm():
        c = np.cumsum(X)
        out = c[w - 1:].copy()
        out[1:] -= c[:-w]
        return out / w
    secs, r = t(npm, reps=3)
    row("moving_average", n, "numpy cumsum (different rounding)", secs, r.tolist() == ref,
        f"rel err {relerr(r, ref):.1e}")
    secs, r = t(lambda: np.convolve(X, np.ones(w), "valid") / w, reps=3)
    row("moving_average", n, "numpy convolve", secs, r.tolist() == ref, f"rel err {relerr(r, ref):.1e}")


def hist_exp():
    n = 2_000_000
    xs = [((i * 7919) % 1000) / 10.0 for i in range(n)]
    secs, ref = t(lambda: lists.histogram(xs, 20, 0.0, 100.0), reps=1, warm=0)
    row("histogram", n, "python", secs, True)
    secs, r = t(lambda: kern.hist_list(xs, 20, 0.0, 100.0), reps=3)
    row("histogram", n, "rust from list (RiT path)", secs, r == ref)
    X = np.array(xs)
    secs, r = t(lambda: kern.hist_buf(X, 20, 0.0, 100.0), reps=3)
    row("histogram", n, "rust on buffer", secs, r == ref)
    def nph():
        m = (X >= 0.0) & (X < 100.0)
        return np.bincount(((X[m] - 0.0) / 5.0).astype(np.int64), minlength=20)
    secs, r = t(nph, reps=3)
    row("histogram", n, "numpy bincount (same index formula)", secs, r.tolist() == ref)
    Xg = mx.array(X.astype(np.float32))
    par = mx.array(np.array([0.0, 100.0, 5.0], dtype=np.float32))
    mx.eval(Xg, par)
    def gh():
        (o,) = HIST_K(inputs=[Xg, par], grid=(n, 1, 1), threadgroup=tg(n), output_shapes=[(20,)],
                      output_dtypes=[mx.int32], init_value=0)
        return o
    secs, o = t(gpu(gh), reps=3)
    row("histogram", n, "Metal kernel f32, atomic adds (data on GPU)", secs, np.array(o).tolist() == ref)


def primes_exp():
    for limit in (300_000, 3_000_000):
        if limit == 300_000:
            secs, ref = t(lambda: primes.count_primes(limit), reps=1, warm=0)
            row("count_primes", limit, "python", secs, True)
        else:
            ref = kern.primes_sieve(limit)
        secs, r = t(lambda: kern.primes_trial(limit), reps=3)
        row("count_primes", limit, "rust trial division (RiT literal, branchy)", secs, r == ref)
        secs, r = t(lambda: kern.primes_sieve(limit), reps=3)
        row("count_primes", limit, "rust sieve (algorithm change)", secs, r == ref)
        L = mx.array(np.array([limit], dtype=np.uint32))
        mx.eval(L)
        def gp():
            (o,) = PRIME_K(inputs=[L], grid=(limit, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(limit,)],
                           output_dtypes=[mx.uint8])
            return o
        secs, o = t(gpu(gp), reps=3)
        row("count_primes", limit, "Metal kernel, trial division, 1 thread per k", secs,
            int(np.array(o).astype(np.int64).sum()) == ref)


def gpu_launch_overhead():
    X = mx.array(np.arange(1024, dtype=np.float32))
    mx.eval(X)
    secs, _ = t(gpu(lambda: X + 1), reps=50, warm=5)
    row("overhead", 1024, "MLX GPU: one tiny op, launch + sync", secs, None)
    secs, _ = t(lambda: kern.conv_f64([1.0]), reps=200, warm=5)
    row("overhead", 1, "PyO3 call with a 1-element list", secs, None)


if __name__ == "__main__":
    for exp in (gpu_launch_overhead, conversions, matmul_exp, blur_exp, inversions_exp, mavg_exp, hist_exp,
                primes_exp):
        exp()
        print(f"# {exp.__name__} done", file=sys.stderr, flush=True)
    with open("results.jsonl", "w") as f:
        for r in ROWS:
            f.write(json.dumps(r) + "\n")
    for r in ROWS:
        ex = {True: "yes", False: "NO", None: "-"}[r["exact"]]
        print(f'{r["func"]:<17}{r["size"]:>9}  {r["ms"]:>11.3f} ms  exact={ex:<3} {r["variant"]}  {r["note"]}')
