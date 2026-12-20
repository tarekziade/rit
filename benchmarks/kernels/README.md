# SIMD, library kernels and Metal on RiT's numeric benchmarks

Question: would explicit SIMD (NEON), calls into library kernels (numpy, which uses Apple Accelerate
here) or hand-written Metal GPU kernels make RiT's numeric functions faster than the Rust it
generates today, and for which loop shapes?

Machine: Apple Silicon (arm64, 10 cores, 32 GiB), macOS, Python 3.13, numpy 2.5.5 (BLAS = Accelerate),
MLX 0.32.5 (Metal kernels compiled from source at run time), Rust 1.98 at `opt-level=3`, LTO, PyO3 0.30.1.
Measured 2026-12-20. Medians of 3–5 runs (1 for slow Python baselines). Two full runs are in
`results-run1.jsonl` and `results-run2.jsonl`; rows under 1 ms vary by up to 1.6× between them, larger
rows by up to 1.25×. The tables use run 1.

"Exact" means the result equals the Python function's result with `==`, which is what RiT's validator
requires. Inputs are the benchmark programs' own inputs, plus larger sizes.

## Reproduce

```sh
uv venv .venv && uv pip install -p .venv/bin/python numpy mlx maturin
(cd kern && CARGO_NET_OFFLINE=true ../.venv/bin/maturin develop --release)
.venv/bin/python bench.py          # writes results.jsonl, prints the table
```

`kern/src/lib.rs` holds each kernel twice: taking Python lists (the conversion RiT does today) and
taking numpy buffers (no conversion). The Metal kernels are in `bench.py`.

## Results

### Converting data costs more than most loops

| conversion, 2,000,000 elements | ms | per element |
|---|---|---|
| `list[float]` → Rust `Vec<f64>` (PyO3) | 3.9 | 2 ns |
| `list[int]` → Rust `Vec<i64>` (PyO3) | 6.7 | 3 ns |
| Rust `Vec<f64>` → `list[float]` | 24.2 | 12 ns |
| `list[float]` → numpy `f64` array | 21.1 | 11 ns |
| numpy `f32` → MLX GPU array | 0.16 | — |
| GPU launch + sync, one tiny op | 0.47 | — |

| function | RiT path (lists in, lists out) | same loop, data already native | conversion share |
|---|---|---|---|
| `moving_average`, 2M | 28.0 ms | 2.8 ms | about 90%, mostly building the 2M-element result list |
| `blur` 400², 25 calls | 39.8 ms | 2.5 ms (data kept native across the 25 calls) | about 94% |
| `blur` 2000², 25 calls | 1,395 ms | 78 ms | about 94% |
| `histogram`, 2M | 4.7 ms | 0.78 ms | about 83% |
| `matmul` 512 | 19.5 ms | 19.1 ms | small: O(n³) work on O(n²) data |

### Per function

| function, size | Python | RiT Rust (lists) | best CPU variant | Metal GPU | exact? |
|---|---|---|---|---|---|
| `matmul` 240 | 249 ms | 2.3 ms | numpy/BLAS 0.057 ms (1.55 ms incl. list → array) | 0.54 ms (f32) | Rust yes; BLAS no (rel. err 1e-16); GPU no (5e-4) |
| `matmul` 512 | — | 19.5 ms | numpy/BLAS 0.60 ms (6.9 ms incl. list → array) | 0.54 ms (f32) | same |
| `blur` 400², ×25 | 231 ms | 39.8 ms | Rust, data kept native 2.5 ms | 3.7 ms (f32) | Rust and numpy yes; GPU no (2e-7) |
| `blur` 2000², ×25 | — | 1,395 ms | Rust, data kept native 78 ms | 60 ms (f32) | same |
| `count_inversions` 3,000 | 97 ms | 0.29 ms | NEON `i32` 0.15 ms | 0.57 ms | all yes |
| `count_inversions` 30,000 | — | 28.3 ms | NEON `i32` 13.5 ms | 2.5 ms | all yes |
| `moving_average` 2M | 106 ms | 28.0 ms | Rust on buffer 2.8 ms (result not returned) | — | Rust yes; numpy `cumsum`/`convolve` no |
| `histogram` 2M | 82 ms | 4.7 ms | Rust on buffer 0.78 ms | 0.62 ms (f32) | CPU yes; GPU no (bins at the edges) |
| `count_primes` 300k | 289 ms | 4.4 ms | sieve 0.40 ms | 3.8 ms | all yes |
| `count_primes` 3M | — | 101 ms | sieve 4.6 ms | 21.2 ms | all yes |

For context, the O(n log n) route for inversions (`sorted(xs)` alone takes 0.95 ms at 30,000) beats the
GPU's O(n²) kernel, and RiT's `optimized` strategy already found it (3,091× in
`benchmarks/results/synthesized/inversions.count_inversions`).

Two results that looked exact on the benchmark's data turned out to be luck: on random floats, numpy's
`convolve` disagrees with Python's running sum on 97–99% of outputs, and the `f32` GPU histogram
misbins 2 values placed next to bin edges. Exactness has to be checked on adversarial inputs, not the
benchmark's.

## What this says

1. **Conversion, not the loop, is the bottleneck for O(n) functions.** Once RiT's Rust runs, 83–94%
   of the time in `moving_average`, `blur` and `histogram` is converting lists to native arrays and
   back. SIMD, BLAS or Metal can only shrink the remaining 6–20%. The largest gains available are in
   *not converting*: accepting numpy arrays (zero-copy through the buffer protocol), and keeping data
   native across repeated calls (`blur` called 25 times: 16× from that alone).
2. **Explicit SIMD adds little over what LLVM already does.** The compiler already vectorized the
   simple loops: hand-written NEON on `i64` matched the scalar loop. The 2× gain came from **narrowing
   to `i32`** (4 lanes instead of 2), which is only valid under a range guard. RiT already has guards,
   so "narrow integer types to the guarded range" is a cheap prompt or scaffold change.
3. **SIMD keeps Python's results only when it works across outputs.** `matmul` in i-k-j order, `blur`
   and the histogram's index computation give each lane its own output, so every result is computed
   in Python's order and matches bit for bit. Splitting one sum across lanes (BLAS, `cumsum`, a SIMD
   reduction of floats) changes the last bits and fails RiT's validator.
4. **Metal helps a narrow set of patterns:**
   - Integer or boolean work, where results stay exact: GPU `count_inversions` was 5.5× faster than
     the best CPU code at n = 30,000, and `count_primes` 4.8× faster than trial division at 3M.
   - Data-parallel, with each output independent.
   - At least a few milliseconds of work per call: launch plus sync costs about 0.5 ms, so the GPU lost
     at every small size.
   - Data that stays on the GPU between calls, as the `blur` iterations did.
   
   It doesn't help floating-point code that must match Python, because Apple GPUs have no `f64` (MLX:
   "float64 is not supported on the GPU"), so every float result differs. And an algorithm change
   beat the GPU every time it was available: the sieve was 4.6× faster than GPU trial division, and
   sorting beat GPU pair counting.

## Where this leaves RiT

In order of measured payoff:

1. **Accept numpy arrays and other buffer-protocol objects** as plain data, zero-copy. That's the
   prerequisite for any of the rest to show up end to end.
2. **Range-guarded type narrowing** (`i64` → `i32`, `f64` stays) in the Rust scaffold and prompt.
3. **GPU kernels as an opt-in strategy for integer, data-parallel functions**, chosen per call by
   input size, with the CPU version below the break-even point. Float GPU kernels only under an
   explicit tolerance policy, which RiT does not have and which would give up exact equality.
