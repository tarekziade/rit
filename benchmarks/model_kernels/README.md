# Kernel detection for the model itself: Qwen2.5-0.5B on Apple's GPU

Question: could RiT's idea (find the hot part, have a model write a faster kernel, validate, swap it
in) apply to running a transformers model rather than its surrounding Python? Measured before
building anything.

Machine: Apple M5 (10 cores, 32 GiB), macOS, PyTorch 2.15.0 on MPS, transformers 5.27.1,
`Qwen/Qwen2.5-0.5B` in bfloat16, batch 1 greedy decoding unless stated. Measured 2026-12-20.

## Context

- transformers marks some layers as replaceable by kernels from the Hub:
  `@use_kernel_forward_from_hub("RMSNorm")` and `("rotary_pos_emb")` in Qwen2 and Llama, filled in by
  `kernelize`. In transformers 5.27.1 every entry of that mapping is for `cuda`, `rocm` or `xpu`, so on
  a Mac these layers run in eager PyTorch.
- Checked directly: loading with `use_kernels=True` on MPS leaves all 49 `Qwen2RMSNorm` layers on the
  eager `forward`, and prefill of 2,048 tokens takes 183.0 ms with or without it. On transformers
  `main` (fetched 2026-12-20) the `RMSNorm` entry is still `LigerRMSNorm` for `("cuda", "rocm")` only.
  The `kernels` library itself does support Apple's GPU (it maps `mps` to a `metal` backend); the gap
  is the mapping, and probably a Metal build of an RMSNorm kernel on the Hub (not checked).
- PyTorch 2.15 compiles Metal shaders at run time (`torch.mps.compile_shader`), so a generated kernel
  can be dropped into a PyTorch model on a Mac without MLX.
- Eager `Qwen2RMSNorm` is about 7 tensor operations (cast to float32, square, mean, add, rsqrt,
  multiply, cast back, multiply by the weight), and the model runs 49 of them per token.

## Scripts and results

| script | measures | results |
|---|---|---|
| `decode_profile.py` | ms per decoded token; operator count; time saved when RMSNorm, rotary and SiLU×up are replaced by one-operation stand-ins | `results-decode-profile.json` |
| `bandwidth_prefill.py` | GPU memory bandwidth; the same stand-ins during prefill | `results-bandwidth-prefill.json` |
| `metal_rmsnorm.py` | a hand-written Metal RMSNorm: correctness against eager, prefill and decode timings, `torch.compile` for reference | `results-metal-rmsnorm.json` |

Run each with `HF_HUB_OFFLINE=1 python <script> <out.json>` in a venv with torch and transformers and
the model in the Hub cache. The stand-ins compute wrong outputs on purpose; only their timing is used.

## Decoding is bound by reading the weights

| | ms per token |
|---|---|
| eager | 9.8 (two runs: 9.77, 9.80) |
| floor: 988 MB of weights read once per token at the measured 114 GB/s | 8.7 |
| RMSNorm, rotary, SiLU×up each replaced by one operation (wrong outputs) | 9.86, 9.80, 9.65: within noise each |
| all three replaced at once | 9.15 (6.4% less) |
| hand-written Metal RMSNorm | 9.30 (eager runs: 9.72, 9.54) |

About 89% of each token's time is the GPU reading the weights; fusing small operations can only touch
the remaining ~1 ms. Decoding also dispatches about 4,500 `aten` calls per token (views included),
but the CPU side runs ahead of the GPU, so fewer launches barely shows.

## Prefill is where kernels pay off

| prompt | eager | Metal RMSNorm | RMSNorm one-op stand-in | all three stand-ins |
|---|---|---|---|---|
| 1 × 512 | 49.7 ms (again: 52.6) | **41.0 ms** (−18%) | 43.4 ms | 39.4 ms |
| 1 × 2,048 | 185.4 ms (again: 187.7) | **151.1 ms** (−19%) | 160.3 ms | 145.8 ms |
| 8 × 512 | 357.3 ms (again: 355.0) | **283.3 ms** (−21%) | 303.3 ms | 273.5 ms |
| 1 × 2,048, `torch.compile` of the whole model | 156.4 ms (first call 6.2 s) | | | |

The stand-ins columns come from two different scripts, run minutes apart. The one-op stand-in is not a
true lower bound: the fused kernel beat it, because a broadcast multiply in eager PyTorch is not free
either. RMSNorm alone accounts for most of what all three stand-ins save.

## Correctness of the Metal kernel

- On its own (random inputs at 1, 10⁻³ and 300 times unit scale): bit-for-bit equal to eager on
  every element for shapes up to 21 rows; on 2,048- and 4,096-row inputs, 99.9989–99.9998% of
  elements are equal and the rest differ by one bfloat16 rounding step (max difference 0.03).
- In the model, over four prompts and 64 greedy tokens: three produce identical tokens, one diverges at
  token 11. Maximum logit difference 0.22.

So the kernel is equivalent within bfloat16 tolerance, not bit for bit. RiT's rule for Python code
(exact equality) cannot apply here: a validator for model kernels needs tolerances, as transformers'
own tests use, plus end-to-end checks such as greedy agreement, which this kernel would fail on one
prompt in four even though it is arguably as accurate as eager.

## What this says

1. **For batch-1 decoding on this machine, kernels are the wrong lever.** The weights dominate. What
   helps decoding is reading fewer bytes: quantized weights, or batching several requests.
2. **For prefill, batched inference and training, one hand-written kernel was worth 18–21%**, more than
   `torch.compile` gave the whole model, with no compile wait. That is the regime for a RiT-style
   loop: find layers with a kernel slot and no kernel for this device, generate one, validate within
   tolerance, keep it if faster.
3. **The hard part is validation, not generation.** Greedy-token agreement alone cannot separate a
   kernel that merely rounds differently from one that is wrong. The natural references are the
   model's recorded outputs with their tolerances, such as transformers' integration test
   expectations or MIC contracts, checked over many shapes, not just the benchmark's.
