"""A hand-written Metal RMSNorm (torch.mps.compile_shader) swapped into Qwen2.5-0.5B.

Checks correctness against the eager layer, then times prefill and decode: eager, the Metal kernel,
the 1-op ceiling for RMSNorm, and torch.compile of the eager model where it works.
"""
import json
import statistics
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2 import modeling_qwen2 as mq

dev = torch.device("mps")
res = {"torch": torch.__version__}

SRC = r"""
#include <metal_stdlib>
using namespace metal;

// One threadgroup per row. Mirrors Qwen2RMSNorm: float32 statistics, cast to T, then weight * that in T.
template <typename T>
kernel void rmsnorm(device T* out [[buffer(0)]],
                    device const T* x [[buffer(1)]],
                    device const T* w [[buffer(2)]],
                    constant uint& n [[buffer(3)]],
                    constant float& eps [[buffer(4)]],
                    uint tid [[thread_position_in_threadgroup]],
                    uint row [[threadgroup_position_in_grid]],
                    uint tg [[threads_per_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[32];
    device const T* xr = x + (ulong)row * n;
    device T* orow = out + (ulong)row * n;
    float acc = 0.0f;
    for (uint i = tid; i < n; i += tg) { float v = float(xr[i]); acc += v * v; }
    acc = simd_sum(acc);
    if (lane == 0) partial[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint nsg = (tg + 31) / 32;
        float s = lane < nsg ? partial[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) partial[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = rsqrt(partial[0] / float(n) + eps);
    for (uint i = tid; i < n; i += tg) {
        T normed = T(float(xr[i]) * r);
        orow[i] = T(float(w[i]) * float(normed));
    }
}

template [[host_name("rmsnorm_bfloat")]] kernel void rmsnorm<bfloat>(
    device bfloat*, device const bfloat*, device const bfloat*, constant uint&, constant float&,
    uint, uint, uint, uint, uint);
template [[host_name("rmsnorm_half")]] kernel void rmsnorm<half>(
    device half*, device const half*, device const half*, constant uint&, constant float&,
    uint, uint, uint, uint, uint);
template [[host_name("rmsnorm_float")]] kernel void rmsnorm<float>(
    device float*, device const float*, device const float*, constant uint&, constant float&,
    uint, uint, uint, uint, uint);
"""
lib = torch.mps.compile_shader(SRC)
KERN = {torch.bfloat16: lib.rmsnorm_bfloat, torch.float16: lib.rmsnorm_half, torch.float32: lib.rmsnorm_float}
TG = 256


def metal_rmsnorm(x, w, eps):
    x = x.contiguous()
    n = x.shape[-1]
    rows = x.numel() // n
    out = torch.empty_like(x)
    KERN[x.dtype](out, x, w, n, eps, threads=rows * TG, group_size=TG)
    return out


orig_norm = mq.Qwen2RMSNorm.forward


def norm_metal(self, h):
    if h.dtype != self.weight.dtype or h.device.type != "mps":
        return orig_norm(self, h)
    return metal_rmsnorm(h, self.weight, self.variance_epsilon)


def norm_1op(self, h):
    return h * self.weight


# ---- correctness of the kernel alone ----
torch.manual_seed(0)
layer = mq.Qwen2RMSNorm(896, eps=1e-6).to(dev, torch.bfloat16)
with torch.no_grad():
    layer.weight.copy_(torch.randn(896, device=dev, dtype=torch.bfloat16))
checks = {}
for shape in ((1, 1, 896), (1, 2048, 896), (8, 512, 896), (3, 7, 896)):
    for scale in (1.0, 1e-3, 300.0):
        h = (torch.randn(shape, device=dev) * scale).to(torch.bfloat16)
        with torch.no_grad():
            ref = orig_norm(layer, h)
            got = metal_rmsnorm(h, layer.weight, layer.variance_epsilon)
        eq = (ref == got).float().mean().item()
        diff = (ref.float() - got.float()).abs().max().item()
        checks[f"{shape} x{scale}"] = {"bitwise_equal_frac": eq, "max_abs_diff": diff}
res["kernel_checks"] = checks
print(json.dumps(checks, indent=1), flush=True)

# ---- the model ----
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16).to(dev).eval()


def timed(fn, reps=5, warm=2):
    for _ in range(warm):
        fn()
    torch.mps.synchronize()
    ts = []
    for _ in range(reps):
        a = time.perf_counter()
        fn()
        torch.mps.synchronize()
        ts.append(time.perf_counter() - a)
    return statistics.median(ts) * 1e3


def with_norm(fn_norm, f):
    mq.Qwen2RMSNorm.forward = fn_norm
    try:
        return f()
    finally:
        mq.Qwen2RMSNorm.forward = orig_norm


# end-to-end agreement: logits and greedy tokens
prompts = ["The history of the printing press begins", "def fibonacci(n):", "Paris is the capital of",
           "In 1905, Albert Einstein published"]
agree = []
for p in prompts:
    ids = tok(p, return_tensors="pt").to(dev)
    with torch.no_grad():
        g1 = model.generate(**ids, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
        l1 = model(**ids).logits.float()
        g2 = with_norm(norm_metal, lambda: model.generate(**ids, max_new_tokens=64, do_sample=False,
                                                           pad_token_id=tok.eos_token_id))
        l2 = with_norm(norm_metal, lambda: model(**ids).logits.float())
    agree.append({"prompt": p, "tokens_identical": bool(torch.equal(g1, g2)),
                  "first_divergence": next((i for i, (a, b) in enumerate(zip(g1[0].tolist(), g2[0].tolist()))
                                            if a != b), None),
                  "logits_max_abs_diff": (l1 - l2).abs().max().item()})
res["end_to_end"] = agree
print(json.dumps(agree, indent=1), flush=True)

# ---- prefill timings ----
for batch, seq in ((1, 512), (1, 2048), (8, 512)):
    ids = torch.randint(0, 150000, (batch, seq), device=dev)

    def fwd():
        with torch.no_grad():
            model(input_ids=ids, use_cache=False, logits_to_keep=1)

    row = {"eager": timed(fwd), "metal_rmsnorm": with_norm(norm_metal, lambda: timed(fwd)),
           "ceiling_rmsnorm_1op": with_norm(norm_1op, lambda: timed(fwd))}
    row["eager_again"] = timed(fwd)
    res[f"prefill_b{batch}_s{seq}_ms"] = row
    print(f"prefill b{batch} s{seq}: " + ", ".join(f"{k} {v:.1f}" for k, v in row.items()), flush=True)

# ---- decode timing (ms/token, prefill excluded) ----
ids = tok(prompts[0], return_tensors="pt").to(dev)


def gen(n):
    with torch.no_grad():
        model.generate(**ids, max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)


def ms_tok():
    return (timed(lambda: gen(129), reps=3, warm=1) - timed(lambda: gen(1), reps=3, warm=1)) / 128


res["decode_ms_per_token"] = {"eager": ms_tok(), "metal_rmsnorm": with_norm(norm_metal, ms_tok), "eager_again": ms_tok()}
print("decode:", res["decode_ms_per_token"], flush=True)

# ---- torch.compile reference on prefill ----
try:
    cm = torch.compile(model)
    ids = torch.randint(0, 150000, (1, 2048), device=dev)

    def cfwd():
        with torch.no_grad():
            cm(input_ids=ids, use_cache=False, logits_to_keep=1)

    a = time.perf_counter()
    cfwd()
    torch.mps.synchronize()
    res["compile_first_call_s"] = time.perf_counter() - a
    res["prefill_b1_s2048_torch_compile_ms"] = timed(cfwd)
    print("torch.compile prefill b1 s2048:", res["prefill_b1_s2048_torch_compile_ms"],
          "first call", res["compile_first_call_s"], flush=True)
except Exception as e:  # report, don't hide
    res["torch_compile_error"] = f"{type(e).__name__}: {str(e)[:500]}"
    print("torch.compile failed:", res["torch_compile_error"], flush=True)

json.dump(res, open(sys.argv[1], "w"), indent=1)
