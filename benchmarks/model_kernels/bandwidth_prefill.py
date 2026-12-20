"""Two checks: (1) is decode bound by reading the weights? (2) do the fusion ceilings matter in prefill?"""
import json
import statistics
import sys
import time

import torch
from transformers import AutoModelForCausalLM
from transformers.models.qwen2 import modeling_qwen2 as mq

dev = torch.device("mps")
res = {}


def timed(fn, reps=10, warm=3):
    for _ in range(warm):
        fn()
    torch.mps.synchronize()
    ts = []
    for _ in range(reps):
        a = time.perf_counter()
        fn()
        torch.mps.synchronize()
        ts.append(time.perf_counter() - a)
    return statistics.median(ts)


# (1) memory bandwidth on this GPU
def bandwidth():
    x = torch.empty(512 * 1024 * 1024, dtype=torch.bfloat16, device=dev)  # 1 GiB
    y = torch.empty_like(x)
    s = timed(lambda: y.copy_(x))
    res["copy_GBps"] = 2 * x.numel() * 2 / s / 1e9  # bytes read + bytes written, per second
    w = torch.randn(151936, 896, dtype=torch.bfloat16, device=dev)  # lm_head-sized matrix
    v = torch.randn(1, 896, dtype=torch.bfloat16, device=dev)
    s = timed(lambda: v @ w.T)
    res["lm_head_matvec_ms"] = s * 1e3
    res["lm_head_matvec_GBps"] = w.numel() * 2 / s / 1e9


bandwidth()
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16).to(dev).eval()
nbytes = sum(p.numel() * p.element_size() for p in model.parameters())
res["weight_bytes"] = nbytes
res["decode_floor_ms_at_copy_bw"] = nbytes / (res["copy_GBps"] * 1e9) * 1e3  # every weight read once per token
print(json.dumps(res, indent=1), flush=True)

# (2) prefill forward time, eager vs all-three ceiling
orig = (mq.Qwen2RMSNorm.forward, mq.apply_rotary_pos_emb, mq.Qwen2MLP.forward)


def on():
    mq.Qwen2RMSNorm.forward = lambda self, h: h * self.weight
    mq.apply_rotary_pos_emb = lambda q, k, cos, sin, unsqueeze_dim=1: (q * cos.unsqueeze(1), k * cos.unsqueeze(1))
    mq.Qwen2MLP.forward = lambda self, x: self.down_proj(self.gate_proj(x) * self.up_proj(x))


def off():
    mq.Qwen2RMSNorm.forward, mq.apply_rotary_pos_emb, mq.Qwen2MLP.forward = orig


for batch, seq in ((1, 512), (1, 2048), (8, 512)):
    ids = torch.randint(0, 150000, (batch, seq), device=dev)

    def fwd():
        with torch.no_grad():
            model(input_ids=ids, use_cache=False, logits_to_keep=1)

    e = timed(fwd, reps=5, warm=2)
    on()
    c = timed(fwd, reps=5, warm=2)
    off()
    e2 = timed(fwd, reps=5, warm=2)
    row = {"eager_ms": e * 1e3, "ceiling_ms": c * 1e3, "eager_again_ms": e2 * 1e3,
           "saved_pct": (min(e, e2) - c) / min(e, e2) * 100}
    res[f"prefill_b{batch}_s{seq}"] = row
    print(f"prefill batch={batch} seq={seq}: {row}", flush=True)

json.dump(res, open(sys.argv[1], "w"), indent=1)
