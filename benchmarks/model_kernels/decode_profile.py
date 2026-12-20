"""Where does token-by-token decoding of Qwen2.5-0.5B on MPS spend its time?

1. Decode speed (ms per token, prefill excluded) in eager mode.
2. Operator count per token (torch.profiler, CPU-side dispatch).
3. Fusion ceiling: RMSNorm / rotary / SiLU*up replaced by 1-op stand-ins that cost what a perfect
   fused kernel would (one read, one write, one launch). Outputs are wrong; only timing matters.
"""
import json
import os
import statistics
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2 import modeling_qwen2 as mq

MODEL = "Qwen/Qwen2.5-0.5B"
DTYPE = getattr(torch, os.environ.get("DTYPE", "bfloat16"))
NEW = int(os.environ.get("NEW", "128"))
dev = torch.device("mps")

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE).to(dev).eval()
cfg = model.config
prompt = "The history of the printing press begins"
ids = tok(prompt, return_tensors="pt").to(dev)


def gen(n):
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    torch.mps.synchronize()
    return out


def ms_per_token(reps=3):
    gen(4)  # warm up
    ts = []
    for _ in range(reps):
        a = time.perf_counter()
        gen(1)
        b = time.perf_counter()
        gen(NEW + 1)
        c = time.perf_counter()
        ts.append(((c - b) - (b - a)) / NEW * 1e3)
    return statistics.median(ts), ts


res = {"model": MODEL, "dtype": str(DTYPE), "torch": torch.__version__, "new_tokens": NEW,
       "layers": cfg.num_hidden_layers, "hidden": cfg.hidden_size, "intermediate": cfg.intermediate_size}

base, runs = ms_per_token()
res["eager_ms_per_token"] = base
res["eager_runs"] = runs
print(f"eager: {base:.2f} ms/token  runs={['%.2f' % r for r in runs]}", flush=True)

# operator count per decoded token, from the CPU-side profiler
from torch.profiler import ProfilerActivity, profile  # noqa: E402

with profile(activities=[ProfilerActivity.CPU]) as prof:
    gen(17)
ev = prof.key_averages()
aten = [e for e in ev if e.key.startswith("aten::")]
total_calls = sum(e.count for e in aten)
top = sorted(aten, key=lambda e: -e.count)[:15]
res["aten_calls_17_tokens"] = total_calls
res["aten_top"] = [(e.key, e.count, round(e.self_cpu_time_total / 1e3, 2)) for e in top]
print(f"aten calls for 17 tokens (incl. prefill): {total_calls}  (~{total_calls / 17:.0f}/token)")
for k, c, ms in res["aten_top"]:
    print(f"  {k:<32} {c:>6}  self CPU {ms:>8.2f} ms")

# ---- fusion ceilings ----
orig_norm = mq.Qwen2RMSNorm.forward
orig_rope = mq.apply_rotary_pos_emb
orig_mlp = mq.Qwen2MLP.forward


def norm_1op(self, h):
    return h * self.weight  # one elementwise launch, same bytes as a fused RMSNorm


def mlp_fused_act(self, x):
    g = self.gate_proj(x)
    return self.down_proj(g * self.up_proj(x))  # SiLU removed: what fusing act into mul would cost


def rope_1op(q, k, cos, sin, unsqueeze_dim=1):
    return q * cos.unsqueeze(unsqueeze_dim), k * cos.unsqueeze(unsqueeze_dim)


def attn_rope_patch(fn):
    # Qwen2Attention resolves apply_rotary_pos_emb through the kernelized-function hook; patch the module
    # global and every attention instance's attribute if present.
    mq.apply_rotary_pos_emb = fn
    for m in model.modules():
        if isinstance(m, mq.Qwen2Attention):
            for name in ("apply_rotary_pos_emb", "rotary_fn"):
                if hasattr(m, name):
                    setattr(m, name, fn)


def ceiling(label, setup, teardown):
    setup()
    t, r = ms_per_token()
    teardown()
    res[label] = t
    print(f"{label}: {t:.2f} ms/token ({(base - t) / base * 100:+.1f}% time saved)  runs={['%.2f' % x for x in r]}",
          flush=True)


ceiling("ceiling_rmsnorm_1op", lambda: setattr(mq.Qwen2RMSNorm, "forward", norm_1op),
        lambda: setattr(mq.Qwen2RMSNorm, "forward", orig_norm))
ceiling("ceiling_rope_1op", lambda: attn_rope_patch(rope_1op), lambda: attn_rope_patch(orig_rope))
ceiling("ceiling_act_fused", lambda: setattr(mq.Qwen2MLP, "forward", mlp_fused_act),
        lambda: setattr(mq.Qwen2MLP, "forward", orig_mlp))


def all_on():
    mq.Qwen2RMSNorm.forward = norm_1op
    attn_rope_patch(rope_1op)
    mq.Qwen2MLP.forward = mlp_fused_act


def all_off():
    mq.Qwen2RMSNorm.forward = orig_norm
    attn_rope_patch(orig_rope)
    mq.Qwen2MLP.forward = orig_mlp


ceiling("ceiling_all_three", all_on, all_off)
again, _ = ms_per_token()
res["eager_again_ms_per_token"] = again
print(f"eager again: {again:.2f} ms/token")
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "decode_profile.json", "w"), indent=1)
