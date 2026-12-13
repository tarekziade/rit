"""Where does SmolLM2-135M generation time go? (generation only; imports and loading excluded)

1. wall time of model.generate (no profiler)
2. cProfile around generate: Python self time vs time in native callees
3. torch.profiler: time inside PyTorch operators (CPU self time of top-level ops)

Python overhead per token ~= (wall - operator time) / tokens. The two profilers
add their own overhead, so (1) is the reference wall time and (2)/(3) are used
only for proportions.
"""
import argparse
import cProfile
import json
import pstats
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--batch", type=int, default=1)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL).to(a.device).eval()
    inputs = tok(["Once upon a time"] * a.batch, return_tensors="pt", padding=True).to(a.device)

    def gen():
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=a.new, do_sample=False, pad_token_id=tok.pad_token_id)
        if a.device == "mps":
            torch.mps.synchronize()
        return out

    gen()  # warm-up
    walls = []
    for _ in range(3):
        t0 = time.perf_counter()
        out = gen()
        walls.append(time.perf_counter() - t0)
    wall = sorted(walls)[1]
    n_tok = (out.shape[1] - inputs["input_ids"].shape[1]) * a.batch

    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    gen()
    pr.disable()
    cp_wall = time.perf_counter() - t0
    st = pstats.Stats(pr).stats
    py_self = sum(v[2] for k, v in st.items() if k[0] != "~")
    native_self = sum(v[2] for k, v in st.items() if k[0] == "~")
    top_py = sorted(((v[2], v[1], f"{k[2]} ({k[0].rsplit('/', 2)[-1]}:{k[1]})") for k, v in st.items() if k[0] != "~"),
                    reverse=True)[:15]

    from torch.profiler import ProfilerActivity, profile

    acts = [ProfilerActivity.CPU]
    with profile(activities=acts) as prof:
        t0 = time.perf_counter()
        gen()
        tp_wall = time.perf_counter() - t0
    # Sum self CPU time of all aten ops (each op's self time counted once).
    op_self_us = sum(e.self_cpu_time_total for e in prof.key_averages())
    res = {
        "device": a.device, "batch": a.batch, "new_tokens": n_tok, "wall_s": wall,
        "ms_per_token": wall / (n_tok / a.batch) * 1e3,
        "cprofile": {"wall_s": cp_wall, "python_self_s": py_self, "native_self_s": native_self,
                     "python_share": py_self / (py_self + native_self)},
        "torch_profiler": {"wall_s": tp_wall, "op_self_cpu_s": op_self_us / 1e6,
                           "non_op_share": max(0.0, 1 - (op_self_us / 1e6) / tp_wall)},
        "top_python_self": [{"self_s": s, "calls": c, "fn": f} for s, c, f in top_py],
    }
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
