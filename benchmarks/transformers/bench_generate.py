"""SmolLM2-135M greedy generation benchmark: TTFT, inter-token latency, tokens/s.

Model loading is timed separately from inference. Generated token ids are hashed
so that runs under different configurations (python / rit / torch.compile) can be
checked for identical output.

    python bench_generate.py [--batch 1] [--device cpu|mps] [--new 128] [--compile] [--repeat 3]
"""
import argparse
import hashlib
import json
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.streamers import BaseStreamer

MODEL = "HuggingFaceTB/SmolLM2-135M"
PROMPTS = ["Once upon a time", "The capital of France is", "def fibonacci(n):", "In machine learning,"]


class Clock(BaseStreamer):
    def __init__(self):
        self.times = []

    def put(self, value):
        self.times.append(time.perf_counter())

    def end(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args()

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL).to(a.device)
    model.eval()
    load_s = time.perf_counter() - t0
    if a.compile:
        model.forward = torch.compile(model.forward)

    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(a.batch)]
    inputs = tok(prompts, return_tensors="pt", padding=True).to(a.device)
    runs = []
    digest = None
    for r in range(a.repeat + 1):  # first run is warm-up (compilation, caches)
        clock = Clock()
        t1 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=a.new, do_sample=False, streamer=clock if a.batch == 1 else None,
                                 pad_token_id=tok.pad_token_id)
        if a.device == "mps":
            torch.mps.synchronize()
        t2 = time.perf_counter()
        new_tokens = (out.shape[1] - inputs["input_ids"].shape[1]) * a.batch
        d = hashlib.sha256(out.cpu().numpy().tobytes()).hexdigest()[:16]
        digest = digest or d
        assert d == digest, "non-deterministic output across repeats"
        rec = {"total_s": t2 - t1, "new_tokens": new_tokens, "tok_per_s": new_tokens / (t2 - t1)}
        if clock.times:  # times[0] = prompt echo, times[1] = first generated token
            rec["ttft_s"] = clock.times[1] - t1
            itl = [b - x for x, b in zip(clock.times[1:], clock.times[2:])]
            rec["itl_ms_median"] = statistics.median(itl) * 1e3
        if r > 0:
            runs.append(rec)
    def med(k):
        return statistics.median(x[k] for x in runs) if runs and k in runs[0] else None

    res = {
        "model": MODEL, "batch": a.batch, "device": a.device, "compile": a.compile, "new": a.new,
        "load_s": load_s, "repeats": len(runs), "digest": digest,
        "total_s_median": med("total_s"), "total_s_stdev": statistics.pstdev(x["total_s"] for x in runs),
        "tok_per_s_median": med("tok_per_s"), "ttft_s_median": med("ttft_s"), "itl_ms_median": med("itl_ms_median"),
        "text0": tok.decode(out[0], skip_special_tokens=True)[:80],
    }
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
