#!/usr/bin/env python3
"""
GPU check: the real model on a long prompt, hand-written forward pass against Hugging Face, comparing only the
A/B/C/D logits that decide every choice-mode answer. The tiny-model tests run in fp32; this covers fp16 at 32k.

  uv run --frozen python tests/check_real_model.py --model Qwen/Qwen2.5-3B-Instruct

Both sides stream the prompt in chunks: one Hugging Face pass over 32k tokens would need more memory than a T4 has.
Exits 1 if the logits are clearly wrong. Smaller differences are printed next to the answer margin, because a
difference larger than the margin can change an answer.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

CLEARLY_WRONG = 1.0  # logits


@torch.no_grad()
def hf_last_logits(model, ids, chunk):
    from transformers import DynamicCache
    cache = DynamicCache()
    logits = None
    for s in range(0, ids.shape[1], chunk):
        out = model(ids[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
        logits = out.logits[0, -1].float()
    return logits


def compare_choice_logits(model, lm, ids, choice_ids, chunk=512):
    ids = ids.to(lm.device)
    hf = hf_last_logits(model, ids, chunk)[choice_ids].tolist()
    from scissorhands.cache import ScissorhandsConfig
    cache = lm.new_cache(ScissorhandsConfig(budget=None))
    for s in range(0, ids.shape[1], chunk):
        mine = lm._forward(ids[:, s:s + chunk], s, cache)[0]
    mine = mine[choice_ids].tolist()
    a, b = sorted(hf)[-2:]
    return {"hf": hf, "mine": mine, "max_error": max(abs(x - y) for x, y in zip(hf, mine)), "hf_margin": b - a,
            "same_answer": hf.index(max(hf)) == mine.index(max(mine))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--max_len", type=int, default=32000)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--load_in_4bit", action="store_true", help="NF4 weights, as eval_longbench_v2.py loads them")
    a = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from eval_longbench_v2 import build_prompt, encode
    from scissorhands.model import ScissorhandsLM

    tok = AutoTokenizer.from_pretrained(a.model)
    kw = dict(dtype=torch.float16, device_map="cuda")
    if a.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
    forced = tok.encode("The correct answer is (", add_special_tokens=False)
    choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"]
    ds = load_dataset("THUDM/LongBench-v2", split="train")
    ex = next(e for e in ds if encode(tok, build_prompt(e), a.max_len)[1])  # the first question that hits max_len
    ids, _ = encode(tok, build_prompt(ex), a.max_len)
    ids = torch.cat([ids, torch.tensor([forced])], 1)

    worst = 0.0
    for name, fp32 in (("fp16 attention (what the sweep used)", False), ("fp32 attention", True)):
        r = compare_choice_logits(model, ScissorhandsLM(model, tok, fp32_attention=fp32), ids, choice_ids, a.chunk)
        print(f"{name}: {ids.shape[1]} tokens, max error {r['max_error']:.4f}, answer margin {r['hf_margin']:.4f}, "
              f"same answer: {r['same_answer']}\n  HF   {r['hf']}\n  mine {r['mine']}", flush=True)
        if r["max_error"] > r["hf_margin"]:
            print("  WARNING: the error is larger than the answer margin, so numerics could change this answer")
        worst = max(worst, r["max_error"])
        torch.cuda.empty_cache()
    if worst > CLEARLY_WRONG:
        print(f"FAILED: logits differ by {worst:.3f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
