#!/usr/bin/env python3
"""
Minimal HTTP inference server with a Scissorhands-budgeted KV cache.

  uv run python serve.py --model Qwen/Qwen2.5-3B-Instruct --budget 4096 --port 8000

  curl -s localhost:8000/generate -H 'content-type: application/json' \
       -d '{"prompt": "Summarise: ...", "max_new_tokens": 200, "budget": 2048}'

One request runs at a time (a lock serialises GPU use); budget can be set per request
("none" = full cache). Bind to 127.0.0.1 and reach it through an SSH tunnel rather than
opening a firewall port.
"""
import argparse
import threading

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from scissorhands.cache import ScissorhandsConfig
from scissorhands.energy import EnergyMeter
from scissorhands.model import ScissorhandsLM

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
ap.add_argument("--dtype", default="float16")
ap.add_argument("--budget", default="4096")
ap.add_argument("--max_input_tokens", type=int, default=32000)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--no_energy", action="store_true", help="disable Zeus per-request energy measurement")
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype),
                                             device_map="cuda").eval()
lm = ScissorhandsLM(model, tok)
lock = threading.Lock()
meter = EnergyMeter(enabled=not args.no_energy)
stop_ids = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"),
                        tok.convert_tokens_to_ids("<|eot_id|>")} if isinstance(i, int) and i >= 0]

app = FastAPI(title="Scissorhands KV inference")


class Req(BaseModel):
    prompt: str
    max_new_tokens: int = 256
    budget: str | None = None  # tokens per head per layer, or "none"
    chat: bool = True


def _budget(b):
    b = args.budget if b is None else b
    return None if str(b).lower() == "none" else int(b)


@app.get("/health")
def health():
    return {"ok": True, "model": args.model, "default_budget": args.budget}


@app.post("/generate")
def generate(r: Req):
    if r.chat and tok.chat_template:
        ids = tok.apply_chat_template([{"role": "user", "content": r.prompt}],
                                      add_generation_prompt=True, return_tensors="pt")
        if not isinstance(ids, torch.Tensor):
            ids = ids["input_ids"]
    else:
        ids = tok(r.prompt, return_tensors="pt").input_ids
    if ids.shape[1] > args.max_input_tokens:
        return {"error": f"prompt has {ids.shape[1]} tokens > max_input_tokens={args.max_input_tokens}"}
    try:
        cfg = ScissorhandsConfig(budget=_budget(r.budget))
    except ValueError as e:
        return {"error": str(e)}
    with lock:
        try:
            out, _, st = lm.generate(ids, cfg, max_new_tokens=r.max_new_tokens, stop_ids=stop_ids, meter=meter)
        finally:
            meter.cancel_open()
            torch.cuda.empty_cache()
    return {"text": tok.decode(out, skip_special_tokens=True), "stats": vars(st)}


if __name__ == "__main__":
    uvicorn.run(app, host=args.host, port=args.port)
