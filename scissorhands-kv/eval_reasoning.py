#!/usr/bin/env python3
"""
Evaluate Scissorhands on compute-heavy reasoning tasks: MATH-500 and GSM8K, plus GPQA (4-option, graded by
letter), AIME25, AIME26 and HMMT from the VaSE harness's data files.

LongBench v2 mostly tests whether eviction keeps the right part of a long *prompt*. Here the prompt is a
short problem (~100-300 tokens) and the model writes a long chain of thought (300-2000 tokens), so the
cache fills during *decode*: Scissorhands keeps choosing which of the model's own reasoning steps to keep,
which is the setting the persistence-of-importance idea was proposed for. The 3B model also scores well
above chance here (MATH-500 ~60%, GSM8K ~85% at full cache), so losses are easy to see.

Budgets
  --budget N            N tokens per KV head per layer (prompt + generated so far)
  --budget none         full cache (the reference)
  --ratio R --ratio_ref results/X_full.jsonl
                        B = ceil((prompt + generated tokens of the full-cache answer) / R) for each question,
                        the paper's compression ratio. Questions missing from the reference are skipped.

Examples
  uv run python eval_reasoning.py --task gsm8k --budget none --limit 200 --out results/gsm8k_full.jsonl
  uv run python eval_reasoning.py --task gsm8k --ratio 4 --ratio_ref results/gsm8k_full.jsonl --limit 200 \\
      --out results/gsm8k_r4.jsonl
  uv run python analyze.py results/gsm8k_full.jsonl results/gsm8k_r4.jsonl
"""
import argparse
import json
import math
import os
import subprocess
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_longbench_v2 import dataset_revision, file_sha256, git_sha, gpu_conditions, load_resume
from scissorhands.cache import POLICIES, ScissorhandsConfig
from scissorhands.energy import EnergyMeter
from scissorhands.grading import extract_answer, is_equiv
from scissorhands.model import ScissorhandsLM

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
# The VaSE harness's committed task files (GPQA with its options and answer-format line already in the
# question; AIME and HMMT as problem/answer), so both harnesses ask the same questions.
VASE_DATA = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src",
                                          "hpml_26_project_team1", "eval", "reasoning_tasks", "data"))
# (HF dataset, config, split) or a local .jsonl path, and the max_new_tokens each task needs by default
TASKS = {
    "math500": (("HuggingFaceH4/MATH-500", None, "test"), 2048),
    "gsm8k": (("openai/gsm8k", "main", "test"), 1024),
    "gpqa": (os.path.join(VASE_DATA, "gpqa", "test.jsonl"), 8192),
    "aime25": (os.path.join(VASE_DATA, "aime25", "test.jsonl"), 8192),
    "aime26": (os.path.join(VASE_DATA, "aime26", "test.jsonl"), 8192),
    "hmmt": (os.path.join(VASE_DATA, "hmmt", "test.jsonl"), 8192),
}


def normalize_example(ex, i, task):
    """{_id, problem, answer, subject, level} from a MATH-500 row, a GSM8K row or a --data_file row."""
    problem = ex.get("problem") or ex.get("question")
    answer = ex.get("answer")
    if task == "gsm8k" and isinstance(answer, str) and "####" in answer:
        answer = answer.split("####")[-1].strip().replace(",", "")
    _id = ex.get("unique_id") or ex.get("_id") or ex.get("id")
    return {"_id": str(_id if _id is not None else f"{task}-{i}"), "problem": problem.strip(),
            "answer": str(answer).strip(), "subject": ex.get("subject"), "level": ex.get("level")}


def task_file(a):
    """The local .jsonl the questions come from (--data_file, or a task kept as a file), else None."""
    if a.data_file:
        return a.data_file
    src = TASKS[a.task][0]
    return src if isinstance(src, str) else None


def load_task(a):
    path = task_file(a)
    if path:
        return load_dataset("json", data_files=path, split="train")
    name, config, split = TASKS[a.task][0]
    return load_dataset(name, config, split=split, **({"revision": a.dataset_revision} if a.dataset_revision else {}))


def encode(tok, problem):
    if tok.chat_template:
        ids = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": problem}],
                                      add_generation_prompt=True, return_tensors="pt")
        return ids if isinstance(ids, torch.Tensor) else ids["input_ids"]
    return tok(f"{problem}\n{SYSTEM}\n", return_tensors="pt").input_ids


def reference_lengths(path):
    """{_id: prompt + generated tokens} from a full-cache results file."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("error") or r.get("new_tokens") is None:
                continue
            if r.get("run", {}).get("budget") not in (None, "none"):
                sys.exit(f"--ratio_ref {path} isn't a full-cache run (its budget is {r['run']['budget']})")
            out[r["_id"]] = r["prompt_tokens"] + r["new_tokens"]
    return out


def run_settings(a, model, ds):
    keys = ("task", "model", "dtype", "load_in_4bit", "budget", "ratio", "history_window", "recent_window",
            "drop_frac", "layer_schedule", "score_chunk", "policy", "keep_first", "normalize_scores",
            "max_new_tokens")
    path = task_file(a)
    data = {"data_file": os.path.basename(path), "data_sha256": file_sha256(path)} if path else {}
    if a.ratio_ref:
        data["ratio_ref"] = os.path.basename(a.ratio_ref)
    if a.cuda_graph:  # only when set, so results files from before the flag still resume
        data["cuda_graph"] = True
    return {**{k: getattr(a, k) for k in keys}, **data,
            "model_revision": getattr(model.config, "_commit_hash", None) or a.model_revision,
            "dataset_revision": None if path else dataset_revision(ds, a.dataset_revision),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")}


def eviction_config(a, budget):
    return ScissorhandsConfig(budget=budget, history_window=a.history_window, recent_window=a.recent_window,
                              drop_frac=a.drop_frac, layer_schedule=a.layer_schedule, score_chunk=a.score_chunk,
                              policy=a.policy, keep_first=a.keep_first, normalize_scores=a.normalize_scores)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="math500", choices=sorted(TASKS))
    ap.add_argument("--data_file", default=None, help="a .jsonl with problem/question and answer fields instead")
    ap.add_argument("--dataset_revision", default=None)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--model_revision", default=None)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--load_in_4bit", action="store_true")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--budget", default="none", help="tokens per KV head per layer, or 'none' for the full cache")
    g.add_argument("--ratio", type=float, default=None,
                   help="B = ceil(full-cache answer length / R) per question; needs --ratio_ref")
    ap.add_argument("--ratio_ref", default=None, help="the full-cache results file --ratio measures lengths from")
    ap.add_argument("--history_window", type=int, default=400)
    ap.add_argument("--recent_window", type=int, default=10)
    ap.add_argument("--drop_frac", type=float, default=0.5)
    ap.add_argument("--layer_schedule", default="uniform", choices=["uniform", "linear"])
    ap.add_argument("--score_chunk", type=int, default=128)
    ap.add_argument("--policy", default="scissorhands", choices=POLICIES)
    ap.add_argument("--keep_first", type=int, default=0, help="never evict the first N tokens (attention sinks)")
    ap.add_argument("--normalize_scores", action="store_true")
    ap.add_argument("--max_new_tokens", type=int, default=None,
                    help="default: 2048 for math500, 1024 for gsm8k, 8192 for gpqa, aime25, aime26 and hmmt")
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems")
    ap.add_argument("--no_energy", action="store_true")
    ap.add_argument("--cuda_graph", action="store_true",
                    help="replay each decode step from a CUDA graph (scissorhands/model.py). The same algorithm "
                         "as the eager loop, but attention over the whole static buffer can round "
                         "differently, so a greedy near-tie can pick another token")
    ap.add_argument("--energy_idle_s", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.max_new_tokens is None:
        a.max_new_tokens = TASKS[a.task][1]
    if a.ratio is not None:
        if a.ratio <= 0:
            ap.error("--ratio must be > 0")
        if not a.ratio_ref:
            ap.error("--ratio needs --ratio_ref, the full-cache run whose answer lengths it divides")
    elif a.ratio_ref:
        ap.error("--ratio_ref only goes with --ratio")
    a.fixed_budget = None if (a.ratio or str(a.budget).lower() == "none") else int(a.budget)
    try:
        eviction_config(a, a.fixed_budget)
    except ValueError as e:
        ap.error(str(e))
    return a


def main(argv=None):
    a = parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ref_len = reference_lengths(a.ratio_ref) if a.ratio else None

    rev = {"revision": a.model_revision} if a.model_revision else {}
    tok = AutoTokenizer.from_pretrained(a.model, **rev)
    kw = dict(dtype=getattr(torch, a.dtype), device_map="cuda" if torch.cuda.is_available() else "cpu", **rev)
    if a.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=getattr(torch, a.dtype))
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
    lm = ScissorhandsLM(model, tok, cuda_graph=a.cuda_graph)
    meter = EnergyMeter(enabled=not a.no_energy, idle_seconds=a.energy_idle_s)
    print(f"energy: {'Zeus on' if meter.enabled else 'off'}"
          + (f", idle GPU power {meter.idle_w:.1f} W" if meter.idle_w is not None else ""), flush=True)

    stop_ids = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            stop_ids.add(tid)
    stop_ids.discard(None)

    ds = load_task(a)
    run = run_settings(a, model, ds)
    sha = git_sha()
    done = set()
    if os.path.exists(a.out):
        done = load_resume(a.out, run)
        print(f"resuming: {len(done)} problems already in {a.out}")
    n = min(a.limit, len(ds)) if a.limit else len(ds)

    skipped = 0
    with open(a.out, "a", encoding="utf-8") as fout:
        for i in range(n):
            ex = normalize_example(ds[i], i, a.task)
            if ex["_id"] in done:
                continue
            ids = encode(tok, ex["problem"])
            T = ids.shape[1]
            if a.ratio:
                if ex["_id"] not in ref_len:
                    skipped += 1
                    continue
                B = max(math.ceil(ref_len[ex["_id"]] / a.ratio), eviction_config(a, None).floor())
            else:
                B = a.fixed_budget
            try:
                out_ids, _, st = lm.generate(ids, eviction_config(a, B), max_new_tokens=a.max_new_tokens,
                                             stop_ids=list(stop_ids), meter=meter)
                err = None
            except torch.cuda.OutOfMemoryError:
                meter.cancel_open()
                torch.cuda.empty_cache()
                out_ids, st, err = [], None, "OOM"
            response = tok.decode(out_ids, skip_special_tokens=True)
            pred = extract_answer(response, a.task) if st else None
            rec = {
                "_id": ex["_id"], "task": a.task, "subject": ex["subject"], "level": ex["level"],
                "answer": ex["answer"], "pred": pred, "judge": is_equiv(pred, ex["answer"]),
                "response": response, "error": err, "budget": B, "prompt_tokens": T, "truncated": False,
                "hit_max_tokens": bool(st) and st.new_tokens >= a.max_new_tokens,
                **({k: (round(v, 3) if isinstance(v, float) else v) for k, v in vars(st).items()} if st else {}),
                **gpu_conditions(), "git_sha": sha, "run": run,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"[{i+1}/{n}] T={T} B={B} new={rec.get('new_tokens', 0)} pred={pred!r} gold={ex['answer']!r} "
                  f"{'OK' if rec['judge'] else 'x'} decode={rec.get('decode_s', 0):.1f}s"
                  + (f" energy={rec['energy_total_j']:.0f}J" if rec.get("energy_total_j") is not None else ""),
                  flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if skipped:
        print(f"skipped {skipped} problems with no full-cache row in {a.ratio_ref}", flush=True)
    run_summary(a.out)


def run_summary(path):
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "summarize.py"), path])


if __name__ == "__main__":
    main()
