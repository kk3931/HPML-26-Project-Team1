"""Evaluate LRU KV eviction on MATH-500.

    python eval_math500.py --budget none --per_level 20 --out results/full_math.jsonl
    python eval_math500.py --budget 256 --policy lru --per_level 20 --out results/lru_b256_math.jsonl

Prompts are short (~100 tokens) and the model writes long step-by-step answers,
so the KV cache grows during decoding and that is where eviction acts. The budget
is therefore an absolute token count per KV head per layer, not a share of the
prompt. Answers are graded from the last \\boxed{} (see lru/math_grade.py).

Writes one JSON row per problem and resumes like eval_longbench_v2.py.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from eval_longbench_v2 import done_ids, git_sha, stop_token_ids
from lru import harness
from lru.cache import LRUConfig, POLICIES
from lru.energy import EnergyMeter
from lru.math_grade import grade

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def load_problems(path: str, per_level: int | None, levels, limit: int | None, task: str = "math500"):
    # split on "\n" only: str.splitlines() also breaks at U+2028, \x85 and the like, which gpqa's text contains
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").split("\n") if l.strip()]
    for i, r in enumerate(rows):       # VaSE's task files (the sweep's shared questions): unique_id (math), id (aime26, gpqa)
        r.setdefault("_id", r.get("unique_id") or f"{task}-{r['id'] if r.get('id') is not None else i}")
        r.setdefault("problem", r.get("question"))      # gpqa's file calls the problem "question"
        r["level"] = int(r["level"]) if str(r.get("level", "")).isdigit() else r.get("level")
        r.setdefault("subject", None)
    if levels:
        rows = [r for r in rows if r["level"] in levels]
    if per_level:
        # the first N of each level in file order: a fixed, balanced subset
        seen, keep = defaultdict(int), []
        for r in rows:
            if seen[r["level"]] < per_level:
                seen[r["level"]] += 1
                keep.append(r)
        rows = keep
    if limit:
        rows = rows[:limit]
    return rows


def build_prompt(tok, problem: str, task: str = "math500") -> str:
    # gpqa's question already ends with its own answer-format line (VaSE adds no instruction there either)
    content = problem if task == "gpqa" else f"{problem}\n{INSTRUCTION}"
    messages = [{"role": "user", "content": content}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="math500", help="math500 (default), aime26 or gpqa: names the run and picks the prompt")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--model_revision", default=None)
    p.add_argument("--data_file", default=str(Path(__file__).parent / "data" / "math500.jsonl"))
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--budget", default="none", help="tokens per KV head per layer, or 'none'")
    p.add_argument("--policy", default="lru", choices=POLICIES)
    p.add_argument("--keep_first", type=int, default=4, help="protect the first N tokens")
    p.add_argument("--prefill_chunk", type=int, default=512)
    p.add_argument("--score_chunk", type=int, default=128)
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--per_level", type=int, default=None, help="first N problems of each level")
    p.add_argument("--levels", type=int, nargs="*", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no_math_verify", action="store_true", help="strict string match only")
    p.add_argument("--no_energy", action="store_true")
    p.add_argument("--energy_idle_s", type=float, default=5.0)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--profile_n", type=int, default=1)
    p.add_argument("--profile_steps", type=int, default=48,
                   help="decode steps traced in the profiled run (more = more memory)")
    p.add_argument("--profile_skip_full", type=int, default=256,
                   help="full cache: decode steps before the traced window")
    p.add_argument("--cuda_graph", action="store_true",
                   help="decode from a captured CUDA graph on a fixed-size cache "
                        "(single prompts, policy lru or recent)")
    p.add_argument("--pool", type=int, default=0,
                   help="span pooling: max-pool LRU scores over this many neighbouring tokens (odd; 0 = off)")
    p.add_argument("--attn_fp32", action="store_true",
                   help="attention matmuls in fp32 (the old path); default is the model dtype")
    p.add_argument("--evict_slack", type=int, default=0,
                   help="batched eviction: let the cache grow this many tokens past the budget, "
                        "then cut it back at once (0 = evict whenever over budget)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(out)
    if skip:
        print(f"resuming, {len(skip)} problems already done")

    tok, model, lm, weights_mb = harness.load_model(
        args.model, args.model_revision, args.dtype, args.score_chunk,
        attn_fp32=args.attn_fp32, cuda_graph=args.cuda_graph)
    stops = stop_token_ids(tok)
    budget = None if args.budget == "none" else int(args.budget)
    cfg = LRUConfig(budget=budget, keep_first=args.keep_first, policy=args.policy,
                    evict_slack=args.evict_slack, pool=args.pool)

    meter = EnergyMeter(enabled=not args.no_energy, idle_seconds=args.energy_idle_s)
    if meter.enabled:
        print(f"idle GPU power: {meter.idle_w:.1f} W")

    rows = load_problems(args.data_file, args.per_level, args.levels, args.limit, args.task)
    run_info = {
        "task": args.task, "model": args.model, "dtype": args.dtype,
        "budget": args.budget, "ratio": None, "policy": args.policy,
        "keep_first": args.keep_first, "prefill_chunk": args.prefill_chunk,
        "mode": "generate", "max_new_tokens": args.max_new_tokens, "forced": False,
        "closed_book": False, "per_level": args.per_level,
        "warmup": args.warmup, "repeat": args.repeat, "weights_mb": weights_mb,
        "attn_precision": "fp32" if args.attn_fp32 else args.dtype,
        "tracks_use": args.policy == "lru" and budget is not None,  # LRU bookkeeping on?
        "evict_slack": args.evict_slack, "pool": args.pool, "cuda_graph": args.cuda_graph,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "git_sha": git_sha(),
    }
    todo = [r for r in rows if r["_id"] not in skip]
    print(f"{len(todo)} problems to run: {run_info}")

    def ids_for(r):
        return tok(build_prompt(tok, r["problem"], args.task), return_tensors="pt",
                   add_special_tokens=False).input_ids

    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, prefill_chunk=args.prefill_chunk,
                      stop_ids=stops)
    if todo:
        harness.warmup(lm, ids_for(todo[0]), cfg, args.warmup, **gen_kwargs)
        # Profile a window of decode steps where eviction is active: just after
        # the cache passes the budget (or mid-answer for the full cache). Stop
        # tokens are ignored so the window is always reached; text is discarded.
        prof_kwargs = dict(gen_kwargs, stop_ids=None)
        for k, r in enumerate(todo[:args.profile_n]):
            ids_p = ids_for(r)
            skip = (max(0, budget - ids_p.shape[1]) + 16) if budget else args.profile_skip_full
            stem = out.with_suffix("") if k == 0 else Path(f"{out.with_suffix('')}.p{k}")
            harness.profile(lm, ids_p, cfg, stem, decode_skip=skip,
                            decode_active=args.profile_steps, **prof_kwargs)

    n_done = n_right = 0
    with open(out, "a", encoding="utf-8") as f:
        for r in todo:
            ids = ids_for(r)
            t0 = time.perf_counter()
            try:
                runs = harness.measure(lm, ids, cfg, meter, repeat=args.repeat, **gen_kwargs)
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                f.write(json.dumps({"_id": r["_id"], "error": f"OOM: {e}"}) + "\n")
                f.flush()
                print(f"  {r['_id']}: OOM, skipped")
                continue

            text = runs[0]["text"]
            g = grade(text, r["answer"], use_math_verify=not args.no_math_verify)
            n_done += 1
            n_right += g["correct"]
            fields = harness.row_fields(runs)
            f.write(json.dumps({
                "_id": r["_id"], "level": r["level"], "subject": r["subject"],
                "gold": r["answer"], **g,
                "output": text, "truncated": False, "budget": budget,
                **fields,
                "total_s": time.perf_counter() - t0,
                "run": run_info,
            }, ensure_ascii=False) + "\n")
            f.flush()
            e = fields["energy_total_j"] or 0
            print(f"  {n_done}/{len(todo)} acc={n_right / n_done:.3f} L{r['level']} "
                  f"out={fields['new_tokens']} cap={int(fields['hit_cap'])} "
                  f"J={e:.0f} {g['grader']}")

    print(f"\ndone: {n_right}/{n_done} correct -> {out}")


if __name__ == "__main__":
    main()
