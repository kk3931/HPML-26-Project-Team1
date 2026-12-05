"""Evaluate LRU KV eviction on LongBench v2.

    python eval_longbench_v2.py --budget none --limit 10 --out results/smoke.jsonl
    python eval_longbench_v2.py --ratio 4 --out results/lru_r4.jsonl

Writes one JSON row per question. Rerunning the same command resumes: finished
questions are skipped, so a preempted VM costs only the question in flight.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import torch

from lru import harness
from lru.cache import LRUConfig, POLICIES
from lru.energy import EnergyMeter

# Official LongBench v2 zero-shot template.
TEMPLATE = """Please read the following text and answer the question below.

<text>
{context}
</text>

What is the correct answer to this question: {question}
Choices:
(A) {A}
(B) {B}
(C) {C}
(D) {D}

Format your response as follows: "The correct answer is (insert answer here)"."""

FORCED = "The correct answer is ("


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def middle_truncate(tok, text: str, max_tokens: int):
    """Keep the start and the end, drop the middle. What the official harness does."""
    ids = tok(text, add_special_tokens=False).input_ids
    if len(ids) <= max_tokens:
        return text, False
    half = max_tokens // 2
    kept = tok.decode(ids[:half]) + "\n...\n" + tok.decode(ids[-half:])
    return kept, True


def build_prompt(tok, row, max_len: int, closed_book: bool, force: bool = True):
    context = "" if closed_book else row["context"]
    budget = max_len - 400                      # leave room for question and choices
    context, truncated = middle_truncate(tok, context, budget)
    body = TEMPLATE.format(context=context, question=row["question"],
                           A=row["choice_A"], B=row["choice_B"],
                           C=row["choice_C"], D=row["choice_D"])
    messages = [{"role": "user", "content": body}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return (prompt + FORCED if force else prompt), truncated


ANSWER_RE = re.compile(r"correct answer is\s*\(?\s*([ABCD])\b", re.I)


def parse_answer(text: str, forced: bool):
    """Letter the model chose, or '' if none can be found (scored wrong)."""
    if forced:
        return text.strip()[:1].upper()
    m = ANSWER_RE.findall(text)
    if m:
        return m[-1].upper()
    m = re.findall(r"\(([ABCD])\)", text)
    return m[-1].upper() if m else ""


def stop_token_ids(tok):
    """EOS plus the chat end-of-turn token, so generation ends when the answer does."""
    ids = set()
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    for t in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id and i >= 0:
            ids.add(i)
    return sorted(ids)


def choice_ids(tok):
    """Token id for each of A, B, C, D as they appear after '('."""
    ids = []
    for letter in "ABCD":
        enc = tok(letter, add_special_tokens=False).input_ids
        if len(enc) != 1:
            raise ValueError(f"'{letter}' is not a single token for this tokenizer")
        ids.append(enc[0])
    return ids


def load_rows(args):
    if args.data_file:
        rows = [json.loads(l) for l in Path(args.data_file).read_text().splitlines() if l.strip()]
    else:
        from datasets import load_dataset
        ds = load_dataset("THUDM/LongBench-v2", split="train",
                          revision=args.dataset_revision)
        rows = list(ds)
    if args.length:
        rows = [r for r in rows if r["length"] == args.length]
    if args.difficulty:
        rows = [r for r in rows if r["difficulty"] == args.difficulty]
    if args.limit:
        rows = rows[:args.limit]
    return rows


def done_ids(path: Path):
    """Ids already evaluated, so a rerun resumes instead of repeating."""
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if "_id" in r:
                out.add(r["_id"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--model_revision", default=None)
    p.add_argument("--dataset_revision", default=None)
    p.add_argument("--data_file", default=None, help="local JSONL instead of the HF dataset")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--max_len", type=int, default=32000)

    g = p.add_mutually_exclusive_group()
    g.add_argument("--budget", default="none", help="tokens per KV head per layer, or 'none'")
    g.add_argument("--ratio", type=float, default=None, help="B = ceil(prompt_len / ratio)")

    p.add_argument("--policy", default="lru", choices=POLICIES)
    p.add_argument("--keep_first", type=int, default=0, help="protect the first N tokens")
    p.add_argument("--prefill_chunk", type=int, default=512)
    p.add_argument("--score_chunk", type=int, default=128, help="queries per attention block")

    p.add_argument("--mode", default="choice", choices=["choice", "generate"])
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--no_force", action="store_true",
                   help="generate mode: don't prefill 'The correct answer is (', let the model "
                        "reason freely; the answer is parsed from the text")
    p.add_argument("--closed_book", action="store_true", help="drop the document, sanity check")
    p.add_argument("--length", default=None, choices=["short", "medium", "long"])
    p.add_argument("--difficulty", default=None, choices=["easy", "hard"])
    p.add_argument("--limit", type=int, default=None)

    p.add_argument("--no_energy", action="store_true")
    p.add_argument("--energy_idle_s", type=float, default=5.0)
    p.add_argument("--warmup", type=int, default=1, help="untimed runs before measuring")
    p.add_argument("--repeat", type=int, default=1,
                   help="measure each prompt N times; energy and time become means with std")
    p.add_argument("--profile_n", type=int, default=1,
                   help="profile the first N prompts in an extra untimed run (0 = off)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(out)
    if skip:
        print(f"resuming, {len(skip)} questions already done")

    # ---- model
    tok, model, lm, weights_mb = harness.load_model(
        args.model, args.model_revision, args.dtype, args.score_chunk)
    cids = choice_ids(tok) if args.mode == "choice" else None
    if args.no_force and args.mode == "choice":
        p.error("--no_force needs --mode generate")
    force = not args.no_force
    stops = stop_token_ids(tok)

    meter = EnergyMeter(enabled=not args.no_energy, idle_seconds=args.energy_idle_s)
    if meter.enabled:
        print(f"idle GPU power: {meter.idle_w:.1f} W")

    rows = load_rows(args)
    run_info = {
        "model": args.model, "dtype": args.dtype, "max_len": args.max_len,
        "budget": args.budget, "ratio": args.ratio, "policy": args.policy,
        "keep_first": args.keep_first, "prefill_chunk": args.prefill_chunk,
        "mode": args.mode, "closed_book": args.closed_book,
        "max_new_tokens": args.max_new_tokens if args.mode == "generate" else None,
        "forced": force,
        "task": "planted" if args.data_file and "planted" in args.data_file else
                ("custom" if args.data_file else "longbench_v2"),
        "warmup": args.warmup, "repeat": args.repeat, "weights_mb": weights_mb,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "git_sha": git_sha(),
    }
    print(f"{len(rows) - len(skip)} questions to run: {run_info}")

    def prepare(row):
        prompt, truncated = build_prompt(tok, row, args.max_len, args.closed_book, force)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        n_prompt = ids.shape[1]
        if args.ratio:
            budget = max(1, math.ceil(n_prompt / args.ratio))
        elif args.budget != "none":
            budget = int(args.budget)
        else:
            budget = None
        cfg = LRUConfig(budget=budget, keep_first=args.keep_first, policy=args.policy)
        return ids, truncated, budget, cfg

    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, prefill_chunk=args.prefill_chunk,
                      stop_ids=stops, forced_prefix=None, choice_token_ids=cids)
    todo = [r for r in rows if r["_id"] not in skip]
    if todo:
        ids0, _, _, cfg0 = prepare(todo[0])
        harness.warmup(lm, ids0, cfg0, args.warmup, **gen_kwargs)
        for k, row in enumerate(todo[:args.profile_n]):
            ids_p, _, _, cfg_p = prepare(row)
            stem = out.with_suffix("") if k == 0 else Path(f"{out.with_suffix('')}.p{k}")
            harness.profile(lm, ids_p, cfg_p, stem, **gen_kwargs)

    n_done = n_right = 0
    with open(out, "a") as f:
        for row in todo:
            ids, truncated, budget, cfg = prepare(row)
            n_prompt = ids.shape[1]

            t0 = time.perf_counter()
            try:
                runs = harness.measure(lm, ids, cfg, meter, repeat=args.repeat, **gen_kwargs)
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                f.write(json.dumps({"_id": row["_id"], "error": f"OOM: {e}"}) + "\n")
                f.flush()
                print(f"  {row['_id']}: OOM, skipped")
                continue

            text, logits = runs[0]["text"], runs[0]["logits"]
            pred = parse_answer(text, force)
            correct = int(pred == row["answer"].strip().upper())
            n_done += 1
            n_right += correct
            fields = harness.row_fields(runs)

            f.write(json.dumps({
                "_id": row["_id"],
                "domain": row.get("domain"), "difficulty": row.get("difficulty"),
                "length": row.get("length"),
                # planted facts only: needle depth and haystack size
                "depth": row.get("depth"), "target_len": row.get("target_len"),
                "pred": pred, "gold": row["answer"], "correct": correct,
                "choice_logits": logits,
                "output": text if args.mode == "generate" else None,
                "truncated": truncated, "budget": budget,
                **fields,
                "total_s": time.perf_counter() - t0,
                "run": run_info,
            }) + "\n")
            f.flush()
            e = fields["energy_total_j"] or 0
            print(f"  {n_done}/{len(todo)} acc={n_right / n_done:.3f} "
                  f"tok={n_prompt} B={budget} J={e:.0f}")

    print(f"\ndone: {n_right}/{n_done} correct -> {out}")


if __name__ == "__main__":
    main()
