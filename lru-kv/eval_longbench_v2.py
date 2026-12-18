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
from typing import NamedTuple, Optional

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

# Same content with the question and choices BEFORE the document, so the model
# reads the document knowing what to look for (the order teammates found best).
TEMPLATE_QFIRST = """Please read the question below, then the text that follows, and answer the question.

What is the correct answer to this question: {question}
Choices:
(A) {A}
(B) {B}
(C) {C}
(D) {D}

<text>
{context}
</text>

Format your response as follows: "The correct answer is (insert answer here)"."""

FORCED = "The correct answer is ("


class Prepared(NamedTuple):
    """One prompt, tokenized, with its cache budget."""
    ids: torch.Tensor            # (1, n) prompt token ids
    truncated: bool              # the document was cut to fit max_len
    budget: Optional[int]        # KV budget for this prompt (None = full cache)
    qlen: Optional[int]          # tokens after the document (question scoring), or None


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


def build_prompt(tok, row, max_len: int, closed_book: bool, force: bool = True,
                 question_first: bool = False):
    context = "" if closed_book else row["context"]
    budget = max_len - 400                      # leave room for question and choices
    context, truncated = middle_truncate(tok, context, budget)
    template = TEMPLATE_QFIRST if question_first else TEMPLATE
    body = template.format(context=context, question=row["question"],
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
        rows = [json.loads(l) for l in Path(args.data_file).read_text(encoding="utf-8").splitlines() if l.strip()]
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
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if "_id" in r and not r.get("error"):     # error rows (OOM) are tried again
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
                   help="profile the first batch in an extra untimed run (0 = off)")
    p.add_argument("--profile_sizes", action="store_true",
                   help="planted facts: profile the first prompt of every haystack size")
    p.add_argument("--question_first", action="store_true",
                   help="put the question and choices before the document")
    p.add_argument("--batch_size", type=int, default=1, help="most prompts decoded together")
    p.add_argument("--batch_tokens", type=int, default=80000,
                   help="most padded prompt tokens in one batch (limits memory on long haystacks)")
    p.add_argument("--cuda_graph", action="store_true",
                   help="decode from a captured CUDA graph on a fixed-size cache "
                        "(single prompts, policy lru or recent)")
    p.add_argument("--attn_fp32", action="store_true",
                   help="attention matmuls in fp32 (the old path); default is the model dtype")
    p.add_argument("--pool", type=int, default=0,
                   help="span pooling: max-pool LRU scores over this many neighbouring tokens (odd; 0 = off)")
    p.add_argument("--question_share", type=float, default=0.0,
                   help="question-aware scoring: share of the budget kept for the tokens the "
                        "question attends to most, at each prefill eviction (0 = off)")
    p.add_argument("--evict_slack", type=int, default=0,
                   help="batched eviction: let the cache grow this many tokens past the budget, "
                        "then cut it back at once (0 = evict whenever over budget)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(out)
    if skip:
        print(f"resuming, {len(skip)} questions already done")

    # ---- model
    tok, model, lm, weights_mb = harness.load_model(
        args.model, args.model_revision, args.dtype, args.score_chunk,
        attn_fp32=args.attn_fp32, cuda_graph=args.cuda_graph)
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
        "attn_precision": "fp32" if args.attn_fp32 else args.dtype,
        "tracks_use": args.policy == "lru" and bool(args.ratio or args.budget != "none"),
        "question_first": args.question_first, "evict_slack": args.evict_slack,
        "cuda_graph": args.cuda_graph,
        "pool": args.pool, "question_share": args.question_share,
        "batch_size": args.batch_size, "batch_tokens": args.batch_tokens,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "git_sha": git_sha(),
    }
    print(f"{len(rows) - len(skip)} questions to run: {run_info}")

    def prepare(row):
        prompt, truncated = build_prompt(tok, row, args.max_len, args.closed_book, force,
                                         question_first=args.question_first)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        n_prompt = ids.shape[1]
        # question length: every token after the document (question, choices, answer prompt)
        qlen = None
        if args.question_share > 0 and not args.question_first and "</text>" in prompt:
            tail = prompt[prompt.rfind("</text>") + len("</text>"):]
            qlen = len(tok(tail, add_special_tokens=False).input_ids)
        if args.ratio:
            budget = max(1, math.ceil(n_prompt / args.ratio))
        elif args.budget != "none":
            budget = int(args.budget)
        else:
            budget = None
        return Prepared(ids, truncated, budget, qlen)

    def cfg_for(budgets, qlens=None):
        """One shared budget, or one per row when a ratio gives each prompt its own."""
        if all(bud is None for bud in budgets):
            bud = None
        elif len(set(budgets)) == 1:
            bud = budgets[0]
        else:
            bud = list(budgets)
        ql = None
        if qlens and all(q is not None for q in qlens):
            ql = qlens[0] if len(set(qlens)) == 1 else list(qlens)
        return LRUConfig(budget=bud, keep_first=args.keep_first, policy=args.policy,
                         evict_slack=args.evict_slack, pool=args.pool,
                         question_share=args.question_share if ql else 0.0, question_len=ql)

    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, prefill_chunk=args.prefill_chunk,
                      stop_ids=stops, forced_prefix=None, choice_token_ids=cids)
    todo = [r for r in rows if r["_id"] not in skip]
    prepared = {r["_id"]: prepare(r) for r in todo}
    plen = lambda r: prepared[r["_id"]].ids.shape[1]

    # Batches: prompts of similar length together (sorted by length), at most
    # --batch_size rows and --batch_tokens padded tokens, so long haystacks get
    # small batches and short ones big batches.
    batches, cur = [], []
    for r in sorted(todo, key=plen):
        longest = max([plen(x) for x in cur] + [plen(r)])
        if cur and (len(cur) >= args.batch_size or longest * (len(cur) + 1) > args.batch_tokens):
            batches.append(cur)
            cur = []
        cur.append(r)
    if cur:
        batches.append(cur)
    if args.batch_size > 1:
        print(f"{len(batches)} batches, sizes {[len(b) for b in batches]}")

    def batch_args(batch):
        prep = [prepared[r["_id"]] for r in batch]
        ids = [p.ids for p in prep]
        cfg = cfg_for([p.budget for p in prep], [p.qlen for p in prep])
        return (ids if len(ids) > 1 else ids[0]), cfg

    if todo:
        ids0, cfg0 = batch_args(batches[0])
        harness.warmup(lm, ids0, cfg0, args.warmup, **gen_kwargs)
        if args.profile_n and args.profile_sizes and todo[0].get("target_len") is not None:
            # one prompt (or batch) per haystack size: attention's share grows with length
            firsts = {}
            for b in batches:
                firsts.setdefault(b[0]["target_len"], b)
            for L, b in sorted(firsts.items()):
                ids_p, cfg_p = batch_args(b)
                harness.profile(lm, ids_p, cfg_p, Path(f"{out.with_suffix('')}.{L // 1000}k"),
                                **gen_kwargs)
        elif args.profile_n:
            harness.profile(lm, ids0, cfg0, out.with_suffix(""), **gen_kwargs)

    n_done = n_right = 0

    def run_batch(batch, f):
        """Measure one batch; on out-of-memory, split it in half and try again."""
        nonlocal n_done, n_right
        ids, cfg = batch_args(batch)
        t0 = time.perf_counter()
        try:
            if len(batch) == 1:
                runs = harness.measure(lm, ids, cfg, meter, repeat=args.repeat, **gen_kwargs)
                fields = [harness.row_fields(runs)]
                texts, logits = [runs[0]["text"]], [runs[0]["logits"]]
            else:
                runs = harness.measure_batch(lm, ids, cfg, meter, repeat=args.repeat, **gen_kwargs)
                fields = [harness.batch_row_fields(runs, j) for j in range(len(batch))]
                texts = runs[0]["texts"]
                logits = runs[0]["logits"] or [None] * len(batch)
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            if meter.enabled:                        # close any window the failed run opened
                meter._open.clear()
                meter.pop_samples()
            if len(batch) > 1:
                half = len(batch) // 2
                print(f"  OOM at batch {len(batch)}, splitting into {half} + {len(batch) - half}")
                run_batch(batch[:half], f)
                run_batch(batch[half:], f)
                return
            r = batch[0]
            f.write(json.dumps({"_id": r["_id"], "error": f"OOM: {e}"}) + "\n")
            f.flush()
            print(f"  {r['_id']}: OOM, skipped")
            return
        took = time.perf_counter() - t0
        for j, r in enumerate(batch):
            pred = parse_answer(texts[j], force)
            correct = int(pred == r["answer"].strip().upper())
            n_done += 1
            n_right += correct
            truncated, budget = prepared[r["_id"]].truncated, prepared[r["_id"]].budget
            f.write(json.dumps({
                "_id": r["_id"],
                "domain": r.get("domain"), "difficulty": r.get("difficulty"),
                "length": r.get("length"),
                # planted facts only: needle depth and haystack size
                "depth": r.get("depth"), "target_len": r.get("target_len"),
                "pred": pred, "gold": r["answer"], "correct": correct,
                "choice_logits": logits[j],
                "output": texts[j] if args.mode == "generate" else None,
                "truncated": truncated, "budget": budget,
                **fields[j],
                "total_s": took / len(batch),
                "run": run_info,
            }) + "\n")
        f.flush()
        e = sum(fl["energy_total_j"] or 0 for fl in fields)
        print(f"  {n_done}/{len(todo)} acc={n_right / n_done:.3f} batch={len(batch)} "
              f"tok={plen(batch[-1])} J/row={e / len(batch):.0f} ({took:.0f} s)")

    with open(out, "a") as f:
        for batch in batches:
            run_batch(batch, f)

    print(f"\ndone: {n_right}/{n_done} correct -> {out}")


if __name__ == "__main__":
    main()
