#!/usr/bin/env python3
"""
Evaluate Scissorhands KV-cache compression on LongBench v2 (THUDM/LongBench-v2, 503 MCQs).

Follows the official LongBench v2 protocol (github.com/THUDM/LongBench, pred.py):
  * 0-shot prompt template, middle truncation of the prompt to --max_len tokens
  * greedy decoding, answer extracted from "The correct answer is (X)"
  * accuracy reported overall / easy / hard / short / medium / long

Examples
  # full KV cache baseline
  uv run python eval_longbench_v2.py --budget none --out results/full.jsonl
  # fixed budget of 2048 tokens per head per layer
  uv run python eval_longbench_v2.py --budget 2048 --out results/b2048.jsonl
  # paper-style compression ratio: B = ceil(prompt_len / 4) per example
  uv run python eval_longbench_v2.py --ratio 4 --out results/r4.jsonl
  # only the questions whose whole document fits in --max_len
  uv run python eval_longbench_v2.py --ratio 4 --only_untruncated --mode choice --out results/r4_whole.jsonl
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from scissorhands.cache import POLICIES, ScissorhandsConfig
from scissorhands.energy import EnergyMeter
from scissorhands.model import ScissorhandsLM

TEMPLATE_0SHOT = (
    "Please read the following text and answer the question below.\n\n"
    "<text>\n$DOC$\n</text>\n\n"
    "What is the correct answer to this question: $Q$\n"
    "Choices:\n(A) $C_A$\n(B) $C_B$\n(C) $C_C$\n(D) $C_D$\n\n"
    'Format your response as follows: "The correct answer is (insert answer here)".'
)
# --question_first: the question and options also come before the document, so the cache is filled with the
# question in view (question-agnostic eviction can't know which fact matters otherwise). They are repeated
# after it, so the answer is still asked for right after the question, as in the default template.
TEMPLATE_QFIRST = (
    "Read the question below, then the text, and answer the question.\n\n"
    "Question: $Q$\n"
    "Choices:\n(A) $C_A$\n(B) $C_B$\n(C) $C_C$\n(D) $C_D$\n\n"
    "<text>\n$DOC$\n</text>\n\n"
    "What is the correct answer to this question: $Q$\n"
    "Choices:\n(A) $C_A$\n(B) $C_B$\n(C) $C_C$\n(D) $C_D$\n\n"
    'Format your response as follows: "The correct answer is (insert answer here)".'
)


# make_planted.py's extra fields, copied into each row so analyze.py can break results down by them
PLANTED_FIELDS = ("depth", "target_len", "needle_token_pos")


def build_prompt(ex, question_first=False):
    return ((TEMPLATE_QFIRST if question_first else TEMPLATE_0SHOT).replace("$DOC$", ex["context"].strip())
            .replace("$Q$", ex["question"].strip())
            .replace("$C_A$", ex["choice_A"].strip()).replace("$C_B$", ex["choice_B"].strip())
            .replace("$C_C$", ex["choice_C"].strip()).replace("$C_D$", ex["choice_D"].strip()))


def needle_positions(tok, ex, ids, truncated, question_first=False):
    """Token positions of a planted needle's answer code in `ids`, or None (not planted, truncated, or the
    tokenizer can't map characters to tokens). Inside the document the code appears only in the needle
    (make_planted.py checks), so its first occurrence after "<text>" is the needle's."""
    if ex.get("needle_token_pos") is None or truncated or not tok.chat_template:
        return None
    try:
        code = ex["choice_" + ex["answer"]].strip()
        text = tok.apply_chat_template([{"role": "user", "content": build_prompt(ex, question_first)}],
                                       add_generation_prompt=True, tokenize=False)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if list(enc["input_ids"]) != ids[0].tolist():
            return None
        # Only inside the document: with no document (closed book) the options' copy of the code, which
        # every pass sees, would otherwise be reported as the needle.
        c = text.find(code, text.find("<text>"), text.rfind("</text>"))
        pos =[i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < c + len(code) and e > c]
        return pos if c >= 0 and pos else None
    except (NotImplementedError, KeyError, TypeError, ValueError):
        return None


def question_positions(tok, ex, ids):
    """Token positions of the question sentence before the document in a --question_first prompt (the
    choices and the copy after the document are not included). Raises ValueError if they can't be found,
    since a run that silently protected nothing would look like a working one."""
    prompt = build_prompt(ex, question_first=True)
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                   tokenize=False) if tok.chat_template else prompt
    q = ex["question"].strip()
    c = text.find(q)  # the first copy, which comes before "<text>"
    if not q or c < 0 or c > text.find("<text>"):
        raise ValueError(f"{ex['_id']}: question not found before the document")
    # Tokenized as encode() does: without a chat template it adds special tokens (e.g. BOS), which shift
    # every position; their (0, 0) offsets never overlap the question.
    enc = tok(text, add_special_tokens=not tok.chat_template, return_offsets_mapping=True)
    pos = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < c + len(q) and e > c]
    # The prompt may have been middle-truncated after this, which leaves its start as it was.
    if not pos or list(enc["input_ids"][:pos[-1] + 1]) != ids[0, :pos[-1] + 1].tolist():
        raise ValueError(f"{ex['_id']}: question tokens don't match the encoded prompt")
    return pos


def extract_answer(response: str):
    """The last "The correct answer is (X)": a thinking model (Qwen3) may try answers while it reasons
    before stating its final one. Models that answer once give the same letter either way."""
    response = response.replace("*", "")
    for pattern in (r"The correct answer is \(([A-D])\)", r"The correct answer is ([A-D])\b"):
        found = re.findall(pattern, response)
        if found:
            return found[-1]
    return None


def shuffled_choices(ex):
    """The same question with its answer options reordered, reproducibly for each question."""
    order = list("ABCD")
    random.Random(ex["_id"]).shuffle(order)  # order[i] is the original letter now shown as "ABCD"[i]
    new = {**ex, "answer": "ABCD"[order.index(ex["answer"])], "choice_order": "".join(order)}
    for shown, original in zip("ABCD", order):
        new[f"choice_{shown}"] = ex[f"choice_{original}"]
    return new


def encode(tok, prompt, max_len):
    """Official LongBench v2 middle truncation, then chat template. Returns (ids, truncated)."""
    ids = tok.encode(prompt, add_special_tokens=False)
    truncated = len(ids) > max_len
    if truncated:
        half = max_len // 2
        prompt = tok.decode(ids[:half], skip_special_tokens=True) + \
            tok.decode(ids[-half:], skip_special_tokens=True)
    if tok.chat_template:
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                      add_generation_prompt=True, return_tensors="pt")
        if not isinstance(ids, torch.Tensor):  # newer transformers may return BatchEncoding
            ids = ids["input_ids"]
        return ids, truncated
    return tok(prompt, return_tensors="pt").input_ids, truncated


def load_resume(path, run):
    """Return the ids to skip, rewriting `path` without cut-off lines or failed rows.

    Rewriting matters: appending after a line cut off by a kill would corrupt the next
    row too. Failed rows (e.g. OOM) are dropped so that they get retried. Exits without
    touching the file if its rows came from different settings (`run`), because a mixed
    file would look like a single experiment."""
    good = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not r.get("error"):
                good.append(r)
    for r in good:
        if r.get("run") != run:
            old = r.get("run")
            diff = {k: (old.get(k), run.get(k)) for k in set(old) | set(run) if old.get(k) != run.get(k)} if old else \
                "the existing rows don't record their settings"
            sys.exit(f"refusing to resume {path}: settings differ from the rows already there (old, new): {diff}. "
                     "Use a different --out.")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in good)
    os.replace(tmp, path)
    return {r["_id"] for r in good}


def git_sha():
    """The code version, with -dirty if there are uncommitted changes; None outside a git checkout."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        sha = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        # Only this folder's code and the shared uv files count: edits elsewhere in the repo, and result
        # files (not copied to the VM), don't change these results.
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--", ".", ":(exclude)results",
                                "../pyproject.toml", "../uv.lock"],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return sha + ("-dirty" if dirty else "")


def dataset_revision(ds, requested):
    """The dataset's commit: as requested, or else read from the cache path (needs no network)."""
    if requested:
        return requested
    for f in ds.cache_files:
        m = re.search(r"[\\/]([0-9a-f]{40})[\\/]", f["filename"])
        if m:
            return m.group(1)
    return None


def gpu_conditions():
    """GPU temperature and clock now: thermal throttling would change time and energy."""
    if not torch.cuda.is_available():
        return {}
    try:
        return {"gpu_temp_c": torch.cuda.temperature(), "gpu_clock_mhz": torch.cuda.clock_rate()}
    except Exception:  # needs pynvml; these two fields aren't worth losing a run over
        return {}


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_settings(a, model, ds):
    """Everything that can change a row's answer or cost. Rows with different settings can't share a file.
    --limit, --length, --difficulty and --only_untruncated only choose questions, so they aren't included."""
    keys = ("model", "dtype", "load_in_4bit", "max_len", "budget", "ratio", "history_window", "recent_window",
            "drop_frac", "layer_schedule", "prefill_chunk", "score_chunk", "policy", "mode", "max_new_tokens",
            "closed_book", "shuffle_choices", "fp32_attention")
    # Only when set: load_resume compares whole settings dicts, so a new key on every run would make
    # every existing LongBench v2 results file refuse to resume.
    data = {"data_file": os.path.basename(a.data_file), "data_sha256": file_sha256(a.data_file)} if a.data_file else {}
    if a.keep_first:
        data["keep_first"] = a.keep_first
    if a.question_first:
        data["question_first"] = True
    if a.protect_question:
        data["protect_question"] = True
    if a.normalize_scores:
        data["normalize_scores"] = True
    if a.cuda_graph:
        data["cuda_graph"] = True
    return {**{k: getattr(a, k) for k in keys}, **data,
            "model_revision": getattr(model.config, "_commit_hash", None) or a.model_revision,
            "dataset_revision": None if a.data_file else dataset_revision(ds, a.dataset_revision),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            # the CUDA allocator setting changes time and energy (fragmentation retries), not answers
            "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--model_revision", default=None, help="model commit to pin (default: latest)")
    ap.add_argument("--dataset_revision", default=None, help="LongBench v2 commit to pin (default: latest)")
    ap.add_argument("--data_file", default=None,
                    help="a .jsonl of questions in LongBench v2's format (e.g. from make_planted.py) instead of LongBench v2")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"],
                    help="T4 has no fast bf16: use float16")
    ap.add_argument("--load_in_4bit", action="store_true", help="bitsandbytes NF4 weights (e.g. 7B/8B on a T4)")
    ap.add_argument("--max_len", type=int, default=32000, help="prompt truncation length (tokens)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--budget", default="none", help="tokens per KV head per layer, or 'none' for full cache")
    g.add_argument("--ratio", type=float, default=None, help="compression ratio; B = ceil(prompt_len/ratio)")
    ap.add_argument("--history_window", type=int, default=400)
    ap.add_argument("--recent_window", type=int, default=10)
    ap.add_argument("--drop_frac", type=float, default=0.5)
    ap.add_argument("--layer_schedule", default="uniform", choices=["uniform", "linear"])
    ap.add_argument("--prefill_chunk", type=int, default=512)
    ap.add_argument("--score_chunk", type=int, default=128,
                    help="history queries scored per block during compression (memory knob)")
    ap.add_argument("--policy", default="scissorhands", choices=POLICIES,
                    help="what to evict: scissorhands, or a baseline: random, recent (keep the last B)")
    ap.add_argument("--keep_first", type=int, default=0,
                    help="never evict the first N tokens (attention sinks), under any policy")
    ap.add_argument("--normalize_scores", action="store_true",
                    help="scissorhands: rank tokens by the share of the queries that could see them which scored "
                         "them low, not the count (counts favour the newest tokens)")
    ap.add_argument("--fp32_attention", action="store_true", help="run the prefill softmax in fp32")
    ap.add_argument("--closed_book", action="store_true",
                    help="remove the document, to see what the model can answer without reading it")
    ap.add_argument("--question_first", action="store_true",
                    help="also put the question and options before the document (they stay after it too)")
    ap.add_argument("--protect_question", action="store_true",
                    help="with --question_first: never evict the question sentence before the document "
                         "(not its choices), under any policy")
    ap.add_argument("--shuffle_choices", action="store_true",
                    help="reorder each question's answer options, reproducibly")
    ap.add_argument("--only_untruncated", action="store_true",
                    help="skip questions whose prompt is over --max_len, so every document is read whole")
    ap.add_argument("--mode", default="generate", choices=["generate", "choice"],
                    help="generate: official free-form + regex. choice: force 'The correct answer is (' "
                         "and take argmax over A/B/C/D logits (1 decode step, much faster)")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--length", default=None, choices=["short", "medium", "long"], help="filter")
    ap.add_argument("--difficulty", default=None, choices=["easy", "hard"], help="filter")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N examples")
    ap.add_argument("--no_energy", action="store_true", help="disable Zeus energy measurement")
    ap.add_argument("--cuda_graph", action="store_true",
                    help="replay each decode step from a CUDA graph (scissorhands/model.py). The same algorithm "
                         "as the eager loop, but attention over the whole static buffer can round "
                         "differently, so a greedy near-tie can pick another token")
    ap.add_argument("--energy_cpu", action="store_true",
                    help="also measure CPU/DRAM via RAPL (needs root / zeusd; usually unavailable on GCE VMs)")
    ap.add_argument("--energy_idle_s", type=float, default=5.0,
                    help="seconds of idle GPU power measured at start-up (for dynamic-energy split)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.ratio is not None and a.ratio <= 0:
        ap.error("--ratio must be > 0")
    a.fixed_budget = None if (a.ratio or str(a.budget).lower() == "none") else int(a.budget)
    if a.protect_question and not a.question_first:
        ap.error("--protect_question needs --question_first: the question must come before the document")
    if a.closed_book and (a.ratio or a.fixed_budget is not None):
        ap.error("--closed_book has no document to compress: use it with the full cache")
    try:  # bad settings should stop the run here, not at the first question
        eviction_config(a, a.fixed_budget)
    except ValueError as e:
        ap.error(str(e))
    return a


def eviction_config(a, budget, protect=()):
    return ScissorhandsConfig(budget=budget, history_window=a.history_window, recent_window=a.recent_window,
                              drop_frac=a.drop_frac, layer_schedule=a.layer_schedule,
                              score_chunk=a.score_chunk, policy=a.policy, keep_first=a.keep_first,
                              protect=tuple(protect), normalize_scores=a.normalize_scores)


def main():
    a = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    rev = {"revision": a.model_revision} if a.model_revision else {}
    tok = AutoTokenizer.from_pretrained(a.model, **rev)
    kw = dict(dtype=getattr(torch, a.dtype), device_map="cuda" if torch.cuda.is_available() else "cpu", **rev)
    if a.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=getattr(torch, a.dtype))
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
    lm = ScissorhandsLM(model, tok, fp32_attention=a.fp32_attention, cuda_graph=a.cuda_graph)
    meter = EnergyMeter(enabled=not a.no_energy, measure_cpu=a.energy_cpu, idle_seconds=a.energy_idle_s)
    print(f"energy: {'Zeus on' if meter.enabled else 'off'}"
          + (f", idle GPU power {meter.idle_w:.1f} W" if meter.idle_w is not None else ""), flush=True)

    stop_ids = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            stop_ids.add(tid)
    stop_ids.discard(None)
    forced = choice_ids = None
    if a.mode == "choice":
        forced = tok.encode("The correct answer is (", add_special_tokens=False)
        choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"]

    if a.data_file:
        ds = load_dataset("json", data_files=a.data_file, split="train")
    else:
        ds = load_dataset("THUDM/LongBench-v2", split="train",
                          **({"revision": a.dataset_revision} if a.dataset_revision else {}))
    run = run_settings(a, model, ds)
    sha = git_sha()
    done = set()
    if os.path.exists(a.out):
        done = load_resume(a.out, run)
        print(f"resuming: {len(done)} examples already in {a.out}")
    if a.length:
        ds = ds.filter(lambda e: e["length"] == a.length)
    if a.difficulty:
        ds = ds.filter(lambda e: e["difficulty"] == a.difficulty)
    if a.limit:
        ds = ds.select(range(min(a.limit, len(ds))))

    skipped = 0
    with open(a.out, "a", encoding="utf-8") as fout:
        for i, ex in enumerate(ds):
            if ex["_id"] in done:
                continue
            if a.shuffle_choices:
                ex = shuffled_choices(ex)
            if a.closed_book:
                ex = {**ex, "context": ""}
            ids, truncated = encode(tok, build_prompt(ex, a.question_first), a.max_len)
            if truncated and a.only_untruncated:
                skipped += 1
                continue
            T = ids.shape[1]
            protect = question_positions(tok, ex, ids) if a.protect_question else []
            floor = eviction_config(a, None, protect).floor()
            B = math.ceil(T / a.ratio) if a.ratio else a.fixed_budget
            if B is not None and B < floor:
                # A long protected question can need more room than --budget, which was checked at start-up
                # without it. Raise B the way ratio runs always have; the row records the B it used.
                if not a.ratio:
                    print(f"{ex['_id']}: --budget {B} is below the floor {floor} for its {len(protect)} "
                          f"protected tokens; using {floor}", flush=True)
                B = floor
            cfg = eviction_config(a, B, protect)
            try:
                out_ids, choice, st = lm.generate(ids, cfg, max_new_tokens=a.max_new_tokens,
                                                  prefill_chunk=a.prefill_chunk, stop_ids=list(stop_ids),
                                                  forced_prefix=forced, choice_token_ids=choice_ids, meter=meter,
                                                  watch_positions=needle_positions(tok, ex, ids, truncated, a.question_first))
                err = None
            except torch.cuda.OutOfMemoryError:
                meter.cancel_open()
                torch.cuda.empty_cache()
                out_ids, choice, st, err = [], None, None, "OOM"
            if a.mode == "choice":
                response = None if choice is None else f"The correct answer is ({'ABCD'[choice]})"
            else:
                response = tok.decode(out_ids, skip_special_tokens=True)
            pred = extract_answer(response) if response else None
            rec = {
                "_id": ex["_id"], "domain": ex["domain"], "sub_domain": ex["sub_domain"],
                "difficulty": ex["difficulty"], "length": ex["length"],
                "answer": ex["answer"], "pred": pred, "judge": pred == ex["answer"],
                "response": response, "error": err, "budget": B, "prompt_tokens": T, "truncated": truncated,
                "hit_max_tokens": bool(st) and a.mode != "choice" and st.new_tokens >= a.max_new_tokens,
                **({"protected_tokens": len(protect)} if a.protect_question else {}),
                **({"choice_order": ex["choice_order"]} if a.shuffle_choices else {}),
                **{k: ex[k] for k in PLANTED_FIELDS if ex.get(k) is not None},
                **({k: (round(v, 3) if isinstance(v, float) else v) for k, v in vars(st).items()} if st else {}),
                **gpu_conditions(), "git_sha": sha, "run": run,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"[{i+1}/{len(ds)}] T={T} B={B} pred={pred} gold={ex['answer']} "
                  f"kv={rec.get('final_kv_mb', 0):.0f}/{rec.get('full_kv_mb', 0):.0f}MB "
                  f"prefill={rec.get('prefill_s', 0):.1f}s decode={rec.get('decode_s', 0):.1f}s"
                  + (f" energy={rec['energy_total_j']:.0f}J" if rec.get("energy_total_j") is not None else ""),
                  flush=True)
            del ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if skipped:
        print(f"skipped {skipped} questions over --max_len {a.max_len}", flush=True)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "summarize.py"), a.out])


if __name__ == "__main__":
    main()
