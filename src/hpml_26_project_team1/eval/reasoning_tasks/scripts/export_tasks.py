#!/usr/bin/env python3
"""Write the tasks this harness shares with scissorhands-kv as data/{task}/test.jsonl.

    gsm8k          GSM8K test (1,319): question, and the number after "####" as the answer
    longbench_v2   LongBench v2 (503 four-option questions over long documents)
    planted        scissorhands-kv's planted-fact set (made by its make_planted.py; 120 questions)

The long-document tasks use LongBench v2's 0-shot template, with its answer line replaced by this
harness's convention (the letter in \\boxed{}, which Utils/parser.extract_answer reads and
Utils/grader.check_is_correct compares). As in LongBench v2's official pred.py, a prompt longer than
--max_prompt_tokens keeps its first and last halves; prompts are truncated here, once, so every
model and method sees the same text (Qwen3 models share one tokenizer).

usage (from eval/reasoning_tasks):
    python scripts/export_tasks.py --tasks gsm8k,longbench_v2,planted \\
        --planted ../../../../scissorhands-kv/data/planted_qwen3.jsonl
"""
import argparse
import json
import os

HARNESS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEMPLATE = (
    "Please read the following text and answer the question below.\n\n"
    "<text>\n{doc}\n</text>\n\n"
    "What is the correct answer to this question: {question}\n"
    "Choices:\n(A) {A}\n(B) {B}\n(C) {C}\n(D) {D}\n\n"
    "Put the letter of the correct answer (A, B, C or D) within \\boxed{{}}."
)


def long_doc_prompt(ex):
    return TEMPLATE.format(doc=ex["context"].strip(), question=ex["question"].strip(),
                           **{c: ex[f"choice_{c}"].strip() for c in "ABCD"})


def truncate_middle(tok, text, max_tokens):
    """(text, truncated): the first and last max_tokens // 2 tokens if text is longer than max_tokens."""
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text, False
    half = max_tokens // 2
    return tok.decode(ids[:half], skip_special_tokens=True) + tok.decode(ids[-half:], skip_special_tokens=True), True


def long_doc_rows(examples, tok, max_tokens):
    rows = []
    for i, ex in enumerate(examples):
        prompt, truncated = truncate_middle(tok, long_doc_prompt(ex), max_tokens)
        row = {"idx": i, "id": ex["_id"], "question": prompt, "answer": ex["answer"],
               "truncated": truncated}
        for k in ("domain", "sub_domain", "difficulty", "length", "depth", "target_len"):
            if ex.get(k) is not None:
                row[k] = ex[k]
        if ex.get("needle_token_pos") is not None and not truncated:
            # planted: the answer's text (the fact's code), which eval_hf.py finds in the prompt's
            # document to measure whether eviction kept it (needle_seen)
            row["needle_code"] = ex["choice_" + ex["answer"]].strip()
        rows.append(row)
    return rows


def gsm8k_rows(examples):
    return [{"idx": i, "question": ex["question"].strip(),
             "answer": ex["answer"].split("####")[-1].strip().replace(",", "")}
            for i, ex in enumerate(examples)]


def write(task, rows, data_dir):
    path = os.path.join(data_dir, task, "test.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{task}: {len(rows)} rows -> {path}"
          + (f" ({sum(r.get('truncated', False) for r in rows)} truncated)" if rows and "truncated" in rows[0] else ""))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="gsm8k,longbench_v2,planted")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B", help="for --max_prompt_tokens truncation")
    ap.add_argument("--max_prompt_tokens", type=int, default=32000)
    ap.add_argument("--planted", default=os.path.join(HARNESS_DIR, "..", "..", "..", "..", "scissorhands-kv",
                                                      "data", "planted_qwen3.jsonl"),
                    help="make_planted.py's output")
    ap.add_argument("--longbench_revision", default=None)
    ap.add_argument("--data_dir", default=os.path.join(HARNESS_DIR, "data"))
    a = ap.parse_args(argv)
    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    unknown = set(tasks) - {"gsm8k", "longbench_v2", "planted"}
    if unknown:
        ap.error(f"unknown tasks {sorted(unknown)}")

    from datasets import load_dataset
    tok = None
    if {"longbench_v2", "planted"} & set(tasks):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    if "gsm8k" in tasks:
        write("gsm8k", gsm8k_rows(load_dataset("openai/gsm8k", "main", split="test")), a.data_dir)
    if "longbench_v2" in tasks:
        ds = load_dataset("THUDM/LongBench-v2", split="train",
                          **({"revision": a.longbench_revision} if a.longbench_revision else {}))
        write("longbench_v2", long_doc_rows(ds, tok, a.max_prompt_tokens), a.data_dir)
    if "planted" in tasks:
        with open(a.planted, encoding="utf-8") as f:
            planted = [json.loads(line) for line in f if line.strip()]
        write("planted", long_doc_rows(planted, tok, a.max_prompt_tokens), a.data_dir)


if __name__ == "__main__":
    main()
