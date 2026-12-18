import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer
from zeus.monitor import ZeusMonitor

from common import CHUNK_SIZE, MODEL, build_llm
from longbench import CacheObserver, measure_generation

DATASET = "THUDM/LongBench-v2"
DATASET_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MAX_MODEL_LEN = 32768
MAX_NEW_TOKENS = 128
SEED = 0
PROSE = {"Academic", "Literary", "Detective", "Governmental", "Legal", "Financial"}
POSITIONS = (("early", 10), ("middle", 50), ("late", 90))
NAMES = [
    "Halvorsen", "Okonkwo", "Varga", "Thistlewood", "Marchetti", "Ilunga",
    "Brannigan", "Sørlie", "Achterberg", "Quennell",
]
THINGS = [
    "archive", "greenhouse", "observatory", "boathouse", "foundry",
    "apiary", "chapel", "granary",
]
PROMPT_TEMPLATE = (
    "Please read the following complete document carefully.\n\n"
    "<text>\n{context}\n</text>\n\n"
    "A synthetic access fact was inserted into the document. "
    "Return only the four-digit storage code for the {name} {thing}.\n"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dense", "h2o"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--h2o-budget-tokens", type=int, default=2048)
    parser.add_argument("--trial-id", default="0")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.h2o_budget_tokens < 1:
        parser.error("--h2o-budget-tokens must be positive")
    if not args.trial_id.strip():
        parser.error("--trial-id must be non-empty")
    return args


def sentence_end_near(text: str, position: int, window: int = 400) -> int:
    if position <= 0 or position >= len(text):
        return max(0, min(position, len(text)))
    low, high = max(0, position - window), min(len(text), position + window)
    endings = [
        match.end()
        for match in re.finditer(r"[.!?][\"')\]]?\s+", text[low:high])
    ]
    return low + min(endings, key=lambda ending: abs(low + ending - position)) if endings else position


def encode_prompt(tokenizer, context: str, name: str, thing: str):
    prompt = PROMPT_TEMPLATE.format(context=context, name=name, thing=thing)
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        return_tensors="pt",
    )
    if isinstance(encoded, torch.Tensor):
        token_ids = encoded[0].tolist()
    else:
        token_ids = encoded["input_ids"][0].tolist()
    return token_ids, tokenizer.decode(token_ids, skip_special_tokens=False)


def insert_fact(tokenizer, row, fact_name, depth_percent, code, name, thing):
    context = row["context"]
    context_ids = tokenizer.encode(context, add_special_tokens=False)
    target = round(depth_percent / 100 * len(context_ids))
    clipped = min(max(target, 1), max(1, len(context_ids) - 1))
    target_text = tokenizer.decode(context_ids[:clipped], skip_special_tokens=True)
    cut = sentence_end_near(context, len(target_text))
    fact = f"The storage code for the {name} {thing} is {code}."
    before, after = context[:cut], context[cut:]
    left_separator = "" if not before or before[-1].isspace() else " "
    right_separator = "" if not after or after[0].isspace() else " "
    planted_context = before + left_separator + fact + right_separator + after
    return planted_context, fact


def extract_code(response: str) -> str | None:
    codes = re.findall(r"(?<!\d)(\d{4})(?!\d)", response)
    return codes[0] if len(codes) == 1 else None


def build_prompts(tokenizer):
    dataset = load_dataset(DATASET, split="train", revision=DATASET_REVISION, streaming=True)
    documents = []
    used = set()
    for row in dataset:
        if row.get("sub_domain") not in PROSE:
            continue
        original_tokens = len(tokenizer.encode(row["context"], add_special_tokens=False))
        if not 12_000 <= original_tokens <= 30_000:
            continue
        documents.append(row)
        if len(documents) == 6:
            break
    if len(documents) != 6:
        raise RuntimeError(f"expected 6 complete prose documents, found {len(documents)}")

    prompts = []
    for document_index, row in enumerate(documents):
        for position_index, (label, depth) in enumerate(POSITIONS):
            seed = f"h2o-planted-{SEED}-{row['_id']}-{label}"
            rng = random.Random(seed)
            name = NAMES[(document_index * 3 + position_index) % len(NAMES)]
            thing = THINGS[(document_index + position_index) % len(THINGS)]
            while True:
                code = str(rng.randrange(1000, 10000))
                if code not in row["context"] and code not in used:
                    break
            used.add(code)
            planted_context, fact = insert_fact(
                tokenizer, row, label, depth, code, name, thing
            )
            token_ids, tokenized_prompt = encode_prompt(
                tokenizer, planted_context, name, thing
            )
            if len(token_ids) + MAX_NEW_TOKENS > MAX_MODEL_LEN:
                raise RuntimeError(
                    f"{row['_id']} {label} needs {len(token_ids)} input + "
                    f"{MAX_NEW_TOKENS} output tokens; excluded rather than truncated"
                )
            if fact not in tokenized_prompt:
                raise RuntimeError(f"planted fact missing from final tokenized prompt for {row['_id']} {label}")
            prompts.append({
                "prompt_id": f"{row['_id']}:{label}",
                "source_document_id": row["_id"],
                "source_domain": row.get("domain"),
                "source_sub_domain": row.get("sub_domain"),
                "original_document_tokens": len(tokenizer.encode(row["context"], add_special_tokens=False)),
                "fact_position": label,
                "fact_depth_percent": depth,
                "fact": fact,
                "expected_code": code,
                "name": name,
                "thing": thing,
                "input_tokens": len(token_ids),
                "input_token_ids": token_ids,
                "input_token_ids_sha256": hashlib.sha256(
                    bytes().join(int(token).to_bytes(4, "little", signed=True) for token in token_ids)
                ).hexdigest(),
                "tokenized_prompt": tokenized_prompt,
                "truncated": False,
                "source_context_length": len(row["context"]),
            })
    return prompts


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as input_file:
        for line in input_file:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as output_file:
        output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        output_file.flush()
    print(
        f"sample={record.get('prompt_id')} success={record.get('success')} "
        f"correct={record.get('exact_match')} latency_s={record.get('latency_seconds')}",
        flush=True,
    )


def summarize(records, mode):
    completed = [r for r in records if r.get("record_type") == "sample" and r.get("success")]
    def stats(group):
        correct = sum(r["exact_match"] for r in group)
        energy = sum(r["gpu_energy_joules"] for r in group)
        return {
            "samples": len(group),
            "correct": correct,
            "accuracy": correct / len(group) if group else None,
            "total_gpu_energy_joules": energy,
            "energy_per_correct_retrieval_joules": energy / correct if correct else None,
            "total_output_tokens": sum(r["output_tokens"] for r in group),
            "mean_output_tokens": sum(r["output_tokens"] for r in group) / len(group) if group else None,
            "mean_latency_seconds": sum(r["latency_seconds"] for r in group) / len(group) if group else None,
        }
    return {
        "record_type": "summary",
        "mode": mode,
        "overall": stats(completed),
        "by_position": {
            position: stats([r for r in completed if r["fact_position"] == position])
            for position, _ in POSITIONS
        },
        "failed_samples": sum(
            r.get("record_type") == "sample" and not r.get("success")
            for r in records
        ),
    }


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("planted-facts evaluation requires CUDA")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    config = AutoConfig.from_pretrained(MODEL, revision=MODEL_REVISION)
    prompts = build_prompts(tokenizer)
    expected_ids = [prompt["prompt_id"] for prompt in prompts]
    existing = load_jsonl(args.out)
    successful = {
        record["prompt_id"]: record
        for record in existing
        if record.get("record_type") == "sample" and record.get("success")
    }
    existing_run = next((r for r in existing if r.get("record_type") == "run"), None)
    run_record = {
        "record_type": "run",
        "mode": args.mode,
        "sample_selection": "first_6_complete_prose_documents_12k_30k",
        "prompt_ids": expected_ids,
        "prompt_hashes": {prompt["prompt_id"]: prompt["input_token_ids_sha256"] for prompt in prompts},
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "tokenizer_revision": getattr(tokenizer, "_commit_hash", None) or MODEL_REVISION,
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "gpu": torch.cuda.get_device_name(torch.cuda.current_device()),
        "max_model_len": MAX_MODEL_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": 0.0,
        "ignore_eos": False,
        "prefix_caching": False,
        "question_placement": "after_document",
        "truncation": False,
        "warmup_runs": 1,
        "seed": SEED,
        "trial_id": args.trial_id,
        "compression": None if args.mode == "dense" else {
            "scorer": "h2o",
            "budget_tokens": args.h2o_budget_tokens,
            "observation_window": 32,
            "query_batch_size": 128,
            "batch_decode_queries": True,
            "decode_eviction_interval": 32,
        },
    }
    if existing_run and any(existing_run.get(key) != run_record[key] for key in run_record):
        raise RuntimeError(f"refusing to resume {args.out}: run configuration differs")
    if not existing_run:
        with open(args.out, "w", encoding="utf-8") as output_file:
            output_file.write(json.dumps(run_record, ensure_ascii=False) + "\n")

    remaining = [prompt for prompt in prompts if prompt["prompt_id"] not in successful]
    if args.smoke_only:
        remaining = remaining[:1]
    if not remaining:
        print(json.dumps(summarize(existing, args.mode), ensure_ascii=False), flush=True)
        return

    llm = build_llm(
        h2o_budget_tokens=(
            args.h2o_budget_tokens if args.mode == "h2o" else None
        ),
        max_model_len=MAX_MODEL_LEN,
        model_revision=MODEL_REVISION,
        enable_prefix_caching=False,
        disable_log_stats=False,
        h2o_observation_window=32,
        h2o_query_batch_size=128,
        h2o_batch_decode_queries=True,
    )
    observer = CacheObserver(llm)
    monitor = ZeusMonitor(
        gpu_indices=[torch.cuda.current_device()],
        cpu_indices=[],
        sync_execution_with="torch",
    )
    try:
        llm.generate(
            [{"prompt_token_ids": remaining[0]["input_token_ids"]}],
            sampling_params=__import__("vllm").SamplingParams(
                max_tokens=1, temperature=0.0, seed=0, ignore_eos=False
            ),
            use_tqdm=False,
        )
        torch.cuda.synchronize()
        for prompt in remaining:
            try:
                request_output, latency, energy, memory = measure_generation(
                    llm,
                    prompt["input_token_ids"],
                    MAX_NEW_TOKENS,
                    monitor,
                    observer,
                    False,
                    None,
                )
                completion = request_output.outputs[0]
                extracted = extract_code(completion.text)
                record = {
                    "record_type": "sample",
                    "success": True,
                    **{key: value for key, value in prompt.items() if key not in {
                        "input_token_ids", "tokenized_prompt"
                    }},
                    "response": completion.text,
                    "extracted_code": extracted,
                    "exact_match": extracted == prompt["expected_code"],
                    "output_tokens": len(completion.token_ids),
                    "finish_reason": completion.finish_reason,
                    "latency_seconds": latency,
                    "gpu_energy_joules": energy,
                    "peak_physical_kv_blocks": memory["physical_block_pool"]["peak_used_blocks"],
                    "physical_kv_occupancy_fraction": memory["physical_block_pool"]["peak_block_pool_usage_fraction"],
                    "memory_and_cache_metrics": memory,
                }
            except Exception as exc:
                record = {
                    "record_type": "sample",
                    "success": False,
                    "prompt_id": prompt["prompt_id"],
                    "source_document_id": prompt["source_document_id"],
                    "fact_position": prompt["fact_position"],
                    "expected_code": prompt["expected_code"],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            append_jsonl(path=args.out, record=record)
            if not record["success"]:
                raise RuntimeError(record["error"])
        all_records = load_jsonl(args.out)
        summary = summarize(all_records, args.mode)
        with open(args.out, "a", encoding="utf-8") as output_file:
            output_file.write(json.dumps(summary, ensure_ascii=False) + "\n")
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    finally:
        observer.restore()


if __name__ == "__main__":
    main()
