from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
import random
import subprocess
import time
from typing import Any, Callable, Iterable

SCHEMA_VERSION = "h2o-eval-v1"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


@dataclass(frozen=True)
class Sample:
    dataset: str
    dataset_revision: str
    sample_id: str
    prompt: str
    prompt_variant: str
    reference_answer: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreparedSample:
    sample: Sample
    token_ids: list[int]
    tokenized_prompt: str
    prompt_hash: str


@dataclass(frozen=True)
class Score:
    extracted_answer: str | None
    correct: bool | None
    parse_error: str | None = None


def git_sha() -> str | None:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def hash_token_ids(token_ids: Iterable[int]) -> str:
    payload = json.dumps(list(token_ids), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def apply_chat_template(tokenizer, prompt: str) -> tuple[list[int], str]:
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        return_tensors="pt",
    )
    if hasattr(encoded, "tolist"):
        token_ids = encoded[0].tolist()
    elif isinstance(encoded, dict):
        token_ids = encoded["input_ids"][0].tolist()
    else:
        token_ids = list(encoded)
    return token_ids, tokenizer.decode(token_ids, skip_special_tokens=False)


def prepare_sample(tokenizer, sample: Sample) -> PreparedSample:
    token_ids, tokenized_prompt = apply_chat_template(tokenizer, sample.prompt)
    return PreparedSample(
        sample=sample,
        token_ids=token_ids,
        tokenized_prompt=tokenized_prompt,
        prompt_hash=hash_token_ids(token_ids),
    )


def eligibility_record(
    prepared: PreparedSample,
    max_model_len: int,
    max_new_tokens: int,
) -> dict[str, Any] | None:
    required = len(prepared.token_ids) + max_new_tokens
    if required <= max_model_len:
        return None
    sample = prepared.sample
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "sample",
        "status": "excluded",
        "dataset": sample.dataset,
        "dataset_revision": sample.dataset_revision,
        "sample_id": sample.sample_id,
        "prompt_variant": sample.prompt_variant,
        "prompt_hash": prepared.prompt_hash,
        "input_tokens": len(prepared.token_ids),
        "completion_cap": max_new_tokens,
        "required_context_tokens": required,
        "max_model_len": max_model_len,
        "errors": [{
            "type": "context_length",
            "message": (
                f"requires {required} tokens including the output reserve; "
                f"max context is {max_model_len}; prompt was not truncated"
            ),
        }],
    }


def stable_sample_order(rows: Iterable[dict[str, Any]], id_key: str, seed: int) -> list[dict[str, Any]]:
    def sort_key(row: dict[str, Any]) -> tuple[str, str]:
        sample_id = str(row[id_key])
        salted = hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()
        return salted, sample_id
    return sorted(rows, key=sort_key)


def shuffle_stable(values: list[Any], sample_id: str, seed: int) -> list[Any]:
    shuffled = list(values)
    random.Random(f"{seed}:{sample_id}").shuffle(shuffled)
    return shuffled


def inference_config(args, model_revision: str, gpu: str | None) -> dict[str, Any]:
    compression = None
    if args.mode == "h2o":
        compression = {
            "scorer": "h2o",
            "budget_tokens": args.h2o_budget_tokens,
            "observation_window": args.h2o_observation_window,
            "query_batch_size": args.h2o_query_batch_size,
            "batch_decode_queries": True,
            "decode_eviction_interval": 32,
        }
    return {
        "model": MODEL,
        "model_revision": model_revision,
        "dtype": "bfloat16",
        "attention_backend": "FLASH_ATTN",
        "seed": args.seed,
        "temperature": 0.0,
        "natural_eos": True,
        "max_model_len": args.max_model_len,
        "max_new_tokens": args.max_new_tokens,
        "max_num_seqs": 1,
        "page_group_size": 4 if args.mode == "h2o" else 4,
        "prefix_caching": False,
        "gpu": gpu,
        "compression": compression,
    }


def run_record(args, dataset: str, revision: str, prepared: list[PreparedSample],
               gpu: str | None) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "run",
        "dataset": dataset,
        "dataset_revision": revision,
        "mode": args.mode,
        "dry_run": args.dry_run,
        "seed": args.seed,
        "limit": args.limit,
        "prompt_order": args.prompt_order,
        "git_sha": git_sha(),
        "inference_config": inference_config(args, args.model_revision, gpu),
        "sample_manifest": prepared_manifest(prepared),
    }


def dry_run_record(prepared: PreparedSample, args) -> dict[str, Any]:
    sample = prepared.sample
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "sample",
        "status": "dry-run-eligible",
        "dataset": sample.dataset,
        "dataset_revision": sample.dataset_revision,
        "sample_id": sample.sample_id,
        "prompt_variant": sample.prompt_variant,
        "prompt_hash": prepared.prompt_hash,
        "input_tokens": len(prepared.token_ids),
        "completion_cap": args.max_new_tokens,
        "required_context_tokens": len(prepared.token_ids) + args.max_new_tokens,
        "reference_answer": sample.reference_answer,
        "metadata": sample.metadata,
        "errors": [],
    }


def failure_record(prepared: PreparedSample, error: BaseException, args) -> dict[str, Any]:
    sample = prepared.sample
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "sample",
        "status": "failed",
        "dataset": sample.dataset,
        "dataset_revision": sample.dataset_revision,
        "sample_id": sample.sample_id,
        "prompt_variant": sample.prompt_variant,
        "prompt_hash": prepared.prompt_hash,
        "input_tokens": len(prepared.token_ids),
        "completion_cap": args.max_new_tokens,
        "reference_answer": sample.reference_answer,
        "errors": [{"type": type(error).__name__, "message": str(error)}],
    }


def completion_record(
    prepared: PreparedSample,
    args,
    response: str,
    output_tokens: int,
    finish_reason: str | None,
    score: Score,
    latency: float,
    energy: float | None,
    memory: dict[str, Any],
    phase: dict[str, Any],
    gpu: str,
) -> dict[str, Any]:
    sample = prepared.sample
    capped = finish_reason == "length" or output_tokens >= args.max_new_tokens
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "sample",
        "status": "output-capped" if capped else "completed",
        "dataset": sample.dataset,
        "dataset_revision": sample.dataset_revision,
        "sample_id": sample.sample_id,
        "prompt_variant": sample.prompt_variant,
        "prompt_hash": prepared.prompt_hash,
        "input_tokens": len(prepared.token_ids),
        "model": MODEL,
        "model_revision": args.model_revision,
        "gpu": gpu,
        "mode": args.mode,
        "seed": args.seed,
        "inference_config": inference_config(args, args.model_revision, gpu),
        "output_tokens": output_tokens,
        "response": response,
        "extracted_answer": score.extracted_answer,
        "reference_answer": sample.reference_answer,
        "correct": score.correct,
        "finish_reason": finish_reason,
        "completion_cap": args.max_new_tokens,
        "hit_output_token_limit": capped,
        "errors": ([] if score.parse_error is None else [{
            "type": "answer_parse", "message": score.parse_error,
        }]),
        "latency_seconds": latency,
        "gpu_energy_joules": energy,
        "timing": phase,
        "memory_and_cache_metrics": memory,
        "metadata": sample.metadata,
    }


def prepared_manifest(prepared: list[PreparedSample]) -> list[dict[str, Any]]:
    return [
        {
            "sample_id": item.sample.sample_id,
            "prompt_variant": item.sample.prompt_variant,
            "prompt_hash": item.prompt_hash,
            "input_tokens": len(item.token_ids),
        }
        for item in prepared
    ]


def manifest_mismatches(
    left: Iterable[dict[str, Any]],
    right: Iterable[dict[str, Any]],
) -> list[str]:
    left_map = {
        (record["sample_id"], record["prompt_variant"]): record
        for record in left
    }
    right_map = {
        (record["sample_id"], record["prompt_variant"]): record
        for record in right
    }
    keys = sorted(set(left_map) | set(right_map))
    mismatches = []
    for key in keys:
        if key not in left_map or key not in right_map:
            mismatches.append(f"{key[0]}:{key[1]}")
            continue
        left_sample = left_map[key]
        right_sample = right_map[key]
        if (left_sample.get("prompt_hash"), left_sample.get("input_tokens")) != (
            right_sample.get("prompt_hash"), right_sample.get("input_tokens")
        ):
            mismatches.append(f"{key[0]}:{key[1]}")
    return mismatches


def run_manifest(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    run = next(
        (record for record in records if record.get("record_type") == "run"),
        None,
    )
    if run is None or not isinstance(run.get("sample_manifest"), list):
        raise RuntimeError("peer JSONL has no run sample_manifest")
    return run["sample_manifest"]


def write_jsonl(path: str, records: Iterable[dict[str, Any]]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as input_file:
        return [json.loads(line) for line in input_file if line.strip()]


def summary_record(records: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    completed = [
        record for record in records
        if record.get("status") in {"completed", "output-capped"}
    ]
    correct = sum(record.get("correct") is True for record in completed)
    energy_values = [
        record["gpu_energy_joules"] for record in completed
        if record.get("gpu_energy_joules") is not None
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "summary",
        "mode": mode,
        "selected_samples": len(completed),
        "completed_samples": sum(r["status"] == "completed" for r in completed),
        "output_capped_samples": sum(r["status"] == "output-capped" for r in completed),
        "excluded_samples": sum(r.get("status") == "excluded" for r in records),
        "failed_samples": sum(r.get("status") == "failed" for r in records),
        "correct_answers": correct,
        "accuracy": correct / len(completed) if completed else None,
        "total_gpu_energy_joules": sum(energy_values) if energy_values else None,
        "energy_per_correct_joules": (
            sum(energy_values) / correct if correct and len(energy_values) == len(completed)
            else None
        ),
    }
