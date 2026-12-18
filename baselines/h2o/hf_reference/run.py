import argparse
from contextlib import contextmanager, nullcontext
from itertools import islice
import json
import os
import re
import time

import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from zeus.monitor import ZeusMonitor

from h2o_cache import generate_greedy

DEFAULT_MODEL = "Qwen/Qwen3-4B"
DEFAULT_MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
DATASET = "THUDM/LongBench-v2"
DEFAULT_DATASET_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
PROMPT_TEMPLATE = (
    "Please read the following text and answer the question below.\n\n"
    "<text>\n{context}\n</text>\n\n"
    "What is the correct answer to this question: {question}\n"
    "Choices:\n(A) {choice_A}\n(B) {choice_B}\n"
    "(C) {choice_C}\n(D) {choice_D}\n\n"
    'Format your response as follows: "The correct answer is (insert answer here)".'
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("full", "h2o"), required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--dataset-revision", default=DEFAULT_DATASET_REVISION)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--sample-id")
    parser.add_argument("--length", choices=("short", "medium", "long"))
    parser.add_argument("--max-input-tokens", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--prefill-chunk-size", type=int, default=64)
    parser.add_argument("--hh-size", type=int, default=1024)
    parser.add_argument("--recent-size", type=int, default=256)
    parser.add_argument("--zeus", action="store_true", help="measure GPU energy with Zeus")
    parser.add_argument("--profile", action="store_true", help="export a torch.profiler Chrome trace")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def build_prompt(sample):
    return PROMPT_TEMPLATE.format(
        context=sample["context"].strip(),
        question=sample["question"].strip(),
        choice_A=sample["choice_A"].strip(),
        choice_B=sample["choice_B"].strip(),
        choice_C=sample["choice_C"].strip(),
        choice_D=sample["choice_D"].strip(),
    )


def encode_prompt(tokenizer, prompt, max_input_tokens):
    raw_ids = tokenizer.encode(prompt, add_special_tokens=False)
    original_tokens = len(raw_ids)
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    raw_limit = max_input_tokens - special_tokens
    if raw_limit < 2:
        raise ValueError("max_input_tokens is too small for this tokenizer")

    truncated = original_tokens > raw_limit
    while True:
        if len(raw_ids) > raw_limit:
            truncated = True
            left = raw_limit // 2
            right = raw_limit - left
            raw_ids = raw_ids[:left] + raw_ids[-right:]
            prompt = tokenizer.decode(raw_ids, skip_special_tokens=True)

        inputs = tokenizer(prompt, return_tensors="pt")
        if inputs["input_ids"].shape[1] <= max_input_tokens:
            return inputs["input_ids"], truncated, original_tokens

        truncated = True
        raw_limit -= 8
        if raw_limit < 2:
            raise RuntimeError("could not fit tokenized prompt within max_input_tokens")
        raw_ids = tokenizer.encode(prompt, add_special_tokens=False)


def load_model(args):
    revision = {"revision": args.model_revision} if args.model_revision else {}
    config = AutoConfig.from_pretrained(args.model, **revision)
    if config.model_type != "qwen3":
        raise ValueError(f"this baseline currently supports Qwen3, got {config.model_type!r}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, **revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        **revision,
    ).to("cuda").eval()
    return model, tokenizer, config


def extract_answer(text):
    match = re.search(r"The correct answer is\s*\(([A-D])\)", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    match = re.search(r"The correct answer is\s+([A-D])\b", text, re.IGNORECASE)
    return match.group(1).upper() if match else None


def main():
    args = parse_args()
    if min(args.limit, args.max_new_tokens, args.prefill_chunk_size) < 1:
        raise ValueError("limit, max-new-tokens, and prefill chunk size must be positive")
    if args.mode == "h2o" and min(args.hh_size, args.recent_size) < 1:
        raise ValueError("H2O heavy-hitter and recent budgets must both be positive")
    if args.profile and args.zeus:
        raise ValueError("run --profile separately from --zeus; profiling overhead invalidates energy measurements")
    if not torch.cuda.is_available():
        raise RuntimeError("this baseline requires a CUDA GPU")

    dataset_kwargs = {"revision": args.dataset_revision} if args.dataset_revision else {}
    dataset = load_dataset(DATASET, split="train", streaming=True, **dataset_kwargs)
    if args.length:
        dataset = dataset.filter(lambda sample: sample["length"] == args.length)
    samples = []
    if args.sample_id:
        samples = [sample for sample in dataset if sample["_id"] == args.sample_id][:1]
    else:
        samples = list(islice(dataset, args.limit))
    if not samples:
        raise RuntimeError("LongBench v2 returned no matching samples")

    model, tokenizer, config = load_model(args)
    model_context = config.max_position_embeddings
    if args.max_new_tokens >= model_context:
        raise ValueError("max_new_tokens must be smaller than the model position limit")
    available_input_tokens = model_context - args.max_new_tokens
    max_input_tokens = min(args.max_input_tokens or available_input_tokens, available_input_tokens)
    if args.mode == "h2o" and args.hh_size + args.recent_size >= max_input_tokens:
        raise ValueError("H2O cache budget must be smaller than max_input_tokens")

    cache_config = (
        {"heavy_hitter_size": args.hh_size, "recent_size": args.recent_size,
         "tokens_per_kv_head": args.hh_size + args.recent_size}
        if args.mode == "h2o" else
        {"heavy_hitter_size": None, "recent_size": None, "tokens_per_kv_head": None}
    )
    monitor = (
        ZeusMonitor(gpu_indices=[torch.cuda.current_device()], sync_execution_with="torch")
        if args.zeus else None
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    records = []

    with open(args.out, "w", encoding="utf-8") as output_file:
        for sample in samples:
            prompt = build_prompt(sample)
            input_ids, context_truncated, original_prompt_tokens = encode_prompt(
                tokenizer, prompt, max_input_tokens
            )
            input_ids = input_ids.to("cuda")

            torch.cuda.synchronize()
            allocated_before = torch.cuda.memory_allocated()
            reserved_before = torch.cuda.memory_reserved()
            torch.cuda.reset_peak_memory_stats()
            phase_metrics = {}

            @contextmanager
            def measure_phase(phase_name):
                window_name = f"{args.mode}-{sample['_id']}-{phase_name}"
                torch.cuda.synchronize()
                if monitor is not None:
                    monitor.begin_window(window_name)
                start = time.perf_counter()
                try:
                    yield
                finally:
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    energy = None
                    if monitor is not None:
                        measurement = monitor.end_window(window_name)
                        energy = float(sum(measurement.gpu_energy.values()))
                    phase_metrics[phase_name] = {
                        "latency_seconds": elapsed,
                        "gpu_energy_joules": energy,
                    }

            profiler_trace_path = None
            profiler = None
            if args.profile:
                trace_base, _ = os.path.splitext(args.out)
                profiler_trace_path = f"{trace_base}.{args.mode}.{sample['_id']}.trace.json"
                profile_context = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    profile_memory=True,
                    record_shapes=True,
                )
            else:
                profile_context = nullcontext()

            with profile_context as profiler:
                with torch.inference_mode():
                    generation = generate_greedy(
                        model,
                        input_ids,
                        mode=args.mode,
                        max_new_tokens=args.max_new_tokens,
                        heavy_hitter_size=args.hh_size,
                        recent_size=args.recent_size,
                        prefill_chunk_size=args.prefill_chunk_size,
                        eos_token_id=tokenizer.eos_token_id,
                        phase_context=measure_phase,
                        profile=args.profile,
                    )
            if args.profile:
                profiler.export_chrome_trace(profiler_trace_path)

            peak_allocated = torch.cuda.max_memory_allocated()
            peak_reserved = torch.cuda.max_memory_reserved()

            new_tokens = generation.token_ids[0]
            response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            prediction = extract_answer(response)
            cache_lengths = [layer.keys.shape[2] for layer in generation.cache.layers]
            cache_bytes = sum(
                (layer.keys.numel() + layer.values.numel()) * layer.keys.element_size()
                for layer in generation.cache.layers
            )
            full_cache_tokens = input_ids.shape[1] + max(new_tokens.shape[0] - 1, 0)
            full_cache_bytes = 2 * (
                config.num_hidden_layers * config.num_key_value_heads * full_cache_tokens
                * config.head_dim * next(model.parameters()).element_size()
            )
            prefill_energy = phase_metrics["prefill"]["gpu_energy_joules"]
            decode_energy = phase_metrics["decode"]["gpu_energy_joules"]
            energy_joules = (
                prefill_energy + decode_energy
                if prefill_energy is not None and decode_energy is not None else None
            )
            prefill_latency = phase_metrics["prefill"]["latency_seconds"]
            decode_latency = phase_metrics["decode"]["latency_seconds"]
            latency_seconds = prefill_latency + decode_latency
            output_token_count = int(new_tokens.shape[0])
            record = {
                "record_type": "sample",
                "sample_id": sample["_id"],
                "prediction": prediction,
                "correct": prediction == sample["answer"],
                "answer": sample["answer"],
                "output_tokens": output_token_count,
                "hit_output_token_cap": output_token_count == args.max_new_tokens,
                "latency_seconds": latency_seconds,
                "prefill_latency_seconds": prefill_latency,
                "decode_latency_seconds": decode_latency,
                "decode_tokens_per_second": max(output_token_count - 1, 0) / decode_latency
                if decode_latency > 0 else None,
                "tokens_per_second": output_token_count / latency_seconds if latency_seconds > 0 else None,
                "zeus_enabled": monitor is not None,
                "prefill_gpu_energy_joules": prefill_energy,
                "decode_gpu_energy_joules": decode_energy,
                "gpu_energy_joules": energy_joules,
                "joules_per_output_token": energy_joules / output_token_count
                if energy_joules is not None and output_token_count else None,
                "profiler_trace_path": profiler_trace_path,
                "gpu_memory": {
                    "allocated_before_generation_bytes": allocated_before,
                    "peak_allocated_bytes": peak_allocated,
                    "peak_allocated_delta_bytes": peak_allocated - allocated_before,
                    "reserved_before_generation_bytes": reserved_before,
                    "peak_reserved_bytes": peak_reserved,
                    "peak_reserved_delta_bytes": peak_reserved - reserved_before,
                },
                "mode": args.mode,
                "model": args.model,
                "model_revision": getattr(config, "_commit_hash", None) or args.model_revision,
                "dataset": DATASET,
                "dataset_revision": args.dataset_revision,
                "dtype": "bfloat16",
                "attention_implementation": "eager",
                "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens},
                "prefill_chunk_size": args.prefill_chunk_size,
                "max_input_tokens_limit": max_input_tokens,
                "length_filter": args.length,
                "cache_config": cache_config,
                "context_truncated": context_truncated,
                "prompt_tokens_before_truncation": original_prompt_tokens,
                "input_tokens": int(input_ids.shape[1]),
                "cache_observations": {
                    "peak_tokens_per_kv_head": generation.state.peak_cache_tokens,
                    "final_tokens_per_kv_head": max(cache_lengths),
                    "evicted_kv_entries": generation.state.evicted_kv_entries,
                    "actual_kv_bytes": cache_bytes,
                    "dense_equivalent_kv_bytes": full_cache_bytes,
                    "layer_cache_lengths": cache_lengths,
                },
                "response": response,
            }
            if args.mode == "h2o" and input_ids.shape[1] > args.hh_size + args.recent_size:
                if generation.state.evicted_kv_entries == 0:
                    raise RuntimeError("H2O was over budget but removed no physical KV entries")
            records.append(record)
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()
            print(json.dumps(record, ensure_ascii=False), flush=True)

    correct = sum(record["correct"] for record in records)
    total_energy = (
        sum(record["gpu_energy_joules"] for record in records)
        if monitor is not None else None
    )
    joules_per_correct = total_energy / correct if total_energy is not None and correct else None
    summary = {
        "record_type": "summary",
        "mode": args.mode,
        "model": args.model,
        "samples": len(records),
        "correct_answers": correct,
        "accuracy": correct / len(records),
        "zeus_enabled": monitor is not None,
        "total_gpu_energy_joules": total_energy,
        "joules_per_correct_answer": joules_per_correct,
    }
    with open(args.out, "a", encoding="utf-8") as output_file:
        output_file.write(json.dumps(summary, ensure_ascii=False) + "\n")
    print(
        json.dumps({
            **summary,
        }),
        flush=True,
    )


if __name__ == "__main__":
    main()