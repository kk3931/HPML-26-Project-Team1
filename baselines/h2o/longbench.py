import argparse
from contextlib import nullcontext
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer
from zeus.monitor import ZeusMonitor

from common import CHUNK_SIZE, MODEL, build_llm
from evaluation.metrics import summarize_eviction_events, summarize_profile_trace
from vllm import SamplingParams

DATASET = "THUDM/LongBench-v2"
DEFAULT_DATASET_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
ALIGNED_SAMPLE_IDS = (
    "66fcffd9bb02136c067c94c5",
    "66f36490821e116aacb2cc22",
    "66f94f9ebb02136c067c4fde",
    "6723a1ccbb02136c067d70b3",
    "66ebed525a08c7b9b35e1cb4",
    "670aac92bb02136c067d218a",
    "671b3cabbb02136c067d5252",
    "66fa208bbb02136c067c5fc1",
    "66ec0c4c821e116aacb1994a",
    "66f920d8bb02136c067c4b81",
    "66ec56dd821e116aacb1cd0e",
    "6725dc28bb02136c067d8555",
    "66ebd55f5a08c7b9b35e0698",
    "670cf1c0bb02136c067d26e5",
    "66ec3fa7821e116aacb1c75d",
    "66ed875e821e116aacb2023e",
    "66f8c9febb02136c067c4511",
    "67239fd9bb02136c067d6ff7",
    "66f61d7dbb02136c067c1802",
    "66f3f46f821e116aacb2ff5d",
)
PROMPT_TEMPLATE = (
    "Please read the following text and answer the question below.\n\n"
    "<text>\n{context}\n</text>\n\n"
    "What is the correct answer to this question: {question}\n"
    "Choices:\n(A) {choice_A}\n(B) {choice_B}\n"
    "(C) {choice_C}\n(D) {choice_D}\n\n"
    'Format your response as follows: "The correct answer is (insert answer here)".'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LongBench v2 samples with dense or H2O Tangram/vLLM."
    )
    parser.add_argument("--mode", choices=("dense", "h2o"), required=True)
    parser.add_argument(
        "--all-samples",
        action="store_true",
        help="Evaluate all 503 pinned LongBench v2 samples in dataset order.",
    )
    parser.add_argument(
        "--truncate-document-middle",
        action="store_true",
        help="Deterministically middle-truncate only the document to fit the input budget.",
    )
    parser.add_argument(
        "--pair-results",
        help="Existing paired JSONL used to add comparison metrics to the final summary.",
    )
    parser.add_argument(
        "--sample-id",
        action="append",
        help="Select an exact LongBench ID; repeat for multiple IDs. Defaults to the aligned 20-ID pilot set.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum eligible samples to evaluate, in the requested/aligned order.",
    )
    parser.add_argument("--dataset-revision", default=DEFAULT_DATASET_REVISION)
    parser.add_argument("--model-revision")
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--h2o-budget-tokens", type=int, default=2048)
    parser.add_argument("--h2o-observation-window", type=int, default=32)
    parser.add_argument("--h2o-query-batch-size", type=int, default=128)
    parser.add_argument(
        "--h2o-immediate-decode-scoring",
        action="store_true",
        help="Ablation: accumulate each decode query immediately instead of at the 32-token boundary.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--warmup-output-tokens", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--profile-out", help="Export a post-warmup PyTorch CPU/CUDA Chrome trace")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.all_samples and args.sample_id:
        parser.error("--all-samples cannot be combined with --sample-id")
    if args.all_samples and args.limit is not None:
        parser.error("--all-samples cannot be combined with --limit")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if min(args.max_model_len, args.max_new_tokens, args.repetitions) < 1:
        parser.error("max model length, output limit, and repetitions must be positive")
    if min(args.warmup_runs, args.warmup_output_tokens) < 0:
        parser.error("warmup counts must be non-negative")
    if args.mode == "h2o" and args.h2o_budget_tokens <= 0:
        parser.error("--h2o-budget-tokens must be positive")
    if args.h2o_observation_window < 0:
        parser.error("--h2o-observation-window must be zero (all) or positive")
    if args.h2o_query_batch_size < 1:
        parser.error("--h2o-query-batch-size must be positive")
    if args.profile_out and args.repetitions != 1:
        parser.error("--profile-out requires --repetitions 1")
    return args


def git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_prompt(sample: dict[str, Any]) -> str:
    return PROMPT_TEMPLATE.format(
        context=sample["context"].strip(),
        question=sample["question"].strip(),
        choice_A=sample["choice_A"].strip(),
        choice_B=sample["choice_B"].strip(),
        choice_C=sample["choice_C"].strip(),
        choice_D=sample["choice_D"].strip(),
    )


def encode_prompt_ids(tokenizer, sample: dict[str, Any]) -> list[int]:
    prompt = build_prompt(sample)
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        return_tensors="pt",
    )
    if isinstance(encoded, torch.Tensor):
        return encoded[0].tolist()
    return encoded["input_ids"][0].tolist()


def encode_prompt(tokenizer, sample: dict[str, Any]) -> tuple[list[int], str]:
    token_ids = encode_prompt_ids(tokenizer, sample)
    return token_ids, tokenizer.decode(token_ids, skip_special_tokens=False)


def extract_answer(response: str) -> str | None:
    response = response.replace("*", "")
    match = re.search(r"The correct answer is \(([A-D])\)", response, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    match = re.search(r"The correct answer is ([A-D])\b", response, re.IGNORECASE)
    return match.group(1).upper() if match else None


def requested_sample_ids(args: argparse.Namespace) -> list[str]:
    if args.all_samples:
        dataset = load_dataset(
            DATASET,
            split="train",
            revision=args.dataset_revision,
            streaming=True,
        )
        return [sample["_id"] for sample in dataset]
    requested = []
    for value in args.sample_id or ALIGNED_SAMPLE_IDS:
        requested.extend(item.strip() for item in value.split(",") if item.strip())
    return list(dict.fromkeys(requested))


def select_samples(
    args: argparse.Namespace,
    requested_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    if args.all_samples:
        dataset = load_dataset(
            DATASET,
            split="train",
            revision=args.dataset_revision,
            streaming=True,
        )
        return list(dataset), []
    requested_ids = requested_ids or requested_sample_ids(args)
    wanted = set(requested_ids)
    found = {}
    dataset = load_dataset(
        DATASET,
        split="train",
        revision=args.dataset_revision,
        streaming=True,
    )
    for sample in dataset:
        sample_id = sample["_id"]
        if sample_id in wanted:
            found[sample_id] = sample
            if len(found) == len(wanted):
                break
    ordered = [found[sample_id] for sample_id in requested_ids if sample_id in found]
    missing = [sample_id for sample_id in requested_ids if sample_id not in found]
    return ordered, missing


def middle_truncate_document(tokenizer, sample, input_limit, original_ids=None):
    if original_ids is None:
        original_ids = encode_prompt_ids(tokenizer, sample)
    if len(original_ids) <= input_limit:
        return original_ids, sample, False

    context_ids = tokenizer.encode(sample["context"].strip(), add_special_tokens=False)
    low = 0
    high = len(context_ids)
    best = None
    while low <= high:
        keep = (low + high) // 2
        left_count = keep // 2
        left = tokenizer.decode(context_ids[:left_count], skip_special_tokens=True)
        right = (
            tokenizer.decode(context_ids[-(keep - left_count):], skip_special_tokens=True)
            if keep > left_count else ""
        )
        truncated_sample = {**sample, "context": left + "\n...\n" + right}
        token_ids = encode_prompt_ids(tokenizer, truncated_sample)
        if len(token_ids) <= input_limit:
            best = (token_ids, truncated_sample)
            low = keep + 1
        else:
            high = keep - 1
    if best is None:
        return None, sample, True
    return best[0], best[1], True


def prepare_samples(args, tokenizer, samples, missing_ids):
    eligible = []
    ineligible = [
        {
            "record_type": "ineligible_sample",
            "sample_id": sample_id,
            "reason": "sample not found in LongBench v2",
        }
        for sample_id in missing_ids
    ]
    input_limit = args.max_model_len - args.max_new_tokens
    for sample in samples:
        original_input_ids = encode_prompt_ids(tokenizer, sample)
        original_input_tokens = len(original_input_ids)
        evaluated_sample = sample
        input_ids = original_input_ids
        truncated = False
        if original_input_tokens > input_limit and args.truncate_document_middle:
            input_ids, evaluated_sample, truncated = middle_truncate_document(
                tokenizer, sample, input_limit, original_input_ids
            )
        if input_ids is None or len(input_ids) > input_limit:
            ineligible.append({
                "record_type": "ineligible_sample",
                "sample_id": sample["_id"],
                "input_tokens": original_input_tokens,
                "max_new_tokens": args.max_new_tokens,
                "required_context_tokens": original_input_tokens + args.max_new_tokens,
                "max_model_len": args.max_model_len,
                "reason": (
                    "document-only middle truncation could not fit the fixed prompt"
                    if args.truncate_document_middle else
                    f"requires {original_input_tokens + args.max_new_tokens} tokens including "
                    f"the output limit, exceeding max model context {args.max_model_len}; "
                    "no truncation applied"
                ),
            })
            continue
        tokenized_prompt = tokenizer.decode(input_ids, skip_special_tokens=False)
        eligible.append((sample, evaluated_sample, input_ids, tokenized_prompt,
                         original_input_tokens, truncated))
        if args.limit is not None and len(eligible) >= args.limit:
            break
        if args.all_samples and len(eligible) % 25 == 0:
            print(f"Prepared {len(eligible)} eligible samples", flush=True)
    return eligible, ineligible


def resolve_model_revision(args: argparse.Namespace):
    revision = args.model_revision
    config = AutoConfig.from_pretrained(MODEL, **({"revision": revision} if revision else {}))
    resolved = getattr(config, "_commit_hash", None) or revision
    if not resolved:
        raise RuntimeError("Hugging Face did not expose a resolved model commit hash")
    return resolved, config


class CudaTimer:
    """GPU time spent in wrapped calls, from CUDA events read after the measured request (no sync
    inside it). Nested wrapped calls count once; calls made during CUDA graph capture are skipped."""

    def __init__(self) -> None:
        self.pairs: list[tuple[Any, Any]] = []
        self.depth = 0

    def wrap(self, fn):
        timer = self

        def timed(*args, **kwargs):
            if (timer.depth or not torch.cuda.is_available()
                    or torch.cuda.is_current_stream_capturing()):
                return fn(*args, **kwargs)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            timer.depth += 1
            try:
                return fn(*args, **kwargs)
            finally:
                timer.depth -= 1
                end.record()
                timer.pairs.append((start, end))
        return timed

    def reset(self) -> None:
        self.pairs = []

    def seconds(self) -> float:
        if not self.pairs:
            return 0.0
        torch.cuda.synchronize()
        return sum(start.elapsed_time(end) for start, end in self.pairs) / 1000


class PhaseWindows:
    """Zeus windows for prefill (the prompt and the first token) and decode (the rest), split at the
    first engine step where no request is still prefilling. Without the engine's request states
    (fakes, other engines) the split is unavailable and result stays None."""

    def __init__(self, llm, monitor, tag: str) -> None:
        self.llm, self.monitor, self.tag = llm, monitor, tag
        self.phase: str | None = None
        self.windows: dict[str, dict[str, float | None]] = {}
        processor = getattr(llm.llm_engine, "output_processor", None)
        self.available = hasattr(processor, "request_states")

    def begin(self) -> None:
        if self.available:
            self.phase = "prefill"
            self.monitor.begin_window(f"{self.tag}-prefill")

    def before_step(self) -> None:
        if self.phase != "prefill":
            return
        states = list(self.llm.llm_engine.output_processor.request_states.values())
        if states and not any(getattr(s, "is_prefilling", False) for s in states):
            self._end()
            self.phase = "decode"
            self.monitor.begin_window(f"{self.tag}-decode")

    def _end(self) -> None:
        measurement = self.monitor.end_window(f"{self.tag}-{self.phase}")
        energy = getattr(measurement, "gpu_energy", None)
        self.windows[self.phase] = {
            "time_s": getattr(measurement, "time", None),
            "gpu_energy_j": float(sum(energy.values())) if energy else None,
        }

    def end(self) -> dict[str, dict[str, float | None]] | None:
        if self.phase is not None:
            self._end()
            self.phase = None
        if not self.available:
            return None
        # a request that ended in prefill (one output token) has no decode phase
        self.windows.setdefault("decode", {"time_s": 0.0, "gpu_energy_j": 0.0})
        return self.windows


class CacheObserver:
    def __init__(self, llm) -> None:
        core_client = llm.llm_engine.engine_core
        core = getattr(core_client, "engine_core", core_client)
        scheduler = core.scheduler
        self.manager = scheduler.kv_cache_manager
        self.pool = self.manager.block_pool
        self.block_size = self.manager.block_size or scheduler.block_size
        self.compression_enabled = bool(
            llm.llm_engine.vllm_config.cache_config.compression_enabled
        )
        self._get_new_block_ids = self.pool.get_new_block_ids
        self._free_by_block_ids = self.pool.free_by_block_ids
        self._free_blocks_by_ids = self.manager.free_blocks_by_ids
        self._compression_run_request = None
        self.enabled = bool(getattr(self.pool, "ragged", False))
        self.min_free_blocks = self.pool.get_num_free_blocks()
        self.compression_free_calls = 0
        self.compression_freed_blocks = 0
        self.logical_eviction_events: list[dict[str, int]] = []
        # Per (compressed layer, head group) unit; every KV head of a group keeps the same tokens.
        self.peak_entries_per_unit = 0
        self.removed_entries = 0
        self.units = 0
        self.eviction_timer = CudaTimer()
        self._timed_originals: list[tuple[Any, str, Any]] = []
        if self.enabled:
            def get_new_block_ids(num_blocks):
                result = self._get_new_block_ids(num_blocks)
                self.min_free_blocks = min(
                    self.min_free_blocks, self.pool.get_num_free_blocks()
                )
                return result

            def free_by_block_ids(block_ids):
                result = self._free_by_block_ids(block_ids)
                self.min_free_blocks = min(
                    self.min_free_blocks, self.pool.get_num_free_blocks()
                )
                return result

            def free_blocks_by_ids(block_ids, candidate_req_ids=None):
                before = self.pool.get_num_free_blocks()
                result = self._free_blocks_by_ids(block_ids, candidate_req_ids)
                after = self.pool.get_num_free_blocks()
                if len(block_ids) and after > before:
                    self.compression_free_calls += 1
                    self.compression_freed_blocks += after - before
                return result

            self.pool.get_new_block_ids = get_new_block_ids
            self.pool.free_by_block_ids = free_by_block_ids
            self.manager.free_blocks_by_ids = free_blocks_by_ids

        if self.compression_enabled:
            from vllm.v1.attention.compression.executor import CompressionExecutor

            original_run_request = CompressionExecutor.run_request
            self._compression_run_request = original_run_request

            def observe_run_request(executor, *args, **kwargs):
                prev = kwargs.get("prev_seq_lens_static_cpu")
                metadata = kwargs.get("compression_metadata")
                if prev is None and len(args) >= 3:
                    prev = args[2]
                if metadata is None and len(args) >= 5:
                    metadata = args[4]
                result = timed_run_request(executor, *args, **kwargs)
                if prev is not None and metadata is not None:
                    before_entries = prev.astype(np.int64, copy=True) + int(
                        metadata.chunk_len
                    )
                    kept = np.asarray(result, dtype=np.int64)
                    removed = np.maximum(before_entries - kept, 0)
                    self.logical_eviction_events.append({
                        "cached_entries_before": int(before_entries.sum()),
                        "removed_entries": int(removed.sum()),
                    })
                    self._count_units(before_entries, kept)
                return result

            timed_run_request = self.eviction_timer.wrap(original_run_request)
            CompressionExecutor.run_request = observe_run_request
            # The rest of an eviction outside the forward pass: the score accumulation and
            # the keep decision. Query capture inside attention is part of the forward.
            from vllm.v1.attention.compression.compressor import KVCompressor

            for name in ("prepare_keep_decision", "accumulate_pending_queries"):
                original = getattr(KVCompressor, name, None)
                if original is not None:
                    self._timed_originals.append((KVCompressor, name, original))
                    setattr(KVCompressor, name, self.eviction_timer.wrap(original))

    def _count_units(self, before_entries, kept) -> None:
        """Peak tokens held and tokens removed per unit, from one compaction: the cache holds
        before_entries (the chunk included) until it keeps `kept`."""
        before = np.asarray(before_entries, dtype=np.int64)
        if before.ndim < kept.ndim:  # one length per layer, shared by its head groups
            before = before.reshape(before.shape + (1,) * (kept.ndim - before.ndim))
        before = np.broadcast_to(before, kept.shape)
        if kept.size:
            self.peak_entries_per_unit = max(self.peak_entries_per_unit, int(before.max()))
            self.removed_entries += int(np.maximum(before - kept, 0).sum())
            self.units = int(kept.size)

    def reset(self) -> None:
        self.min_free_blocks = self.pool.get_num_free_blocks()
        self.compression_free_calls = 0
        self.compression_freed_blocks = 0
        self.logical_eviction_events = []
        self.peak_entries_per_unit = 0
        self.removed_entries = 0
        self.units = 0
        self.eviction_timer.reset()

    def cache_stats(self) -> dict[str, Any]:
        """Per KV head: the most tokens held at once (None when nothing was ever compacted: the
        cache then held every token), the tokens eviction removed, and the GPU time evicting."""
        return {
            "peak_kv_tokens_per_head": self.peak_entries_per_unit or None,
            "evicted_tokens_per_head": (
                self.removed_entries / self.units if self.units else 0.0
            ),
            "eviction_seconds": self.eviction_timer.seconds(),
            "compressed_units": self.units,
            "unit": "compressed layer x KV-head group (its heads keep the same tokens)",
            "eviction_timing": (
                "CUDA events around KVCompressor.prepare_keep_decision, "
                "accumulate_pending_queries and CompressionExecutor.run_request"
            ),
        }

    def snapshot(self) -> dict[str, Any]:
        total = self.pool.num_gpu_blocks - 1
        peak_used = max(0, total - self.min_free_blocks)
        logical = summarize_eviction_events(self.logical_eviction_events)
        logical["observable"] = True
        logical["source"] = (
            "CompressionExecutor.run_request pre/post kept lengths"
            if self.compression_enabled else "compression disabled"
        )
        return {
            "logical_kv_eviction": logical,
            "h2o_cache": self.cache_stats(),
            "physical_block_pool": {
                "ragged": self.enabled,
                "configured_blocks_excluding_null": total,
                "block_size_tokens": self.block_size,
                "head_groups": getattr(self.pool, "num_head_groups", None),
                "peak_used_blocks": peak_used,
                "peak_block_pool_usage_fraction": peak_used / total if total else None,
                "post_request_used_blocks": max(
                    0, total - self.pool.get_num_free_blocks()
                ),
                "post_request_usage_fraction": self.pool.get_usage(),
                "compression_free_calls": self.compression_free_calls,
                "compression_freed_blocks": self.compression_freed_blocks,
            }
        }

    def restore(self) -> None:
        if self.enabled:
            self.pool.get_new_block_ids = self._get_new_block_ids
            self.pool.free_by_block_ids = self._free_by_block_ids
            self.manager.free_blocks_by_ids = self._free_blocks_by_ids
        if self._compression_run_request is not None:
            from vllm.v1.attention.compression.executor import CompressionExecutor

            CompressionExecutor.run_request = self._compression_run_request
        for owner, name, original in self._timed_originals:
            setattr(owner, name, original)
        self._timed_originals = []


def memory_snapshot() -> dict[str, int | None]:
    return {
        "pytorch_allocated_bytes": torch.cuda.memory_allocated(),
        "pytorch_reserved_bytes": torch.cuda.memory_reserved(),
        "gpu_free_bytes": torch.cuda.mem_get_info()[0],
        "gpu_total_bytes": torch.cuda.mem_get_info()[1],
    }


def measure_generation(
    llm,
    token_ids: list[int],
    max_new_tokens: int,
    monitor: ZeusMonitor,
    observer: CacheObserver,
    ignore_eos: bool,
    profile_out: str | None,
    seed: int = 0,
    profile_full: bool = False,
) -> tuple[Any, float, float, dict[str, Any]]:
    if profile_full and profile_out is None:
        raise ValueError("profile_full requires profile_out")
    if (
        profile_out is not None
        and profile_full
        and os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0"
    ):
        raise RuntimeError(
            "shared profiling requires the in-process V1 engine to capture "
            "worker CUDA kernels; enable VLLM_ENABLE_V1_MULTIPROCESSING=0"
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    observer.reset()
    before = memory_snapshot()
    window = f"longbench-{time.time_ns()}"
    profile_context = (
        torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            with_flops=False,
        ) if profile_out else nullcontext()
    )
    monitor.begin_window(window)
    phases = PhaseWindows(llm, monitor, window)
    phases.begin()
    phase_energy = None
    with profile_context as profiler:
        original_step = llm.llm_engine.step
        sampled_h2o = bool(
            profile_out
            and llm.llm_engine.vllm_config.cache_config.compression_enabled
            and not profile_full
        )
        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
        prefill_steps = 0
        decode_steps = 0

        if sampled_h2o:
            profiler.toggle_collection_dynamic(False, activities)

            def profiled_step():
                nonlocal prefill_steps, decode_steps
                states = llm.llm_engine.output_processor.request_states.values()
                is_prefilling = any(state.is_prefilling for state in states)
                selected = False
                label = None
                if is_prefilling:
                    prefill_steps += 1
                    if prefill_steps == 6:
                        selected = True
                        label = "profile/h2o_prefill_interval"
                else:
                    decode_steps += 1
                    if decode_steps <= 4:
                        selected = True
                        label = "profile/h2o_decode_step"
                if selected:
                    profiler.toggle_collection_dynamic(True, activities)
                    try:
                        with torch.profiler.record_function(label):
                            return original_step()
                    finally:
                        profiler.toggle_collection_dynamic(False, activities)
                return original_step()

            llm.llm_engine.step = profiled_step

        if phases.available:
            inner_step = llm.llm_engine.step

            def phase_step():
                phases.before_step()
                return inner_step()

            llm.llm_engine.step = phase_step

        start = time.perf_counter()
        try:
            request_output = llm.generate(
            [{"prompt_token_ids": token_ids}],
            sampling_params=SamplingParams(
                max_tokens=max_new_tokens,
                temperature=0.0,
                seed=seed,
                ignore_eos=ignore_eos,
            ),
                use_tqdm=False,
            )[0]
            torch.cuda.synchronize()
            latency = time.perf_counter() - start
        finally:
            llm.llm_engine.step = original_step
            phase_energy = phases.end()
    measurement = monitor.end_window(window)
    profiling = None
    if profile_out:
        os.makedirs(os.path.dirname(os.path.abspath(profile_out)), exist_ok=True)
        profiler.export_chrome_trace(profile_out)
        profiling = summarize_profile_trace(profile_out)
        if profile_full and profiling["cuda_kernel_events"] == 0:
            raise RuntimeError(
                f"profiling trace {profile_out} contains no CUDA kernel events; "
                "refusing to report an empty profiler trace as successful"
            )
        profiling.update({
            "enabled": True,
            "full_in_process_capture": profile_full,
            "measurement_perturbed": True,
            "capture_scope": (
                "in-process V1 engine and GPU model worker"
                if profile_full else "legacy sampled in-process profile"
            ),
        })
    after = memory_snapshot()
    energy = float(sum(measurement.gpu_energy.values()))
    memory = {
        "before": before,
        "after": after,
        "peak_pytorch_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_pytorch_reserved_bytes": torch.cuda.max_memory_reserved(),
        "peak_allocated_delta_bytes": torch.cuda.max_memory_allocated()
        - before["pytorch_allocated_bytes"],
    }
    memory.update(observer.snapshot())
    memory["phase_energy"] = phase_energy
    memory["profiling"] = profiling
    memory["gpu_utilization_percent"] = None
    memory["gpu_utilization_unavailable_reason"] = (
        "Per-request NVML utilization sampling is not enabled; Zeus in this "
        "run records energy only"
    )
    return request_output, latency, energy, memory


def phase_timings(request_output):
    metrics = getattr(request_output, "metrics", None)
    if metrics is None:
        return {
            "time_to_first_token_seconds": None,
            "prefill_latency_seconds": None,
            "decode_latency_seconds": None,
        }
    scheduled = getattr(metrics, "scheduled_ts", None)
    first_token = getattr(metrics, "first_token_ts", None)
    last_token = getattr(metrics, "last_token_ts", None)
    return {
        # TTFT includes queueing from arrival; prefill starts at first scheduling.
        "time_to_first_token_seconds": getattr(
            metrics, "first_token_latency", None
        ),
        "prefill_latency_seconds": (
            first_token - scheduled
            if first_token is not None and scheduled is not None
            and first_token >= scheduled
            else None
        ),
        "decode_latency_seconds": (
            last_token - first_token
            if last_token is not None and first_token is not None
            and last_token >= first_token
            else None
        ),
    }


def run_sample(
    args,
    llm,
    tokenizer,
    observer,
    monitor,
    sample,
    input_ids,
    tokenized_prompt,
    original_input_tokens,
    truncated,
    resolved_revision,
    config,
):
    runs = []
    for _ in range(args.repetitions):
        request_output, latency, energy, memory = measure_generation(
            llm,
            input_ids,
            args.max_new_tokens,
            monitor,
            observer,
            args.ignore_eos,
            args.profile_out,
        )
        completion = request_output.outputs[0]
        output_tokens = len(completion.token_ids)
        response = completion.text
        runs.append({
            "response": response,
            "prediction": extract_answer(response),
            "output_tokens": output_tokens,
            "finish_reason": completion.finish_reason,
            "latency_seconds": latency,
            "gpu_energy_joules": energy,
            **phase_timings(request_output),
            "prefill_gpu_energy_joules": None,
            "decode_gpu_energy_joules": None,
            "joules_per_output_token": energy / output_tokens if output_tokens else None,
            "metrics": memory,
        })

    representative = runs[0]
    gold = str(sample["answer"]).strip().upper()
    cache_config = llm.llm_engine.vllm_config.cache_config
    compression = None
    if args.mode == "h2o":
        compression = {
            "scorer": cache_config.compression_scorer,
            "budget_tokens": cache_config.compression_budget_tokens,
            "chunk_size": cache_config.compression_chunk_size,
            "budget_scope": cache_config.compression_budget_scope,
            "evict_current_chunk": cache_config.compression_evict_current_chunk,
            "decode_eviction_interval": cache_config.compression_h2o_eviction_interval,
            "observation_window": args.h2o_observation_window,
            "query_batch_size": args.h2o_query_batch_size,
            "batch_decode_queries": not args.h2o_immediate_decode_scoring,
        }
    return {
        "record_type": "sample",
        "success": True,
        "sample_id": sample["_id"],
        "domain": sample.get("domain"),
        "sub_domain": sample.get("sub_domain"),
        "difficulty": sample.get("difficulty"),
        "length": sample.get("length"),
        "model": MODEL,
        "model_revision": resolved_revision,
        "tokenizer_revision": getattr(tokenizer, "_commit_hash", None) or resolved_revision,
        "resolved_model_config": {
            "architectures": getattr(config, "architectures", None),
            "max_position_embeddings": getattr(config, "max_position_embeddings", None),
        },
        "dataset": DATASET,
        "dataset_revision": args.dataset_revision,
        "mode": args.mode,
        "inference_config": {
            "dtype": "bfloat16",
            "attention_backend": os.environ["VLLM_ATTENTION_BACKEND"],
            "seed": 0,
            "temperature": 0.0,
            "ignore_eos": args.ignore_eos,
            "max_model_len": args.max_model_len,
            "max_num_batched_tokens": CHUNK_SIZE,
            "max_num_seqs": 1,
            "page_group_size": 4,
            "prefix_caching": False,
            "max_new_tokens": args.max_new_tokens,
            "compression": compression,
        },
        "gpu": torch.cuda.get_device_name(torch.cuda.current_device()),
        "original_input_tokens": original_input_tokens,
        "input_tokens": len(input_ids),
        "output_tokens": representative["output_tokens"],
        "tokenized_prompt": tokenized_prompt,
        "truncated": truncated,
        "removed_input_tokens": original_input_tokens - len(input_ids),
        "input_token_ids_sha256": hashlib.sha256(
            bytes().join(int(token).to_bytes(4, "little", signed=True) for token in input_ids)
        ).hexdigest(),
        "response": representative["response"],
        "prediction": representative["prediction"],
        "ground_truth": gold,
        "correct": representative["prediction"] == gold,
        "finish_reason": representative["finish_reason"],
        "hit_output_token_limit": representative["finish_reason"] == "length",
        "total_generation_latency_seconds": sum(r["latency_seconds"] for r in runs)
        / len(runs),
        "total_gpu_energy_joules": sum(r["gpu_energy_joules"] for r in runs) / len(runs),
        "prefill_latency_seconds": representative["prefill_latency_seconds"],
        "decode_latency_seconds": representative["decode_latency_seconds"],
        "time_to_first_token_seconds": representative["time_to_first_token_seconds"],
        "prefill_gpu_energy_joules": None,
        "decode_gpu_energy_joules": None,
        "phase_measurement": {
            "prefill_boundary": "first scheduled timestamp to first generated token",
            "decode_boundary": "first generated token to last generated token",
            "time_to_first_token_boundary": "request arrival to first generated token",
            "phase_energy_status": "unavailable",
            "phase_energy_reason": (
                "offline LLM.generate exposes final RequestOutput metrics but no "
                "first-token callback at which separate Zeus windows can be closed "
                "and reopened without changing the engine loop"
            ),
        },
        "joules_per_generated_token": sum(r["joules_per_output_token"] or 0 for r in runs)
        / len(runs),
        "warmup_runs": args.warmup_runs,
        "warmup_output_tokens": args.warmup_output_tokens,
        "repetitions": args.repetitions,
        "repetition_results": runs,
        "memory_and_cache_metrics": representative["metrics"],
        "git_sha": git_sha(),
    }


def write_jsonl_line(output_file, record):
    output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    output_file.flush()
    record_type = record.get("record_type")
    if record_type == "sample":
        success = bool(record.get("success"))
        correct = record.get("correct")
        latency = record.get("total_generation_latency_seconds")
        energy = record.get("total_gpu_energy_joules")
        print(
            f"sample {record.get('sample_id')} success={success} "
            f"correct={correct if correct is not None else 'n/a'} "
            f"latency_s={latency:.3f} gpu_energy_j={energy:.3f}"
            if latency is not None and energy is not None else
            f"sample {record.get('sample_id')} success={success} "
            f"correct={correct if correct is not None else 'n/a'} "
            f"latency_s=n/a gpu_energy_j=n/a",
            flush=True,
        )
    elif record_type == "summary":
        accuracy = record.get("accuracy")
        latency = record.get("total_latency_seconds")
        energy = record.get("total_gpu_energy_joules")
        accuracy_text = f"{accuracy:.1%}" if accuracy is not None else "n/a"
        latency_text = f"{latency:.3f}" if latency is not None else "n/a"
        energy_text = f"{energy:.3f}" if energy is not None else "n/a"
        print(
            f"SUMMARY mode={record.get('mode')} completed={record.get('completed_samples')} "
            f"failed={record.get('failed_samples')} truncated={record.get('truncated_samples')} "
            f"accuracy={accuracy_text} latency_s={latency_text} gpu_energy_j={energy_text}",
            flush=True,
        )
    elif record_type == "run":
        print(
            f"RUN mode={record.get('mode')} selection={record.get('sample_selection')} "
            f"requested={len(record.get('requested_sample_ids', []))} "
            f"eligible={len(record.get('eligible_sample_ids', []))}",
            flush=True,
        )
    elif record_type == "ineligible_sample":
        print(
            f"INELIGIBLE sample {record.get('sample_id')}: {record.get('reason')}",
            flush=True,
        )


def load_jsonl(path):
    records = []
    if not os.path.exists(path):
        return records
    with open(path, encoding="utf-8") as input_file:
        for line in input_file:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Ignoring incomplete JSONL line in {path}", file=sys.stderr)
    return records


def latest_samples(records):
    latest = {}
    for record in records:
        if record.get("record_type") == "sample":
            latest[record.get("sample_id")] = record
    return latest


def paired_summary(path, current_samples):
    if not path:
        return None
    peer_records = load_jsonl(path)
    peer = latest_samples(peer_records)
    current = {sample["sample_id"]: sample for sample in current_samples}
    paired_ids = [sample_id for sample_id in current if sample_id in peer]
    mismatched_prompts = []
    unequal_output_tokens = []
    for sample_id in paired_ids:
        left = current[sample_id]
        right = peer[sample_id]
        if (left.get("input_token_ids_sha256"), left.get("input_tokens")) != (
            right.get("input_token_ids_sha256"), right.get("input_tokens")
        ):
            mismatched_prompts.append(sample_id)
        if left.get("output_tokens") != right.get("output_tokens"):
            unequal_output_tokens.append(sample_id)
    valid_ids = [
        sample_id for sample_id in paired_ids
        if sample_id not in mismatched_prompts
        and current[sample_id].get("success")
        and peer[sample_id].get("success")
    ]
    return {
        "peer_results": os.path.abspath(path),
        "paired_samples": len(valid_ids),
        "mismatched_prompt_ids": mismatched_prompts,
        "unequal_output_token_ids": unequal_output_tokens,
        "unequal_output_token_samples": len(unequal_output_tokens),
        "peer_only_ids": sorted(set(peer) - set(current)),
        "current_only_ids": sorted(set(current) - set(peer)),
        "current_correct": sum(bool(current[x].get("correct")) for x in valid_ids),
        "peer_correct": sum(bool(peer[x].get("correct")) for x in valid_ids),
        "current_total_latency_seconds": sum(
            current[x]["total_generation_latency_seconds"] for x in valid_ids
        ),
        "peer_total_latency_seconds": sum(
            peer[x]["total_generation_latency_seconds"] for x in valid_ids
        ),
        "current_total_gpu_energy_joules": sum(
            current[x]["total_gpu_energy_joules"] for x in valid_ids
        ),
        "peer_total_gpu_energy_joules": sum(
            peer[x]["total_gpu_energy_joules"] for x in valid_ids
        ),
    }


def inference_config(args, llm):
    cache_config = llm.llm_engine.vllm_config.cache_config
    compression = None
    if args.mode == "h2o":
        compression = {
            "scorer": cache_config.compression_scorer,
            "budget_tokens": cache_config.compression_budget_tokens,
            "chunk_size": cache_config.compression_chunk_size,
            "budget_scope": cache_config.compression_budget_scope,
            "evict_current_chunk": cache_config.compression_evict_current_chunk,
            "decode_eviction_interval": cache_config.compression_h2o_eviction_interval,
            "observation_window": args.h2o_observation_window,
            "query_batch_size": args.h2o_query_batch_size,
            "batch_decode_queries": not args.h2o_immediate_decode_scoring,
        }
    return {
        "dtype": "bfloat16",
        "attention_backend": os.environ["VLLM_ATTENTION_BACKEND"],
        "seed": 0,
        "temperature": 0.0,
        "ignore_eos": args.ignore_eos,
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": CHUNK_SIZE,
        "max_num_seqs": 1,
        "page_group_size": cache_config.page_group_size,
        "prefix_caching": cache_config.enable_prefix_caching,
        "max_new_tokens": args.max_new_tokens,
        "warmup_runs": args.warmup_runs,
        "warmup_output_tokens": args.warmup_output_tokens,
        "repetitions": args.repetitions,
        "all_samples": args.all_samples,
        "document_middle_truncation": args.truncate_document_middle,
        "request_timing_stats": True,
        "compression": compression,
    }


def main() -> None:
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("LongBench Tangram runner requires CUDA")

    resolved_revision, model_config = resolve_model_revision(args)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=resolved_revision)
    if args.all_samples:
        samples, missing_ids = select_samples(args)
        requested_ids = [sample["_id"] for sample in samples]
    else:
        requested_ids = requested_sample_ids(args)
        samples, missing_ids = select_samples(args, requested_ids)
    prepared, ineligible = prepare_samples(args, tokenizer, samples, missing_ids)
    existing_records = load_jsonl(args.out)
    existing_run = next(
        (record for record in existing_records if record.get("record_type") == "run"),
        None,
    )
    existing_latest = latest_samples(existing_records)
    completed_ids = {
        sample_id for sample_id, record in existing_latest.items()
        if record.get("success")
    }
    eligible_ids = [sample["_id"] for sample, *_ in prepared]
    existing_ineligible = {
        record["sample_id"] for record in existing_records
        if record.get("record_type") == "ineligible_sample"
    }

    llm = None
    observer = None
    try:
        llm = build_llm(
            h2o_budget_tokens=args.h2o_budget_tokens if args.mode == "h2o" else None,
            max_model_len=args.max_model_len,
            model_revision=resolved_revision,
            enable_prefix_caching=False,
            disable_log_stats=False,
            h2o_observation_window=args.h2o_observation_window,
            h2o_query_batch_size=args.h2o_query_batch_size,
            h2o_batch_decode_queries=not args.h2o_immediate_decode_scoring,
        )
        engine_cache_config = llm.llm_engine.vllm_config.cache_config
        if engine_cache_config.enable_prefix_caching:
            raise RuntimeError("prefix caching was not disabled in Tangram/vLLM")
        if engine_cache_config.page_group_size != 4:
            raise RuntimeError("Tangram is not using the required page_group_size=4")
        observer = CacheObserver(llm)
        monitor = ZeusMonitor(
            gpu_indices=[torch.cuda.current_device()],
            cpu_indices=[],
            sync_execution_with="torch",
        )
        config = inference_config(args, llm)
        selection = "all_samples" if args.all_samples else (
            "explicit" if args.sample_id else "aligned_lru_lim20"
        )
        run_record = {
            "record_type": "run",
            "success": None,
            "sample_selection": selection,
            "requested_sample_ids": requested_ids,
            "eligible_sample_ids": eligible_ids,
            "ineligible_sample_ids": [record["sample_id"] for record in ineligible],
            "model": MODEL,
            "model_revision": resolved_revision,
            "tokenizer_revision": getattr(tokenizer, "_commit_hash", None) or resolved_revision,
            "dataset": DATASET,
            "dataset_revision": args.dataset_revision,
            "mode": args.mode,
            "gpu": torch.cuda.get_device_name(torch.cuda.current_device()),
            "inference_config": config,
            "git_sha": git_sha(),
        }
        compare_keys = (
            "sample_selection", "requested_sample_ids", "eligible_sample_ids",
            "ineligible_sample_ids", "model", "model_revision", "tokenizer_revision",
            "dataset", "dataset_revision", "mode", "gpu", "inference_config",
        )
        if existing_run is not None:
            differences = {
                key: (existing_run.get(key), run_record[key])
                for key in compare_keys
                if existing_run.get(key) != run_record[key]
            }
            if differences:
                raise RuntimeError(
                    f"refusing to resume {args.out}: run configuration differs: {differences}"
                )

        file_mode = "a" if existing_records else "w"
        with open(args.out, file_mode, encoding="utf-8") as output_file:
            if existing_records and not open(args.out, "rb").read().endswith(b"\n"):
                output_file.write("\n")
                output_file.flush()
            if not existing_records:
                write_jsonl_line(output_file, run_record)
                for record in ineligible:
                    write_jsonl_line(output_file, record)
            else:
                for record in ineligible:
                    if record["sample_id"] not in existing_ineligible:
                        write_jsonl_line(output_file, record)

            remaining = [
                item for item in prepared
                if item[0]["_id"] not in completed_ids
            ]
            if remaining and args.warmup_runs:
                for _ in range(args.warmup_runs):
                    llm.generate(
                        [{"prompt_token_ids": remaining[0][2]}],
                        sampling_params=SamplingParams(
                            max_tokens=args.warmup_output_tokens,
                            temperature=0.0,
                            seed=0,
                            ignore_eos=False,
                        ),
                        use_tqdm=False,
                    )
                torch.cuda.synchronize()

            results_by_id = {
                sample_id: record for sample_id, record in existing_latest.items()
                if record.get("success")
            }
            failures_by_id = {
                sample_id: record for sample_id, record in existing_latest.items()
                if not record.get("success")
            }
            for sample, evaluated_sample, input_ids, tokenized_prompt, original_tokens, truncated in remaining:
                try:
                    record = run_sample(
                        args,
                        llm,
                        tokenizer,
                        observer,
                        monitor,
                        sample,
                        input_ids,
                        tokenized_prompt,
                        original_tokens,
                        truncated,
                        resolved_revision,
                        model_config,
                    )
                    results_by_id[sample["_id"]] = record
                    failures_by_id.pop(sample["_id"], None)
                except Exception as exc:
                    record = {
                        "record_type": "sample",
                        "success": False,
                        "sample_id": sample["_id"],
                        "model": MODEL,
                        "model_revision": resolved_revision,
                        "dataset": DATASET,
                        "dataset_revision": args.dataset_revision,
                        "mode": args.mode,
                        "original_input_tokens": original_tokens,
                        "input_tokens": len(input_ids),
                        "truncated": truncated,
                        "removed_input_tokens": original_tokens - len(input_ids),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    failures_by_id[sample["_id"]] = record
                    print(f"FAILED {sample['_id']}: {record['error']}", file=sys.stderr)
                write_jsonl_line(output_file, record)

            ordered_results = [
                results_by_id[sample_id] for sample_id in eligible_ids
                if sample_id in results_by_id
            ]
            failed_ids = [
                sample_id for sample_id in eligible_ids
                if sample_id not in results_by_id
            ]
            summary = {
                "record_type": "summary",
                "mode": args.mode,
                "requested_samples": len(requested_ids),
                "eligible_samples": len(eligible_ids),
                "ineligible_samples": len(ineligible),
                "completed_samples": len(ordered_results),
                "failed_samples": len(failed_ids),
                "failed_sample_ids": failed_ids,
                "truncated_samples": sum(record["truncated"] for record in ordered_results),
                "correct_answers": sum(record["correct"] for record in ordered_results),
                "accuracy": (
                    sum(record["correct"] for record in ordered_results)
                    / len(ordered_results) if ordered_results else None
                ),
                "total_latency_seconds": sum(
                    record["total_generation_latency_seconds"]
                    for record in ordered_results
                ) if ordered_results else None,
                "mean_latency_seconds": (
                    sum(record["total_generation_latency_seconds"] for record in ordered_results)
                    / len(ordered_results) if ordered_results else None
                ),
                "total_gpu_energy_joules": sum(
                    record["total_gpu_energy_joules"] for record in ordered_results
                ) if ordered_results else None,
                "total_output_tokens": sum(
                    record["output_tokens"] for record in ordered_results
                ),
                "run_succeeded": len(failed_ids) == 0 and len(ineligible) == 0,
                "paired_comparison": paired_summary(args.pair_results, ordered_results),
            }
            write_jsonl_line(output_file, summary)
    finally:
        if observer is not None:
            observer.restore()


if __name__ == "__main__":
    main()
