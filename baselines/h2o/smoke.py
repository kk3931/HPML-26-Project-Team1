import argparse

import torch

from common import (
    MODEL,
    OUTPUT_TOKENS,
    PROMPT_TOKENS,
    build_llm,
    generate,
    make_prompt_token_ids,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h2o-observation-window", type=int, default=32)
    args = parser.parse_args()
    if args.h2o_observation_window < 0:
        parser.error("--h2o-observation-window must be non-negative")

    gpu_name = torch.cuda.get_device_name(0)
    if "L4" not in gpu_name:
        raise RuntimeError(f"Expected an NVIDIA L4, found {gpu_name!r}")

    observed = {
        "decode_score_updates": 0,
        "max_decode_score_delta": 0.0,
        "prefill_evictions": 0,
        "decode_evictions": 0,
        "physical_free_pool_increases": [],
        "free_id_counts": [],
    }

    from vllm.v1.attention.compression.slot_scores import H2OAccumulatedScores
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler

    original_accumulate = H2OAccumulatedScores.accumulate_pending

    def observe_decode_scores(self, target, inputs):
        chunks = [
            chunk for pieces in inputs.pending_queries.values() for chunk in pieces
        ]
        decode_chunks = sum(chunk.is_decode for chunk in chunks)
        before = target.flat.detach().clone() if decode_chunks else None
        result = original_accumulate(self, target, inputs)
        if decode_chunks:
            valid = (
                torch.isfinite(before)
                & torch.isfinite(target.flat)
                & (before > -1e20)
                & (target.flat > -1e20)
            )
            delta = (target.flat[valid] - before[valid]).abs()
            if delta.numel() and torch.any(delta > 1e-8):
                observed["decode_score_updates"] += 1
                observed["max_decode_score_delta"] = max(
                    observed["max_decode_score_delta"], delta.max().item())
        return result

    H2OAccumulatedScores.accumulate_pending = observe_decode_scores

    original_schedule = Scheduler._maybe_add_compression_metadata

    def observe_eviction_boundaries(self, request, num_new_tokens, metadata):
        result = original_schedule(self, request, num_new_tokens, metadata)
        request_metadata = metadata.get(request.request_id)
        if request_metadata is not None and request_metadata.run_compression:
            if request_metadata.is_decode:
                observed["decode_evictions"] += 1
            else:
                observed["prefill_evictions"] += 1
        return result

    Scheduler._maybe_add_compression_metadata = observe_eviction_boundaries

    original_free = KVCacheManager.free_blocks_by_ids

    def observe_physical_reclamation(self, block_ids, candidate_req_ids=None):
        before = self.block_pool.get_num_free_blocks()
        result = original_free(self, block_ids, candidate_req_ids)
        after = self.block_pool.get_num_free_blocks()
        observed["free_id_counts"].append(len(block_ids))
        observed["physical_free_pool_increases"].append(max(0, after - before))
        return result

    KVCacheManager.free_blocks_by_ids = observe_physical_reclamation

    llm = build_llm(
        h2o_budget_tokens=2048,
        h2o_observation_window=args.h2o_observation_window,
    )
    config = llm.llm_engine.vllm_config.cache_config
    assert config.page_group_size == 4
    assert config.head_group_cluster_map is None
    assert config.compression_budget_scope == "uniform"
    assert config.compression_budget_tokens == 2048
    assert config.compression_chunk_size == 2048
    assert config.compression_evict_current_chunk
    assert config.compression_h2o_eviction_interval == 32
    scorer_options = config.compression_scorer_options
    assert scorer_options["observation_window"] == str(args.h2o_observation_window)
    assert llm.llm_engine.vllm_config.parallel_config.tensor_parallel_size == 1

    prompt_ids = make_prompt_token_ids(llm)
    torch.cuda.reset_peak_memory_stats()
    completion = generate(llm, prompt_ids, OUTPUT_TOKENS)
    peak_allocated_bytes = torch.cuda.max_memory_allocated()
    if len(completion.token_ids) != OUTPUT_TOKENS:
        raise AssertionError(
            f"Expected {OUTPUT_TOKENS} generated tokens, got "
            f"{len(completion.token_ids)}")
    if observed["decode_score_updates"] == 0:
        raise AssertionError("No decode-time H2O score updates were observed")
    if observed["prefill_evictions"] == 0:
        raise AssertionError("No prefill H2O eviction boundary was observed")
    if observed["decode_evictions"] < 2:
        raise AssertionError(
            f"Expected at least two decode evictions, got "
            f"{observed['decode_evictions']}")
    if not any(observed["physical_free_pool_increases"]):
        raise AssertionError("No physical KV block was returned to the free pool")

    print(f"MODEL={MODEL}")
    print(f"GPU={gpu_name}")
    print("ATTENTION_BACKEND=FLASH_ATTN")
    print(f"H2O_OBSERVATION_WINDOW={args.h2o_observation_window}")
    print(f"PROMPT_TOKENS={PROMPT_TOKENS}")
    print(f"GENERATED_TOKENS={len(completion.token_ids)}")
    print(f"PEAK_ALLOCATED_GPU_MEMORY_BYTES={peak_allocated_bytes}")
    print(f"DECODE_SCORE_UPDATE_STEPS={observed['decode_score_updates']}")
    print(f"PREFILL_EVICTION_BOUNDARIES={observed['prefill_evictions']}")
    print(f"DECODE_EVICTION_BOUNDARIES={observed['decode_evictions']}")
    print(f"PHYSICAL_FREE_POOL_INCREASES={observed['physical_free_pool_increases']}")
    print("FREED_ID_COUNTS (not unique memory savings)=", observed["free_id_counts"])
    print("PASS: Qwen3 FlashAttention/H2O smoke")


if __name__ == "__main__":
    main()