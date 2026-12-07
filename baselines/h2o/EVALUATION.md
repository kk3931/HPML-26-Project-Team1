# Phase 3 H2O Evaluation Harness

This is the common Phase 3 entry point for LongBench v2, custom deterministic planted-fact NIAH, MATH-500, and gated GPQA Diamond. It preserves the historical LongBench/NIAH files and their schemas; new runs use `h2o-eval-v1` JSONL records.

All commands run from the repository root with the isolated environment:

```bash
bash baselines/h2o/setup.sh
```

## Dry Runs

```bash
uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset longbench-v2 --mode h2o --dry-run --limit 1 \
  --prompt-order question-last --max-model-len 16384 --max-new-tokens 64 \
  --out /tmp/h2o-longbench-question-last-dry.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset niah --mode h2o --dry-run --limit 1 \
  --prompt-order question-first --context-tokens 2048 \
  --max-model-len 9216 --max-new-tokens 64 \
  --out /tmp/h2o-niah-question-first-dry.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset math-500 --mode dense --dry-run --limit 1 \
  --max-model-len 9216 --max-new-tokens 64 \
  --out /tmp/h2o-math500-dry.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset gpqa-diamond --mode dense --dry-run --limit 1 \
  --max-model-len 9216 --max-new-tokens 64 \
  --out /tmp/h2o-gpqa-dry.jsonl
```

GPQA Diamond is official `Idavidrein/gpqa` with config `gpqa_diamond` and the `train` split, which is the repository's Diamond subset. Access is gated; the command requires an authenticated Hugging Face account with accepted dataset access. An access failure is explicit, and no other dataset is substituted. On the authenticated L4, the command performs the official CPU-only field-mapping and token-count dry run without persisting the raw question or answer choices.

## One-Sample GPU Smoke

Use no warmup by default and keep `--max-new-tokens 64` or lower. The result file must not already exist unless `--overwrite` is supplied.

```bash
uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset math-500 --mode dense --limit 1 --max-new-tokens 64 \
  --max-model-len 9216 --out /tmp/h2o-math500-dense-smoke.jsonl
```

Repeat with `--mode h2o --h2o-budget-tokens 2048 --h2o-observation-window 0` to compare the exact same deterministic sample and prompt. Pass `--pair-with /tmp/h2o-math500-dense-smoke.jsonl` on the H2O run. Pairing is validated from the run's prepared sample manifest before GPU initialization or inference, and it is independent of completion/failure records.

## Profiling Smoke

Profiling is opt-in and intentionally limited to one selected sample because it perturbs latency and energy. It uses the in-process V1 engine so the parent PyTorch profiler covers CPU launch activity and worker CUDA kernels. The runner rejects a trace with zero CUDA kernel events.

```bash
uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset niah --mode h2o --limit 1 --context-tokens 2048 \
  --niah-depths 10 --max-model-len 9216 --max-new-tokens 64 \
  --h2o-budget-tokens 2048 --h2o-observation-window 0 \
  --profile-out /tmp/h2o-niah-profile.json \
  --out /tmp/h2o-niah-profile-result.jsonl
```

Keep trace files under `/tmp` or another ignored external path. `measurement_perturbed_by_profiling` is true for these samples and their latency/energy must not be pooled with ordinary unprofiled requests.

## Three Trials

Run distinct JSONL files and trial identifiers. For a fixed hardware, dataset, prompt order, and cache configuration, vary only the seed/trial as intended; never aggregate records across GPU types or configuration changes.

```bash
for trial in 1 2 3; do
  uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
    --dataset math-500 --mode h2o --max-model-len 32768 \
    --max-new-tokens 8192 --h2o-budget-tokens 2048 \
    --h2o-observation-window 0 --seed "$trial" --trial-id "$trial" \
    --out "baselines/h2o/results/phase3-math500-h2o-trial-${trial}.jsonl"
done
```

## Full Team Runs on an A100

Select the desired prompt order and run dense and H2O separately. These are full-run commands, not Phase 3 smoke commands.

```bash
uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset longbench-v2 --mode dense --prompt-order question-last \
  --max-model-len 32768 --max-new-tokens 256 \
  --out baselines/h2o/results/phase3-longbench-ql-dense.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset longbench-v2 --mode h2o --prompt-order question-last \
  --max-model-len 32768 --max-new-tokens 256 \
  --h2o-budget-tokens 2048 --h2o-observation-window 0 \
  --pair-with baselines/h2o/results/phase3-longbench-ql-dense.jsonl \
  --out baselines/h2o/results/phase3-longbench-ql-h2o-full.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset niah --mode dense --prompt-order question-first \
  --context-tokens 16384 --niah-depths 10,50,90 \
  --max-model-len 32768 --max-new-tokens 64 \
  --out baselines/h2o/results/phase3-niah-qf-dense.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset niah --mode h2o --prompt-order question-first \
  --context-tokens 16384 --niah-depths 10,50,90 \
  --max-model-len 32768 --max-new-tokens 64 \
  --h2o-budget-tokens 2048 --h2o-observation-window 0 \
  --pair-with baselines/h2o/results/phase3-niah-qf-dense.jsonl \
  --out baselines/h2o/results/phase3-niah-qf-h2o-full.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset math-500 --mode dense --max-model-len 32768 \
  --max-new-tokens 8192 \
  --out baselines/h2o/results/phase3-math500-dense.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset math-500 --mode h2o --max-model-len 32768 \
  --max-new-tokens 8192 --h2o-budget-tokens 2048 \
  --h2o-observation-window 0 \
  --pair-with baselines/h2o/results/phase3-math500-dense.jsonl \
  --out baselines/h2o/results/phase3-math500-h2o-full.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset gpqa-diamond --mode dense --max-model-len 32768 \
  --max-new-tokens 8192 \
  --out baselines/h2o/results/phase3-gpqa-diamond-dense.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset gpqa-diamond --mode h2o --max-model-len 32768 \
  --max-new-tokens 8192 --h2o-budget-tokens 2048 \
  --h2o-observation-window 0 \
  --pair-with baselines/h2o/results/phase3-gpqa-diamond-dense.jsonl \
  --out baselines/h2o/results/phase3-gpqa-diamond-h2o-full.jsonl
```

Use the same model/dataset revisions, seed, prompt order, context values, and output cap for paired runs. The configured seed reaches both LLM initialization and `SamplingParams` generation; historical `longbench.py` callers retain the backward-compatible default seed `0`. GPU and hardware identity are embedded in every sample record; do not compare energy across hardware labels without qualification.

## Measurement Boundaries

- Natural EOS is enabled. `output-capped` is emitted when vLLM reports `finish_reason=length` or the completion cap is reached.
- Wall time is measured around `LLM.generate` after a CUDA synchronization. Request metrics provide `timing.time_to_first_token_seconds`, `timing.prefill_latency_seconds`, and `timing.decode_latency_seconds` where available. `generated_tokens_per_second` is derived from measured output tokens and request latency.
- Zeus measures total per-request GPU energy in `gpu_energy_joules`. `energy_per_generated_token_joules` is derived only for positive output-token counts, and `energy_per_correct_response_joules` is null unless that request is correct. Separate prefill, decode, and KV-operation energy is unavailable and is never split from total request energy.
- `actual_eviction_ratio = sum(actual_evicted_logical_entries) / sum(pre_eviction_cached_entries)` over actual compaction decisions. A logical KV entry is one cached token position in one compressed layer/head-group. No-removal decisions contribute zero removed entries; decisions that remove entries increment `eviction_event_count`. This is not the configured budget or a physical-block percentage.
- `physical_block_pool` and `actual_reclaimed_physical_blocks` are separate. The pool's configured capacity and peak physical usage are block counts, while logical eviction fields count layer/group token positions.
- `peak_allocated_gpu_memory_bytes` is PyTorch dynamically allocated memory; `kv_cache_block_pool_capacity` and `peak_physical_kv_blocks` describe the reserved paged KV pool. These are intentionally not compared as interchangeable bytes.
- Profiling fields under `profiling` include `trace_output_path`, `cuda_kernel_events`, `cuda_kernel_time_us`, `cuda_kernel_launch_count`, `top_cuda_kernels`, and observed `kv_operation_ranges` such as `h2o/query_scoring`, `h2o/score_accumulation`, and `h2o/kv_compaction`. Kernel launches and kernel time are direct trace observations, not estimates.
- GPU utilization is null because this measurement path does not run per-request NVML utilization sampling. Kernel occupancy and per-kernel energy require Nsight Compute or equivalent power/kernel instrumentation and remain unavailable.
- LongBench and GPQA answers require one unambiguous A/B/C/D. MATH requires a complete final `\\boxed{}` and uses `math-verify`, with the locked extended LaTeX parser for symbolic fallback.
- LongBench prompts are never truncated. Provably impossible prompts are detected before full tokenization when their UTF-8 payload exceeds the pinned tokenizer's conservative per-token byte bound. Those records have `input_tokens=null`, `prompt_hash=null`, and an explicit preflight exclusion reason rather than an invented exact count; all other prompts receive exact Qwen chat-template tokenization.
- NIAH generated contexts match `--context-tokens` exactly after tokenization.
- Energy per correct is `null` when there are zero correct answers.

## Standardized Result Fields

Quality: `correct`, `extracted_answer`, `reference_answer`, `status`, `completion_cap`, `hit_output_token_limit`, `actual_eviction_ratio`, `eviction_event_count`, `inference_config.compression.budget_tokens`, and `inference_config.compression.observation_window`.

Energy: `gpu_energy_joules`, `energy_per_generated_token_joules`, `energy_per_correct_response_joules`, and summary `total_gpu_energy_joules`, `energy_per_generated_token_joules`, and `energy_per_correct_joules`.

Memory: `peak_allocated_gpu_memory_bytes`, `dynamic peak in memory_and_cache_metrics`, `kv_cache_block_pool_capacity`, `peak_physical_kv_blocks`, `actual_reclaimed_physical_blocks`, and the logical eviction counters.

Performance: `latency_seconds`, `timing`, `input_tokens`, `output_tokens`, and `generated_tokens_per_second`. `gpu_utilization_percent` is null with `gpu_utilization_unavailable_reason` in this environment.

Summary quality counts are `correct_answers`, `incorrect_answers`, `unscored_answers`, `excluded_samples`, `output_capped_samples`, and `failed_samples`. `by_trial` keeps each `trial_id`, dataset, prompt order, GPU, accuracy, energy, and actual eviction ratio separate.

NIAH is labeled `custom deterministic planted-fact NIAH`; it is not reported as an official NIAH benchmark result.
