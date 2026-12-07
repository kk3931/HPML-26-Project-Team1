# H2O Evaluation

Run from the repository root. Set up the isolated environment first:

```bash
bash baselines/h2o/setup.sh
```

## Run a Benchmark

```bash
# LongBench v2
uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset longbench-v2 --mode h2o --prompt-order question-last \
  --max-model-len 32768 --max-new-tokens 256 \
  --h2o-budget-tokens 2048 --h2o-observation-window 0 \
  --out baselines/h2o/results/longbench-h2o.jsonl

# Custom deterministic planted-fact NIAH
uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset niah --mode h2o --prompt-order question-first \
  --context-tokens 16384 --niah-depths 10,50,90 \
  --max-model-len 32768 --max-new-tokens 64 \
  --h2o-budget-tokens 2048 --h2o-observation-window 0 \
  --out baselines/h2o/results/niah-h2o.jsonl

# MATH-500
uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset math-500 --mode h2o --max-model-len 32768 \
  --max-new-tokens 8192 --h2o-budget-tokens 2048 \
  --h2o-observation-window 0 --out baselines/h2o/results/math500-h2o.jsonl

# GPQA Diamond
uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset gpqa-diamond --mode h2o --max-model-len 32768 \
  --max-new-tokens 8192 --h2o-budget-tokens 2048 \
  --h2o-observation-window 0 --out baselines/h2o/results/gpqa-h2o.jsonl
```

Use `--mode dense` for the dense baseline and omit H2O-only flags. For LongBench and NIAH, use `--prompt-order question-first` or `question-last`. Add `--dry-run --limit 1` to validate a sample without GPU inference.

Paired runs should use the same dataset revision, seed, prompt order, context limit, and output cap. Pass the dense JSONL with `--pair-with` to check that the prepared prompts match before inference.

GPQA uses gated `Idavidrein/gpqa` data. Authenticate with Hugging Face and make sure the account has dataset access. No replacement dataset is used.

## Profiling

`--profile-out` requires `--limit 1` and writes a Chrome/PyTorch trace. Store traces outside Git.

```bash
uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset niah --mode h2o --limit 1 --context-tokens 2048 \
  --niah-depths 10 --max-model-len 9216 --max-new-tokens 64 \
  --h2o-budget-tokens 2048 --h2o-observation-window 0 \
  --profile-out /tmp/h2o-niah-profile.json \
  --out /tmp/h2o-niah-profile-result.jsonl
```

Profiles add overhead. Keep profiled latency and energy separate from normal measurements; `measurement_perturbed_by_profiling` is set on those records. A profiling run fails if the trace has no CUDA kernel events.

## Results

Results go in `baselines/h2o/results/` as `h2o-eval-v1` JSONL. Historical files keep their existing schemas.

Important fields:

- Quality: `correct`, `status`, `extracted_answer`, `reference_answer`, and output-cap flags.
- Energy: `gpu_energy_joules`, `energy_per_generated_token_joules`, and `energy_per_correct_response_joules`.
- Timing: `latency_seconds`, `timing`, and `generated_tokens_per_second`.
- Memory: `peak_allocated_gpu_memory_bytes`, `kv_cache_block_pool_capacity`, `peak_physical_kv_blocks`, and `actual_reclaimed_physical_blocks`.
- Eviction: `actual_eviction_ratio`, `actual_evicted_logical_entries`, `pre_eviction_cached_entries`, and `eviction_event_count`.
- Profiling: `profiling.cuda_kernel_events`, `profiling.cuda_kernel_time_us`, and `profiling.kv_operation_ranges`.

`actual_eviction_ratio` is `sum(actual_evicted_logical_entries) / sum(pre_eviction_cached_entries)` across compaction decisions. A logical entry is one cached token position per compressed layer/head-group, not a physical block. H2O budget is a configuration value, not a measured eviction ratio.

Natural EOS is used. `output-capped` identifies generations stopped by the token cap. LongBench prompts are never truncated. Profiler traces do not provide per-kernel energy, kernel occupancy, or reliable prefill/decode kernel attribution; GPU utilization is also unavailable unless NVML sampling is added separately.

Do not compare energy across GPU types or mix trials, datasets, prompt orders, or cache settings. The `trial_id` and `by_trial` fields keep repeated runs separate.
