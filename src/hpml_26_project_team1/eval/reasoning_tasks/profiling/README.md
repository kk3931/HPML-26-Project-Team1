# Decode-loop profiling

Evidence for each decode-loop optimization (`impls.py`): profiles, an output-equivalence check
against `baseline`, and a comparison table.

| File | Purpose |
|---|---|
| `profile_decode.py` | timing + Perfetto traces for one (impl, task, config) |
| `check_equivalence.py` | same outputs as baseline: teacher-forced logits + seeded sampling |
| `compare.py` | `RESULTS.md`: one table per task, a row per (config, impl), speedup vs. baseline |
| `device.txt` | cuda-samples `deviceQuery` output for the GPU box |

Outputs: `profiling/{impl}/{task}_{config}/` with `summary.json`, `start.json.gz`,
`steady.json.gz`, `sync_sources.txt`, `equivalence.json`. Open the `.json.gz` traces at
https://ui.perfetto.dev ("Open trace file"; processed locally in the browser).

## Method

- Setup: Qwen3-0.6B, bf16, flash-attention 2; one fixed question (index 0) of math or GPQA,
  expanded to the task's 8 rollouts, sampled with a fixed seed through `batch_exist_generate`
  with the eviction cache (`--max_new_tokens 1536`).
- Configs: VASE-ATTNV and VASE-DKV, each at budget 1024 and as its no-eviction control
  (`--budget control`: budget above prompt + generation, same code path, never evicts).
- Timing (unprofiled, `--repeats 3` after one warmup run): CUDA events at the start of every
  forward. Event times are GPU-timeline durations, so they stay correct when the CPU runs ahead
  of the GPU (an impl without per-step synchronization). Reported: steady-window ms per decode
  step, mean decode ms per step, prefill ms, decode tokens/s, wall time, peak memory.
- Traces (no stacks or shapes: both add CPU overhead, which is what is measured):
  - start: tokenization, prefill, first 16 decode steps;
  - steady: 64 decode steps from step 1100 (the cache is past the 1024 budget, so the window
    contains the eviction that runs every 64 steps); the profiler starts one step early so its
    start-up cost is outside the window, and steps are selected by an index marker.
- Trace metrics per steady step: GPU busy (union of kernel / memcpy time, each attributed to
  the decode step that launched it via correlation ids), kernel launches, synchronizations
  (`cudaStreamSynchronize` / `cudaDeviceSynchronize` / `cudaEventSynchronize`), `.item()` calls,
  device-to-host copies, CPU time of `forward` / `sample` / `batch_shrink`, eviction GPU / CPU time.
  GPU-busy fraction = GPU busy ms / unprofiled step ms.
- Named spans in the code (`torch.profiler.record_function`): `prefill`, `decode_step`,
  `forward`, `sample`, `batch_shrink`, `evict`; `tokenize` in the start trace.
- `sync_sources.txt`: an extra 8-step trace with Python stacks, grouping synchronizing ops by
  call site (stack capture slows the CPU, so it is not used for timing).

## Run (one GPU per process)

```bash
cd eval/reasoning_tasks
for cfg in "range_sink_sample_attn 1024" "range_sink_sample_attn control" "cur_resample_gauss 1024" "cur_resample_gauss control"; do
  set -- $cfg
  python profiling/profile_decode.py --impl baseline --task math --mode $1 --budget $2
done
python profiling/check_equivalence.py --impl nosync --task math --mode range_sink_sample_attn --budget 1024
python profiling/compare.py
```
