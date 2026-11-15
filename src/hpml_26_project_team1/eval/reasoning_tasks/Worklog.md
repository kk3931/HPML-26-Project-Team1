# Worklog: Energy Measurement for KV-Cache Eviction

Tracks changes to this harness (adapted from [VaSE](https://github.com/terarachang/VaSE),
itself adapted from [SeerAttention](https://github.com/microsoft/SeerAttention/tree/main/eval/reasoning_tasks)).
Add a dated entry for every change: what, why, and how it was verified.

## Goal

Measure GPU energy of dense vs. KV-cache eviction methods (VaSE and baselines) across
token budgets, tasks, and models, following VaSE's evaluation structure:

- `parallel_run_hf.py` schedules (run group, data shard) jobs, one `eval_hf.py` process per GPU.
- Each batch is one question repeated `bs` times (`bs == total_run` rollouts, from
  `choose_task_config`); row `j` goes to `run_{run_id+j}/`.
- `summary_results.py` merges shards and writes `overall_summary.txt` per config;
  `aggregate_results.py {task}/{model}` tabulates all configs.

Metrics: total energy, average energy per batch (= per question, all rollouts), J/token,
J per correct answer, with prefill and decode reported separately.

## Plan

| Step | Change | Status |
|---|---|---|
| 1 | `energy_utils.py`: shared `EnergyMonitor` (one per process, JSON-safe results) | Done |
| 2 | `eval_hf.py`: one energy window per batch around the generation path that actually runs | Done |
| 3 | `generation_utils.batch_exist_generate`: split prefill (step 0) and decode (steps 1..N) | Done |
| 4 | Store per-batch energy in `other_info` next to `batch_times`; restore on resume | Done |
| 5 | `summary_results.py`: merge shards, compute metrics, write to `overall_summary.txt` | Done |
| 6 | `aggregate_results.py`: add energy columns | Done |
| 7 | `vase.py`: sweep driver over tasks x methods x budgets for one model | Done |
| 8 | Run the sweeps; commit `results/` | Todo |

## Open decisions

- J/token denominator (decided in step 5): headline = total energy / generated tokens
  (`generate_lens`, same count `summary_results.py` already uses); diagnostics = prefill J per
  prompt token and decode J per decode token.
- First-batch warmup: the first forward pass of each process includes one-time CUDA /
  kernel initialization (~0.4 s, ~30-50 J extra prefill in batch 0). Add an unmeasured
  warmup forward before the batch loop, or accept it (negligible over hundreds of batches)?
- Small test runs: `vase.py --n_examples N` (decided in step 7; applied to generation and
  scoring alike).
- Committing `results/` (decided): commit everything except `completions*.jsonl`
  (`results/.gitignore`). Completions are ~3 bytes per generated token (89% of the first
  sweep's 5.4 MB; ~36 MB per full math config, ~320 MB per task and `max_tokens` for a
  9-config sweep), too large for git. The rest (<1 MB per config) is enough for
  `aggregate_results.py`, `plot.py` and comparing numbers; completions stay on the machine
  that ran the sweep.

## Notes

- Experiments run through `myscripts/{task}/eval_*.sh` -> `parallel_run_hf.py` ->
  `eval_hf.py`. `run_gsm8k.py` (used only by `myscripts/*gsm8k*.sh`) is not part of them;
  it only got the minimal change needed to keep it working.
- `--use_batch_exist` is always passed by `parallel_run_hf.py`, so `batch_exist_generate`
  is the generation path for both dense and eviction. It is required for eviction: it builds
  the `EvictCache` that the patched attention forward (`modified/transformers/modify_forward.py`)
  relies on, and it drops finished sequences from the batch. The `model.generate()` branch
  in `eval_hf.py` is not used.
- Eviction only triggers once `cache length > token_budget`, so `max_tokens` must be well
  above the budgets being swept.
- `bs` is fixed per task (16 for aime/hmmt, 8 for math/gpqa/livecodebench), so energy per
  batch is only comparable within a task; use J/token and J per correct answer across tasks.

## Log

### Import VaSE harness

- Copied `eval/reasoning_tasks` from VaSE at
  `a7a523d8cde1ff9248925c4978ba8ffe7b3630bc`, unmodified, plus VaSE's `LICENSE`.
- Follow-up commit: math scripts (`myscripts/math/eval_attn.sh`, `eval_dense_hf.sh`) set to
  Qwen3-0.6B, `max_tokens=1024`, `limit=50` for a quick test.

### Initial Zeus hooks in `eval_hf.py`

- Added Zeus windows (`infer`, `generate`, `decode`) and `zeus_monitor*.json` outputs.
- Reverted unrelated Black reformatting so the diff only shows functional changes.

Known issues, addressed in later steps:

- The `generate` window wraps `model.generate()`, which never runs (step 2).
- The `decode` window measures detokenization, not the decode phase (steps 2-3).
- Energy is not restored on resume; the `infer` file can be overwritten across run groups (step 4).

### Step 1: `energy_utils.py`

- New `EnergyMonitor(gpu_index)` wrapping `ZeusMonitor`; `begin(name)` / `end(name)`,
  where `end` returns `{"time_s", "gpu_energy_j"}`.
  - `gpu_indices=[args.rank]`: measures the GPU the model runs on (previously always GPU 0).
  - `cpu_indices=[]`: RAPL CPU/DRAM counters are shared by all shard processes, so GPU only.
  - `approx_instant_energy=True`: windows shorter than NVML's counter update (short prefill)
    would otherwise read as 0 J.
  - Created inside `infer()`, not as a module-level global (Zeus warns in subprocesses).
  - Zeus syncs CUDA at `begin`/`end`, so windows cover exactly the GPU work launched inside.
- `eval_hf.py`: uses `EnergyMonitor`; removed `setup_zues_monitor`.
- Tests: `tests/test_energy_utils.py` (fake monitor returning real Zeus `Measurement`s).

Verify:

```bash
python -m pytest tests/test_energy_utils.py -q
python -c "
import torch; from energy_utils import EnergyMonitor
m = EnergyMonitor(0); x = torch.randn(8192, 8192, device='cuda:0')
m.begin('mm')
for _ in range(200): y = x @ x
print(m.end('mm'))"
```

Expect a non-zero `gpu_energy_j`; `0.0` means Zeus cannot read NVML on that machine.
On an A100-40GB: ~11.6 s, ~3.8 kJ (~330 W).

Environment note: `zeus==0.16.0` pulls in `amdsmi`, which breaks `import torch` (2.4) on
NVIDIA-only machines (torch only catches `ModuleNotFoundError`; a broken `amdsmi` raises
`OSError`). Fix: `uv pip uninstall amdsmi` after installing Zeus; Zeus then falls back to
NVIDIA cleanly.

### Step 2: per-batch energy window in `eval_hf.py`

- One `"batch"` window around generation, outside the `use_batch_exist` / `model.generate()`
  branch, so it measures whichever path runs (in practice always `batch_exist_generate`).
  Opened before `begin = time.time()` and closed after `end`, so it covers the same span as
  `batch_times`.
- Per-batch results collected in `batch_energy` and written as
  `{"batch_energy": [{"time_s", "gpu_energy_j"}, ...]}` to `zeus_monitor[_shard{i}].json` in
  every `run_{run_id+j}/` of the batch (shared across the bs rollouts, like `batch_times`).
- Removed the `infer` window and its config-level file (could be overwritten across run
  groups) and the `decode` window (it measured detokenization, not the decode phase).
- Prints `energy in batch: i <J>` after each batch.

Verify (smoke test: 2 math questions x 2 rollouts, Qwen3-0.6B, A100-40GB):

```bash
COMMON="--model_name_or_path Qwen/Qwen3-0.6B --data_name math --batch_size 2 \
  --attention_implementation flash_attention_2 --use_batch_exist --surround_with_messages \
  --run_id 0 --max_tokens 1536 --ex_start_i 0 --ex_end_i 2"
python eval_hf.py $COMMON --rank 0 --sparsity_method dense --output_dir /tmp/energy_smoke/dense
python eval_hf.py $COMMON --rank 1 --sparsity_method eviction --token_budget 512 \
  --residual_length 64 --eviction_mode range_sink_sample_attn --n_large 128 --smooth \
  --output_dir /tmp/energy_smoke/vase
```

| Method | Batch | Window | Energy | Avg power | `batch_times` |
|---|---|---|---|---|---|
| dense | 0 | 51.0 s | 3839 J | 75 W | 50.9 s |
| dense | 1 | 64.7 s | 4909 J | 76 W | 64.7 s |
| VaSE (budget 512) | 0 | 40.4 s | 2704 J | 67 W | 40.4 s |
| VaSE (budget 512) | 1 | 44.9 s | 2984 J | 66 W | 44.9 s |

- Energy files identical across `run_0`/`run_1`; window time matches `batch_times`.
- The VaSE run on `cuda:1` was measured on GPU 1 (`gpu_indices=[args.rank]` works).
- Observation: ~70 W average on a 400 W GPU. A 0.6B model at bs=2 barely loads the GPU (the
  token-by-token loop is launch-bound), so energy is dominated by baseline power and tracks
  wall time. Larger models / batches will load the GPU more; consider measuring idle power
  to report energy above baseline.

### Step 3: prefill / decode / postprocess split

- `generation_utils.batch_exist_generate`: new optional `monitor` and `energy_out` args
  (return value unchanged, so `run_gsm8k.py` still works). When given:
  - `prefill` window: step 0, the forward pass over the full prompt plus sampling the first
    token. Closed right after that sample.
  - `decode` window: steps 1..N, one token per active row. Eviction only happens here
    (`EvictLayer.post_attention_update` only evicts when `n_new == 1`).
  - `prefill_tokens` = rows x prompt length; `decode_tokens` = sum of active rows over decode
    steps (from tensor shapes, no extra GPU sync).
- `eval_hf.py`: the `batch` window now spans generation + `postprocess` (token counting and
  `tokenizer.batch_decode`); file writes stay outside since they save the measurement.
  Per-batch record: `{time_s, gpu_energy_j, prefill, decode, postprocess, prefill_tokens,
  decode_tokens}`.
- Tests: `tests/test_generation_utils.py`, a fake LM that predicts last token + 1 so rows hit
  EOS at known steps (exercises batch shrinking), and a recording monitor that checks window
  order, token counts, the all-finish-at-step-0 edge case, and that output is unchanged
  without a monitor. Mutating the window boundary or the token count fails the tests.

Verify: `python -m pytest tests/ -q` (CPU is enough), then the step 2 smoke-test commands.

| Method | Batch | Total | Prefill | Decode | Postprocess | Decode tokens |
|---|---|---|---|---|---|---|
| dense | 0 | 4758 J / 57.3 s | 49.9 J / 0.46 s | 4708 J / 56.8 s | 0.4 J | 2406 |
| dense | 1 | 5400 J / 64.4 s | 4.4 J / 0.05 s | 5392 J / 64.4 s | 0.4 J | 2802 |
| VaSE (budget 512) | 0 | 2389 J / 34.9 s | 30.8 J / 0.45 s | 2359 J / 34.4 s | 0.3 J | 2020 |
| VaSE (budget 512) | 1 | 3066 J / 44.9 s | 7.0 J / 0.04 s | 3052 J / 44.9 s | 6.9 J | 2802 |

- Phases sum to the batch total within 3 J.
- `decode_tokens` reconciles with `generate_lens`: generated = first token per row (from
  prefill) + decode steps - EOS tokens (not counted in `generate_lens`). Batch 0 ended on EOS:
  2 + 2406 - 2 = 2406; batch 1 hit `max_tokens`: 2 + 2802 = 2804.
- Batch 0 prefill is ~10x batch 1 despite a shorter prompt: one-time CUDA / kernel
  initialization on the first forward (see open decisions).
- Short windows (ms) are noisy: VaSE batch 1 postprocess reads 6.9 J in 4 ms (~1.7 kW), i.e.
  it caught an NVML energy-counter update. Counter quantization moves a few joules between
  adjacent windows; totals stay correct. Interpret per-batch prefill/postprocess energy only
  in aggregate.
- Same decode tokens in batch 1 (both hit `max_tokens`): VaSE decode 3052 J / 44.9 s vs dense
  5392 J / 64.4 s. Only 2 questions; not a result yet.

### Step 4: energy in `other_info`, restored on resume

- `eval_hf.py` writes `batch_energy` into `other_info[_shard{i}].json` next to
  `generate_lens` and `batch_times`; the separate `zeus_monitor*.json` files are gone.
- `my_utils.get_ckpt_start_i` now returns `(start_i, generate_lens, batch_times,
  batch_energy)`. Like `batch_times`, energy is read from `run_{run_id}` only (shared across
  the bs-group). Resuming an output dir written before energy measurement raises a
  `ValueError` instead of silently recording energy for only the new batches.
- `run_gsm8k.py`: updated for the 4-tuple (`start_i, _, _, _ = ...`).
- Not yet handled: `summary_results.merge_shard_files` rebuilds `other_info.json` from
  `generate_lens` and `batch_times` only, dropping `batch_energy` when merging shards
  (multi-GPU). Fixed in step 5; single-GPU runs do not merge.
- Tests: `tests/test_my_utils.py` (fresh dir, resume, second run group, shard filenames,
  pre-energy dir fails). Breaking the restore fails 3 of 5.

Verify: `python -m pytest tests/ -q` (16 tests), then a kill-and-resume run:
dense, 3 math questions x 2 rollouts, `max_tokens 768`, killed after batch 0 was written,
restarted with the same arguments.

- Restarted at `ex-1`; both `run_0`/`run_1` end with 3 completions and 3 entries in
  `batch_times`, `batch_energy`, `generate_lens`.
- Batch 0 energy and time preserved exactly across the kill; energies 2142 / 1970 / 2141 J.

### Steps 5-6: energy metrics in `summary_results.py` and `aggregate_results.py`

- `energy_utils.summarize_energy(batch_energy, generated_tokens, n_correct)`: totals and
  ratios from per-batch records. `format_energy_summary()` renders them as the
  `ENERGY_SUMMARY_LINES` labels. Missing phases (e.g. `model.generate()` path) and zero
  denominators give `N/A`.
- `summary_results.py`:
  - `merge_shard_files` also merges `batch_energy` in shard order (numeric, so it stays
    aligned with completions); if any shard lacks it, the merged file omits it.
  - Energy is read once per bs-group (`run_0, run_bs, ...`), like `batch_times`.
  - `--limit` applies to energy: batch `b` of a group is question `b`, so `[:limit]` keeps
    energy, generated tokens, and correctness on the same questions. (VaSE's existing time /
    length metrics still cover all generated questions; unchanged.)
  - Writes to `overall_summary.txt`:

    | Label | Definition |
    |---|---|
    | Energy batches | number of batches (questions x run groups) |
    | Total / Prefill / Decode / Postprocess energy (kJ) | sums over batches |
    | Avg energy per batch (J) | total / batches (= per question, all its rollouts) |
    | Avg power (W) | total energy / total measured time |
    | Energy per token (J) | total / generated tokens (`generate_lens`, all rollouts) |
    | Prefill energy per prompt token (J) | prefill / (rows x prompt length) |
    | Decode energy per decode token (J) | decode / decode-step tokens |
    | Energy per correct answer (J) | total / correct answers (all rollouts) |

- `aggregate_results.py`: new columns `kJ`, `Pre kJ`, `Dec kJ`, `J/batch`, `J/tok`,
  `J/correct`, `Avg W`; `N/A` for summaries without energy. Stays standalone (no Zeus
  import); it matches labels in `ENERGY_COLUMNS`, so keep them in sync with
  `ENERGY_SUMMARY_LINES`.
- Tests: summarize/format math, shard merge order and missing-energy shards, and an
  end-to-end `aggregate_results.py` run on summaries produced by `format_energy_summary`
  (catches label drift). Breaking J/token, the merge, or a label each fails a test. 24 total.

Verify (end to end): 2 math questions x 8 rollouts (math's `bs`), Qwen3-0.6B, dense and
VaSE budget 512, sharded output (`--ex_end_i 2`), then
`summary_results.py --limit 2 --total_run 8` and `aggregate_results.py math/Qwen3-0.6B`:

| Method | Acc | Avg len | kJ | Pre kJ | Dec kJ | J/batch | J/tok | J/correct | Avg W |
|---|---|---|---|---|---|---|---|---|---|
| dense | 50.00% | 1281 | 10.347 | 0.050 | 10.296 | 5173.3 | 0.5046 | 1293.3 | 105.2 |
| VaSE (budget 512) | 50.00% | 1174 | 7.287 | 0.038 | 7.249 | 3643.5 | 0.3880 | 910.9 | 68.5 |

All values match a hand computation from the raw shard files and `total_is_correct_arr.npy`
(dense 20503 generated tokens, VaSE 18779; 8/16 correct each). 2 questions only: a pipeline
check, not a result.

### Step 7: `vase.py` sweep driver

`vase.py` replaces the per-task `myscripts/*.sh` for our experiments: one model, sweeping
tasks x methods x budgets. Each (task, method, budget) is one `parallel_run_hf.py` call
(one per budget because `n_large` scales with the budget).

```bash
python vase.py --model Qwen/Qwen3-0.6B --tasks math --budgets 512,1024 --n_examples 2 --dry_run
```

| Flag | Default | Notes |
|---|---|---|
| `--model` | required | one model per invocation |
| `--tasks` | `math` | `bs` / rollouts from `choose_task_config` |
| `--methods` | `dense,range_sink_sample_attn,cur_resample_gauss` | VASE-ATTNV + VASE-DKV; also `attn` (SnapKV), `attn_rkv` (R-KV), `cur_fixed_gauss` (CurDKV) |
| `--budgets` | VaSE per-task (math 1024; gpqa, livecodebench 2048; aime25/26, hmmt 4096) | ignored for dense |
| `--n_large` | `budget // 4` (VaSE) | `range_sink_sample_attn` only |
| `--rkv_lambda` | `0.5` | `attn_rkv` only |
| `--residual_length` | `64` | |
| `--max_tokens` | `32768` | >= every budget; budget = `max_tokens` is the no-eviction control |
| `--n_examples` | all | first n questions, generation and scoring |
| `--num_gpus` | `1` | |
| `--zeus` | off | measure GPU energy (see the `--zeus` entry below) |
| `--output_root` | `results/` (in this directory; committed, not gitignored) | |
| `--dry_run` | off | print commands only |

`--smooth` is set for attention-scored modes (`attn`, `attn_rkv`, `range_sink_sample_attn`),
as in VaSE's scripts. Invalid settings (budget >= `max_tokens`, budget not a multiple of
`residual_length`, bad `n_large`, unknown task / method) fail before anything runs.
vLLM is out of scope: VaSE uses it only for dense; eviction needs the patched HF attention.

Output per config, `results/{task}/{model}/max_tokens_{N}/{method}/{task}_bs{bs}_{config}/`
(`max_tokens_{N}` added later, see "Results layout" below):

| File | Content |
|---|---|
| `config.json` | generation params + provenance (git commit, dirty flag, GPU, UTC time); a resumed run with different params raises |
| `run_{k}/` | per-rollout `completions*.jsonl`, `other_info*.json` (lens, times, energy), `summary.txt` |
| `overall_summary.txt` | human-readable; parsed by `aggregate_results.py` |
| `metrics.json` | accuracy (mean, per run), lengths, time, all energy metrics |
| `per_question.jsonl` | per (run group, question): energy record with phases and tokens, plus correctness and generated length of each rollout |
| `total_is_correct_arr.npy` | runs x questions correctness |

Supporting changes:

- `parallel_run_hf.py` (VaSE behavior unchanged when `--n_examples` is not given):
  - `--n_examples` caps generation; VaSE's `--limit` stays scoring-only. With both, scoring
    is capped at the generated questions (`scoring_limit`; `limit > n_examples` used to make
    `summary_results.py` fail its length assertion).
  - The question range is passed to `eval_hf.py` when sharding (VaSE) or with
    `--n_examples` (otherwise a single-GPU run would generate the whole dataset).
  - Writes `config.json`; uses `sys.executable` instead of a bare `python` for `eval_hf.py` /
    `summary_results.py` (a non-activated venv silently fell back to the system Python).
- `my_utils.write_run_config`; `summary_results.py` writes `metrics.json` and
  `per_question.jsonl`.
- Tests: `tests/test_vase.py` (defaults, per-task budgets, budget sweep, mode flags,
  validation), `tests/test_parallel_run_hf.py` (`scoring_limit`), `write_run_config`,
  per-question rows. 47 total.

Verify: `python -m pytest tests/ -q`, then

```bash
python vase.py --model Qwen/Qwen3-0.6B --tasks math --budgets 512,1024 --n_examples 2 \
  --max_tokens 2048 --output_root /tmp/vase_e2e
python aggregate_results.py /tmp/vase_e2e/math/Qwen3-0.6B
```

| Config | Acc | Avg len | kJ | J/batch | J/tok | J/correct | Avg W |
|---|---|---|---|---|---|---|---|
| dense | 56.25% | 1584 | 15.200 | 7600.2 | 0.6000 | 1688.9 | 104.5 |
| VaSE budget 1024 | 56.25% | 1458 | 10.165 | 5082.7 | 0.4359 | 1129.5 | 99.9 |
| VaSE budget 512 | 56.25% | 1513 | 11.652 | 5826.0 | 0.4813 | 1294.7 | 91.4 |

3 configs in ~7 min on one A100 (2 questions x 8 rollouts each). Re-running the same command
skips completed configs (`Already completed`) and only re-summarizes.

Run long sweeps inside `tmux` (or `nohup ... < /dev/null`): in one test over a plain SSH
session the work finished in 7 min but the session stayed open until it timed out; the same
runs detached from the terminal exited immediately after finishing.

### `--zeus` flag: energy measurement is opt-in

Energy was always measured (and Zeus always required). Now it is off by default, matching
VaSE's original behavior; pass `--zeus` to `vase.py` (passed through `parallel_run_hf.py` to
`eval_hf.py`).

```bash
python vase.py --model Qwen/Qwen3-0.6B --tasks math --n_examples 4 --zeus
```

- `eval_hf.py --zeus`: creates the `EnergyMonitor`; without it the monitor is `None`, no
  windows are opened, `batch_exist_generate` gets `monitor=None` (unchanged generation), and
  `other_info` has no `batch_energy`.
- `energy_utils.py`: Zeus import is optional, so `summary_results.py` / `aggregate_results.py`
  run without Zeus installed; `EnergyMonitor` raises a clear `ImportError` if Zeus is missing.
- `get_ckpt_start_i(zeus=...)`: only `--zeus` runs require (and restore) energy
  on resume.
- Naming: the switch is `zeus` everywhere (`--zeus`, `args.zeus`, `config.json`,
  `get_ckpt_start_i(zeus=)`); the measuring object is `monitor` (an `EnergyMonitor`, or `None`
  when off), checked as `if monitor:`. `ZeusMonitor` appears only inside `energy_utils.py`.
- `config.json` records `zeus`, so resuming a config dir with the other setting fails
  before any generation (no mixing of measured and unmeasured batches).
- Without `--zeus`: energy lines in `overall_summary.txt` are skipped, energy columns in
  `aggregate_results.py` show `N/A`, `metrics.json` has `"energy": null`, `per_question.jsonl`
  has `"energy": null`.
- Tests: pass-through in `vase.py`, resume with energy off, missing-Zeus error. 50 total.

Verify (GPU, dense + VaSE budget 512, 1 math question x 8 rollouts, run once without and once
with `--zeus`): without it, no energy in any output and `N/A` columns; with it, 3.283 kJ dense
/ 2.845 kJ VaSE. Re-running the no-zeus results dir with `--zeus` raised the `config.json`
mismatch error and launched nothing.

### First sweep and two fixes: no-eviction control, `git_dirty`

First sweep (`ffb83e4`): Qwen3-0.6B, math, 10 questions x 8 rollouts, `max_tokens 4096`,
dense + VaSE at budgets 512 / 1024 / 2048, `--zeus`.

| Config | Acc | Rollouts past budget | Rollouts hitting `max_tokens` | Decode J/tok | J/correct |
|---|---|---|---|---|---|
| dense | 72.5% | n/a | 23/80 | 0.735 | 2348 |
| VaSE 512 | 62.5% | 80/80 | 38/80 | 0.425 | 1728 |
| VaSE 1024 | 67.5% | 69/80 | 23/80 | 0.503 | 1738 |
| VaSE 2048 | 73.8% | 40/80 | 23/80 | 0.500 | 1549 |

Observations:

- Eviction only acts on rollouts whose cache grows past the budget. Dense decode cost per
  token grows with length (~0.50-0.56 J/tok for ~1.3k-token batches, 0.73-0.95 J/tok at
  4096); at budget 512 it stays ~0.40-0.48 J/tok regardless of length.
- Confound: on the 4 questions where no rollout passed 2048 (no eviction at budget 2048),
  the eviction path still used ~14% less decode energy per token than dense (0.46 vs
  0.54 J/tok; 4.9 vs 5.6 ms/tok). Dense uses HF `DynamicCache` (concatenates every step) and
  HF flash attention; the eviction path uses a pre-allocated cache and fused
  `flash_attn_with_kvcache`. Dense vs. VaSE therefore mixes eviction with cache
  implementation.
- At budget 512, rollouts ran longer and hit `max_tokens` more often (38/80 vs 23/80 for
  dense; avg length 2539 vs 2315), and accuracy was lower. The budget does not set length
  (that is `max_tokens` / EOS), but eviction changes what context the model sees, which can
  change when it emits EOS; a plausible mechanism is lost context making it harder to finish.
  Not established: 10 questions, correlated rollouts, and per question it goes both ways.
  If it holds, the lowest J/token does not give the lowest J/correct.
- `max_tokens 4096` truncated 29% of dense rollouts; too short for a budget study.
- 10 questions: accuracy differences of 5-10 points are within noise.

Fixes:

- No-eviction control: `vase.py` now accepts budget = `max_tokens` (still rejects larger).
  With it, eviction can never trigger (the cache reaches at most `max_tokens - 1`), while
  everything else stays on VaSE's code path. Use it as the baseline for the eviction effect;
  dense -> control measures the cache implementation. Include it in every sweep, e.g.
  `--budgets 512,1024,2048,8192 --max_tokens 8192`. In tables it appears as the VaSE config
  with `budget={max_tokens}`; its `n_large` is unused. Budgets between the largest real budget
  and `max_tokens` still evict on long rollouts.
- `git_dirty` in `config.json` now checks code only:
  `git status --porcelain -- . ':(exclude)results' ':(exclude)*.log'` in the harness dir.
  Previously any run output (e.g. a `tee` log, earlier configs' `results/`) marked every run
  dirty; the first sweep's configs all say `git_dirty: true` although the code was clean at
  `ffb83e4`.
- Tests: budget = `max_tokens` accepted, > rejected; `git_dirty` false with only outputs
  present, true with modified or new code files (temporary git repo). 54 total.

### Results layout: `max_tokens` in the path

A second sweep with `--max_tokens 8192` mapped to the same config dirs as the first (4096)
sweep, because the config dir name (e.g. `math_bs8_dense`) does not encode `max_tokens`.
The `config.json` check refused it; without that check, resume would have skipped the
"completed" questions and reported 4096-token results as 8192.

- `vase.py` now writes to
  `{output_root}/{task}/{model}/max_tokens_{N}/{method}/{task}_bs{bs}_{config}/`.
  Sweeps that differ only in methods or budgets still share (and resume) directories; sweeps
  with different `max_tokens` never do.
- Summarize one generation length at a time:
  `python aggregate_results.py results/math/Qwen3-0.6B/max_tokens_4096`.
- First sweep moved to `results/math/Qwen3-0.6B/max_tokens_4096/` (aggregates unchanged; a
  4096 `vase.py` run maps to the same dirs).
- Other settings not in the dir name (`n_examples`, `residual_length`) are still caught only by
  the `config.json` check; use a separate `--output_root` if you vary them.
- Test: different `max_tokens` never share directories. 55 total.

### Default methods: both VaSE variants

`vase.py --methods` now defaults to `dense,range_sink_sample_attn,cur_resample_gauss`.

| `--methods` value | Paper name | Paper result (Qwen3-4B, `tables/results.md`) |
|---|---|---|
| `range_sink_sample_attn` | VASE-ATTNV | best on AIME25/26, HMMT25, LCB |
| `cur_resample_gauss` | VASE-DKV | best on MATH (all three models) |
| `cur_fixed_gauss` | CurDKV | baseline |
| `attn_rkv` | R-KV | baseline; best on GPQA-D |
| `attn` | SnapKV | baseline |

VASE-DKV = `cur_resample_gauss` follows the "CurDKV/VASE-DKV: fixed/resampled" order in
`repo_walkthrough.md` (and the "stochastic" in VaSE: a new random projection per eviction);
the repo does not state it explicitly. DKV runs without `--smooth` / `n_large`, as in VaSE's
scripts. Its scoring needs no query buffer or attention scores, so its eviction overhead may
be lower than ATTNV's; not measured yet.

### Before a large sweep: check GPU memory at the target `max_tokens`

Run dense (and the no-eviction control, budget = `max_tokens`) at the longest planned
`max_tokens` on 1 question per task first, to see how much GPU memory it needs. Both keep the
full KV cache:

| `max_tokens` | math / gpqa / LCB (8 rollouts) | aime / hmmt (16 rollouts) |
|---|---|---|
| 8192 | 7.5 GB | 15 GB |
| 16384 | 15 GB | 30 GB |
| 32768 (VaSE default) | 30 GB | 60 GB (does not fit a 40 GB A100) |

- Estimate for Qwen3-0.6B: 2 (K, V) x 28 layers x 8 KV heads x 128 head dim x 2 bytes
  ~ 115 KB per token per rollout; a lower bound, larger models need more (Qwen3-4B ~30% more).
- Dense uses HF `DynamicCache`, which allocates a larger tensor every step; a dense math run
  at 8192 (bs 8) showed 32.9 GB on the GPU in `nvidia-smi` vs. a 7.5 GB estimate (reserved,
  not necessarily in use), so fragmentation can make dense run out of memory before the table
  says.
- The control pre-allocates the full cache (`budget + 64` tokens per rollout) up front, so it
  always uses its maximum, even for short answers.
- VaSE's 32768 likely assumes 80 GB GPUs; on 40 GB A100s, 8192-16384 is the realistic range.

```bash
python vase.py --model Qwen/Qwen3-0.6B --tasks math,gpqa,aime25,hmmt --methods dense,range_sink_sample_attn \
  --budgets 16384 --max_tokens 16384 --n_examples 1 --output_root /tmp/memcheck
```

Other open items before a large sweep:

- Commit code first, so `config.json` records a clean commit (`git_dirty: false`).
- LiveCodeBench: upstream `parallel_run_hf.py` skips `summary_results.py` for it, so it gets
  no summary, metrics, or energy table. Leave it out until that is enabled and tested.
- gpqa / aime / hmmt not yet run end to end through `vase.py` (only math); multi-GPU
  (`--num_gpus > 1`) not yet run on real GPUs.
- No fixed seed (upstream `eval_hf.py` imports `set_seed` but never calls it): reruns are not
  reproducible token for token.

### `plot.py`: sweep figures

```bash
python plot.py                     # all finished configs under results/ -> results/figures/
python plot.py --results results/math/Qwen3-0.6B/max_tokens_8192 --out /tmp/fig
```

Reads `config.json`, `metrics.json`, `per_question.jsonl` (no text parsing). Per
(model, max_tokens), columns = tasks:

| File | Content |
|---|---|
| `{model}__max_tokens_{N}__budget_sweep.png` | accuracy, J/correct, J/token vs. budget (log2), a line per eviction method; dense dashed; no-eviction control (budget = `max_tokens`) circled and labeled "no evict" |
| `{model}__max_tokens_{N}__acc_vs_energy.png` | accuracy vs. energy per question (all rollouts), points labeled by budget; dense as a star |
| `{model}__max_tokens_{N}__decode_cost.png` | per question: decode J/token vs. longest sequence in the batch (the length effect eviction removes) |

- Accuracy error bars: standard error over questions (rollouts of one question are
  correlated, so questions are the independent samples); dense shown as a band.
- Energy figures only when the runs used `--zeus`; configs without `metrics.json` (running or
  failed) are skipped; warns if a task mixes configs with different numbers of questions.
- Methods use the paper names (Dense (HF), VASE-ATTNV, VASE-DKV, CurDKV, R-KV, SnapKV).
- Figure title: model, `max_tokens`, GPU, and a note on how to read the figure; panel titles:
  `{task}: {questions} questions x {rollouts} rollouts` (warns if configs of a task differ).
  Saved with constrained layout and `bbox_inches="tight"` so titles are not cut off.
- Tests: `tests/test_plot.py` (SE over questions, method / budget / control parsing,
  unfinished configs skipped, one figure set per model and max_tokens, no energy figures
  without energy, panel titles). 62 total.

### `log_wandb.py`: W&B dashboards

Uploads finished configs from `results/` after the run: one run per config (config,
`metrics.json` summary, per-question history and table), grouped by `{model}/max_tokens_{N}`,
plus one run with the `plot.py` figures. Uploads results only (no code, git, hostname, command
line, or system stats). Already-uploaded configs are skipped; `--overwrite` replaces them;
`--offline DIR` writes the runs locally to inspect what would be uploaded.

Sharing: set the project's visibility on its W&B page (Overview -> Edit). Team = team members
only; Public = anyone with the URL. A Report in a Team project can be shared as a view-only
link (anyone holding the link can view). Personal projects cannot be shared; use a team.

### Commands: sweep -> aggregate -> plot -> W&B

```bash
cd src/hpml_26_project_team1/eval/reasoning_tasks   # in the Python 3.11 eval venv (with zeus)

# 0. GPU memory check at the target max_tokens (1 question; see "Before a large sweep")
python vase.py --model Qwen/Qwen3-0.6B --tasks math --methods dense,range_sink_sample_attn \
  --budgets 8192 --max_tokens 8192 --n_examples 1 --zeus --output_root /tmp/memcheck

# 1. Sweep, inside tmux. Budget = max_tokens is the no-eviction control. Re-running resumes.
tmux new -s sweep
python vase.py --model Qwen/Qwen3-0.6B --tasks math --budgets 512,1024,2048,8192 \
  --max_tokens 8192 --n_examples 10 --zeus --dry_run        # preview, then drop --dry_run
python vase.py --model Qwen/Qwen3-0.6B --tasks math --budgets 512,1024,2048,8192 \
  --max_tokens 8192 --n_examples 10 --zeus 2>&1 | tee sweep.log

# 2. Aggregate (one max_tokens at a time)
python aggregate_results.py results/math/Qwen3-0.6B/max_tokens_8192

# 3. Plot (all of results/ -> results/figures/)
python plot.py

# 4. W&B, one-time setup: join or create the W&B team; key goes to ~/.netrc, never the repo
uvx wandb login

# 5. Upload (any machine with the repo's results/). --no-project: a plain env, not the repo's
#    pyproject (vLLM). Current wandb has no wheel for old-glibc Linux (e.g. Amazon Linux 2).
uv run --no-project --with wandb --with matplotlib python log_wandb.py --entity TEAM --project HPML_Team_1 --dry_run
uv run --no-project --with wandb --with matplotlib python log_wandb.py --entity TEAM --project HPML_Team_1
# then set the project's visibility on its W&B page
```
