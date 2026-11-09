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
- Committing `results/`: completions are most of the size (~12 KB per rollout at ~1.5k
  tokens; full runs at up to 32k tokens could reach hundreds of MB per config). Commit
  everything, or keep `completions*.jsonl` out of git (the metrics, per-question data, and
  energy do not need them)? Decide before the first full sweep is committed.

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
| `--methods` | `dense,range_sink_sample_attn` | also `attn`, `attn_rkv`, `cur_fixed_gauss`, `cur_resample_gauss` |
| `--budgets` | VaSE per-task (math 1024; gpqa, livecodebench 2048; aime25/26, hmmt 4096) | ignored for dense |
| `--n_large` | `budget // 4` (VaSE) | `range_sink_sample_attn` only |
| `--rkv_lambda` | `0.5` | `attn_rkv` only |
| `--residual_length` | `64` | |
| `--max_tokens` | `32768` | must exceed every budget |
| `--n_examples` | all | first n questions, generation and scoring |
| `--num_gpus` | `1` | |
| `--zeus` | off | measure GPU energy (see the `--zeus` entry below) |
| `--output_root` | `results/` (in this directory; committed, not gitignored) | |
| `--dry_run` | off | print commands only |

`--smooth` is set for attention-scored modes (`attn`, `attn_rkv`, `range_sink_sample_attn`),
as in VaSE's scripts. Invalid settings (budget >= `max_tokens`, budget not a multiple of
`residual_length`, bad `n_large`, unknown task / method) fail before anything runs.
vLLM is out of scope: VaSE uses it only for dense; eviction needs the patched HF attention.

Output per config, `results/{task}/{model}/{method}/{task}_bs{bs}_{config}/`:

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
