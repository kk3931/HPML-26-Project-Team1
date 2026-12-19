# Running the sweep: setup, `orchestrate.py`, harnesses and GCP deployment

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv
uv sync                                           # create .venv and install dependencies
source .venv/bin/activate                         # activate venv
```

Add dependencies with `uv add <package>`, and commit `pyproject.toml` and `uv.lock`.

This one env runs both projects: `scissorhands-kv/` and the VaSE harness in
`src/hpml_26_project_team1/eval/reasoning_tasks/` (its `requirements.txt` is kept only for reference).
On Linux, `flash-attn` is built against the installed torch the first time you run `uv sync`. That
needs the CUDA toolkit (`nvcc`) and takes a while. Build it once on the GPU machine.

## One sweep over all harnesses: `orchestrate.py`

`orchestrate.py` runs every job of the three harnesses (scissorhands-kv, VaSE and H2O) as one sweep on a pool of GPUs. Each job runs on one
GPU, and the longest jobs start first. The sweep is defined in `configs/full.toml`:

- **Models:** Qwen3-0.6B, 4B and 14B.
- **Tasks:** `longbench_v2`, `planted` (needle in a haystack), `math500`, `gsm8k`, `gpqa`, `aime25`, `aime26`, `hmmt`.
- **KV budgets:** 512, 1024, 2048 and 4096 tokens per head.
- **scissorhands-kv methods:** full cache, and the scissorhands, random and recent policies.
- **VaSE methods:** dense, and VASE-ATTNV, VASE-DKV, CurDKV, R-KV and SnapKV, each also run at a no-eviction control budget.
- **H2O methods** (`baselines/h2o`, from the `djd2196` branch): dense, and H2O heavy-hitter eviction. H2O runs every task, from the same question files as the other two harnesses.
- **LRU methods** (`lru-kv`, from the `vtk2106` branch): full cache, `lru` (evict the token whose last above-average attention is oldest), and `lru_pq` (LRU with span pooling, plus question-aware scoring on long documents); `recent` is also available. Settings are in the configs' `[lru]` section. LRU runs math500, longbench_v2 and planted only (it has no runner for the other tasks), from the same question files, with one greedy answer per question like scissorhands-kv. Its rows go to `lru/{model}/{task}/{method}_b{budget}.jsonl` and into the combined table as harness `lru`, against its own `full`. It has no needle-at-end or graph-count measurement, so those columns are blank.

That is 1,137 jobs, 120 of them H2O and 81 LRU. The `--dry_run` estimate is about 5,800 GPU-hours, roughly 34 days on 7 GPUs.

**The sweep we run is `configs/qwen3_0.6b.toml`.** It uses one model, Qwen3-0.6B, and four tasks that
don't overlap: `planted`, `math500`, `gpqa` and `aime26`. It keeps every method and budget. That is 194
jobs (20 of them H2O, 18 LRU), about 260 GPU-hours by `--dry_run`'s estimate, roughly 1.5 days on 7 GPUs. The config file says why the other four tasks
were left out.

Run these from the repo root on the GPU machine, inside tmux:

```bash
C=configs/qwen3_0.6b.toml
uv run python orchestrate.py --config $C --prepare    # download the model and datasets, build the planted set, export VaSE's tasks, set up the H2O env
uv run python orchestrate.py --config $C --dry_run    # job table, what's already done, time estimate
uv run python orchestrate.py --config $C --n_examples 2 --results_root sweep_results/smoke  # smoke test
uv run python orchestrate.py --config $C              # the sweep -> sweep_results/qwen3_0.6b/
uv run python orchestrate.py --config $C --aggregate  # rebuild combined.csv / combined.md only
```

Leave out `--config` to run the full sweep in `configs/full.toml`.

- **Filters:** `--filter` takes `harness=`, `model=`, `task=`, `method=` and `budget=`. Separate terms with commas, and alternative values with `|`, e.g. `task=math500|gsm8k`.
- **GPUs:** `--gpus 1,2,3` overrides the config. GPU 0 is left out by default because it reads high on energy (VaSE `Findings.md`, finding 8).
- **Same GPU for a comparison:** GPUs of one model still differ in energy for the same work, so each comparison group (one harness's methods and budgets for one model and task) keeps to the GPU its first job ran on. A free GPU takes a job of its own group first, then starts a group that has no GPU yet, and only then takes another group's job, so no GPU sits idle. Before the first job, the orchestrator measures each GPU's idle power and its energy for a fixed reference workload (`work_iters`) into `gpu_idle.json`. Every harness's dynamic energy subtracts that idle power; when the file has no reading for one of a model and task's scissorhands-kv configs, all of them use their jobs' own idle readings, so a config and its baseline subtract idle power read the same way. When a config still ran on a different GPU from its baseline, `dyn_energy_saved_pct` divides each side's energy by its GPU's factor (`gpu_energy_factor`, the GPU's reference-work energy over the median GPU's), and `combined.md` marks it with †. The reference workload mixes matmuls and memory copies, so the correction is approximate; `same_gpu_as_baseline` says which rows rely on it.
- **Resume:** to resume a stopped sweep, run the same command again. Finished jobs are skipped. scissorhands-kv and VaSE resume half-done jobs; H2O writes its file at the end, so a stopped H2O job starts over. A sweep won't start over results its jobs made with other settings (scissorhands-kv `cuda_graph`, VaSE `rollouts` or `greedy`): it lists them and stops, and `--dry_run` marks those jobs `stale`. Give the sweep another `results_root`, or move them away.
- **Failures:** a failed job is retried `retries` times (default 1). After that it is reported and the sweep moves on.
- **Logs and state:** each job's output goes to `logs/<job>.log` under the results root. `state.jsonl` records every attempt: GPU, return code and times.
- **Combined table:** at the end, `combine_results.py` writes `combined.csv` and `combined.md`. They have one row per (model, task, harness, method, budget), and every harness fills the same columns (H2O leaves the needle and kept-position columns blank; see below):
  - Accuracy, and its standard error over questions (`accuracy_se`; a question's score is the mean of its answers).
  - GPU energy: total J per answer; dynamic J per answer and per correct answer (dynamic = total minus idle power × time); dynamic prefill and decode J per answer; idle power.
  - Time per answer, split into prefill (the prompt and the first token) and decode, and generated tokens.
  - KV cache: tokens seen (prompt + generated), peak tokens held per head, % evicted, and `peak_kv_mb_per_answer`: the peak tokens × the model's KV bytes per token per head (K and V, every layer and KV head, bf16). It is the cache one answer needed at its peak, so unlike `peak_gpu_mb` it compares across harnesses. Use it, not the budget, to compare cache size: the harnesses evict on different schedules, so the same budget doesn't give the same peak.
  - `peak_gpu_mb`: the most GPU memory allocated while generating (weights, KV cache and activations), measured in both harnesses. scissorhands-kv holds one answer at a time and VaSE a batch of rollouts, so compare it within a harness.
  - Eviction: time spent evicting per answer (all layers).
  - Planted needle: `needle_seen_end`, the share of (layer, KV head) pairs whose cache still held the planted fact when the answer's last token was produced.
  - `kept_by_position`: the share of each tenth of the sequence still cached at the end, as 10 values (a JSON list in the csv; `combined.md` shows the first and last tenth).
  - `truncated_pct`: the share of answers cut off at the generation limit, with no final answer. Eviction can make a model ramble, which costs energy and accuracy.
  - Comparison with the harness's no-eviction baseline (scissorhands-kv: full, VaSE and H2O: dense) for the same model and task, question by question:
    - `acc_delta`: accuracy minus the baseline's, over the questions both answered.
    - `acc_delta_se`: its paired standard error. Both configs answer the same questions, so it is much smaller than the two `accuracy_se` values combined. A drop larger than about twice this is unlikely to be noise.
    - `dyn_energy_saved_pct`: 100 × (1 − dynamic J per answer ÷ the baseline's), on the same questions.
    - `dyn_energy_saved_se`: its standard error from the per-question energies (a paired ratio estimate). It covers question-to-question variation, not run-to-run or GPU-to-GPU variation.
    - `same_questions_as_baseline`: False when one side lacks questions the other answered (for example, out-of-memory errors). The plain accuracy and energy columns then cover different questions, and `combined.md` marks the row with *.
  - Comparison with VaSE's control, for VaSE's eviction configs: the same method at budget = max tokens, which never evicts but decodes on the same graphed path. `acc_delta_vs_control`, `acc_delta_vs_control_se`, `dyn_energy_saved_vs_control_pct` and `dyn_energy_saved_vs_control_se` are defined as above, with `same_questions_as_control` and `same_gpu_as_control` (* and † in `combined.md`). VaSE's dense baseline decodes eagerly, so its energy saved against dense includes graph vs eager decoding; against control it is the eviction's effect alone. A VaSE config is only compared with a dense or control run that has as many rollouts per question.
  - Decode path: `decode` is cudagraph, eager, or none (scissorhands-kv's choice mode reads the answer from the prompt's logits), and `graph_captures` is the CUDA graphs scissorhands-kv captured per answer. VaSE graphs only its eviction cache; H2O's cudagraph is vLLM's default, not read from the run.
  - GPU: `same_gpu_as_baseline` and `gpu_energy_factor` (see **Same GPU for a comparison** above).
  - Bookkeeping: errors, GPU index and source file.
- **Left out on purpose:**
  - Columns that follow from the ones above: J per correct answer (J per answer ÷ accuracy), J per generated token, average power (J per answer ÷ s per answer), compression ratio (tokens seen ÷ peak), tokens per second (generated tokens ÷ decode seconds), J per prompt or decode token.
  - Low-value columns: eviction count (set by answer length and budget), the needle after prefill (always 1.0 in VaSE, which never evicts during prefill), total prefill and decode energy (dynamic shows the method's effect), and the protocol text (in `combined.md`'s header).
  - The per-harness outputs still hold these: scissorhands-kv's per-question rows and VaSE's `metrics.json`.
- **Measured vs computed:**
  - Both harnesses measure eviction time, needle retention and `kept_by_position` in the cache itself. VaSE's `EvictCache` records each cached token's position and times eviction with CUDA events, read once after the measured decode, so the energy windows are unchanged.
  - scissorhands-kv measures its peak cache and its idle power in every job. For VaSE, peak and % evicted are computed from answer lengths and the budget (`plot.kv_stats`). VaSE's dynamic energy uses each GPU's idle power, which the orchestrator measures once (`idle_seconds`) before the first job and saves in `gpu_idle.json`.
  - Only VaSE runs of this branch record the cache statistics. Older outputs leave those columns empty.
  - H2O measures energy per answer, split into prefill and decode by Zeus windows that end at the first decode step. Its dynamic energy uses `gpu_idle.json`, like VaSE's. Its peak tokens per head and % evicted are measured at every compaction, from each layer and KV-head group's cache length before and after. Its eviction time comes from CUDA events around the keep decision, the score accumulation and the compaction; query capture inside attention is part of the forward pass and isn't counted. Its kept positions stay inside Tangram, so `needle_seen_end` and `kept_by_position` are blank, on `planted` too. Its `errors` count failed questions plus those excluded because the prompt and answer room didn't fit. H2O never truncates a prompt itself, but the long-document files are already cut to 32,000 tokens, and its long-document answer limit leaves 256 tokens for the chat template. Results from before this change leave the cache and phase columns blank.

### The H2O harness

H2O runs in its own env, `baselines/h2o/.venv`: Python 3.12, PyTorch 2.9 for CUDA 13, and vLLM built from a pinned Tangram checkout with the H2O patch (`baselines/h2o/TANGRAM.md`). `--prepare` runs `baselines/h2o/setup.sh` to make it; set `python = "..."` under `[h2o]` to use an env made elsewhere.
- **Driver:** CUDA 13 wheels need an NVIDIA driver of 580 or newer.
- **Model:** H2O was validated on `Qwen/Qwen3-4B-Instruct-2507`. The sweep passes its own models with `--model`. H2O supports single-GPU FlashAttention with uniform adjacent-head grouping, so check the smoke pass on each new model.
- **Settings:** the `[h2o]` section of a sweep config holds the methods, the observation window (0 scores every prefill query), the prompt room on reasoning tasks (`--max-model-len` = `max_new_tokens` + `prompt_reserve`), and LongBench v2's prompt order.

### On a Google Cloud VM (Spot A100)

The scripts in `deploy/` run the sweep on one GCP VM and restart it when Spot reclaims it. Run them from the repo root in Git Bash or another bash shell. `scissorhands-kv/deploy/` keeps the older single-harness T4 scripts.

1. **Quota.** In IAM & Admin > Quotas, request these in the VM's region: `PREEMPTIBLE_NVIDIA_A100_GPUS` ≥ GPUs, and globally `GPUS_ALL_REGIONS` ≥ GPUs and `CPUS_ALL_REGIONS` ≥ 12 per A100. A new project has none.
2. **Create the VM.** `./deploy/gcp_create_vm.sh` makes a Spot `a2-highgpu-1g` (1 × A100 40GB) in `us-central1-a`.
   - `GPUS=8` makes an `a2-highgpu-8g`.
   - `GPU_TYPE=a100-80gb` or `GPU_TYPE=l4` picks the other supported GPUs.
   - `SPOT=0` makes an on-demand VM.
   - `DRY_RUN=1` prints the command without creating anything.
   - T4 and V100 aren't offered: VaSE needs Ampere or newer.
   - The VM bills until it is stopped or deleted.
3. **Set it up.** `VM=<name> ./deploy/gcp_push_and_setup.sh` copies the repo to `~/hpml` and runs `deploy/vm_setup.sh` there:
   - builds the uv env, including flash-attn (30–60 minutes the first time)
   - checks the GPU, flash-attn and Zeus
   - runs `orchestrate.py --prepare` for `CONFIG` (default `configs/qwen3_0.6b.toml`)
   - runs the offline tests

   Rerun it after code changes. It keeps the VM's results and env.
4. **Smoke pass, then the sweep.** These run on your machine:
   ```bash
   VM=<name> ARGS="--n_examples 2 --results_root sweep_results/smoke" ./deploy/gcp_watchdog.sh
   VM=<name> ./deploy/gcp_watchdog.sh
   ```
   - The watchdog starts `deploy/vm_run_sweep.sh` in tmux on the VM. That script runs `orchestrate.py` on all of the VM's GPUs; the config's `gpus` list applies only to the lab machine, and `GPUS=0,1` overrides it.
   - After a Spot reclaim, the watchdog restarts the VM and the sweep. Finished jobs are skipped.
   - When the sweep is done, it copies `sweep_results/` back here and stops the VM.
   - Rerun it if it stops. If the watchdog is gone, `vm_autostop.sh` on the VM shuts it down 30 minutes after the sweep ends.
5. **By hand.** `./deploy/gcp_fetch_and_stop.sh [--delete]` copies the results back and stops the VM. With `--delete` it deletes the VM, but only if the copy succeeded.

On one A100 the Qwen3-0.6B sweep is about 430 GPU-hours, roughly 18 days. On `a2-highgpu-8g` it is roughly 2.5 days. Use the smoke pass's times per question to check this before committing to the full run.

Each harness keeps its own protocol, so compare methods within a harness first:
- **scissorhands-kv:** one greedy answer per question. On LongBench v2 and planted, the model writes a free-text answer, thinking included, as VaSE's does. The answer is the last "The correct answer is (X)" in it. To read the A–D logits in one step instead, set `long_doc_mode = "choice"`, which is much faster.
- **VaSE:** by default 8–16 sampled rollouts per question on the reasoning tasks, and 1 on the long-document tasks. `configs/qwen3_0.6b.toml` sets `rollouts = 1` and `greedy = true` under `[vase]`, so every harness decodes one greedy answer per question and their energy compares like for like. Answers are graded from `\boxed{}`.
- **H2O:** one greedy answer per question, in vLLM with batch 1, graded by `baselines/h2o/evaluation/adapters.py` (math answers from the last `oxed{}`, compared with math-verify; multiple-choice answers from the boxed letter). Its prompts are VaSE's: the question as written, plus VaSE's step-by-step `oxed{}` line on the math tasks.

The tasks one harness lacked come from the other harness:
- scissorhands-kv reads VaSE's GPQA, AIME and HMMT files.
- VaSE gets GSM8K, LongBench v2 and planted from `reasoning_tasks/scripts/export_tasks.py`, which `--prepare` runs.
- H2O reads VaSE's file for every task (`--dataset shared`), so it answers VaSE's questions in VaSE's order, and with the same prompt text. scissorhands-kv answers the same questions, with its own prompts. H2O's own MATH-500, GPQA, LongBench v2 and NIAH loaders are still there for its standalone runs.

Tests run without a GPU: `uv run pytest` (scissorhands-kv, VaSE and the orchestrator). H2O's own tests need its env (`baselines/h2o/TANGRAM.md`).
