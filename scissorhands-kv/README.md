# Scissorhands KV-cache eviction on LongBench v2 (GCP T4)

A from-scratch implementation of **Scissorhands** (Liu et al., 2023, *Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time*, arXiv:2305.17118), an evaluation harness for **LongBench v2**, and scripts to run it on a **Google Compute Engine VM with one NVIDIA T4**.

## What's implemented

| Paper | Code |
|---|---|
| Algorithm 1: stream tokens, compress whenever the cache holds more than B tokens | `ScissorhandsCache.maybe_compress`, called after every layer's attention in `ScissorhandsLM._forward` |
| Algorithm 2: over the last *w* queries, count how often each cached token scored below 1/t; keep the r most recent tokens; drop the *m* tokens with the most low-score counts | `ScissorhandsCache._compress` |
| Defaults: w = 400, r = 10, m = 0.5·B | `ScissorhandsConfig` |
| Overhead tradeoff: recompute attention for the history window at compression time (runs only every ~m steps) | stored post-RoPE queries `q_hist`, re-scored in blocks |
| Per-head budget, more budget for later layers (§4.1) | eviction runs separately for each KV head; `--layer_schedule linear` keeps the same total budget |
| Compression ratio on the x-axis of Fig. 3 | `--ratio R` sets B = ⌈prompt_len / R⌉ for each example |

Two adjustments for modern models and long prompts:

* **GQA.** Qwen2.5 and Llama 3 share each KV head across several query heads, so the low-score counts from all query heads in a group are summed before evicting from that KV head.
* **Chunked prefill.** LongBench v2 prompts are tens of thousands of tokens long. The prompt goes in as 512-token chunks, and the cache is compressed after each chunk. KV memory therefore stays at B + chunk at most, and is never the full prompt. This is Algorithm 1 applied to prompt and generated tokens as one stream. Only the last position goes through `lm_head`.

The forward pass in `scissorhands/model.py` is written by hand. It only depends on the standard module layout (`embed_tokens`, `layers[i].self_attn.{q,k,v,o}_proj`, norms, `mlp`, `rotary_emb`), not on HF's `Cache`/mask internals, which change between releases. It supports Llama 2/3, Qwen2/2.5, Qwen3 and Mistral, but not sliding-window models.

## Setup (uv)

This folder has no uv project of its own: it uses the repo's top-level `pyproject.toml` and `uv.lock`, shared with the rest of the project. uv finds them from inside this folder, so the commands below work from here. The VM and your laptop get the same locked versions.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once
uv sync --all-extras                                # Python 3.13 + locked deps into the repo's .venv
uv run pytest -q                                    # offline tests (tiny random models, CPU or GPU)
uv run python eval_longbench_v2.py --ratio 4 --limit 5 --mode choice --out results/smoke.jsonl
```

| extra | adds | when |
|---|---|---|
| *(core)* | torch 2.13 (CUDA 13 on Linux), transformers, datasets, accelerate, zeus, vllm (Linux only) | always |
| `quant` | bitsandbytes | `--load_in_4bit` (Linux/CUDA only) |
| `serve` | fastapi, uvicorn | `serve.py` |

Use `uv sync` alone for the core only, or `uv sync --extra serve` to pick extras. To add a dependency: `uv add <pkg>` (or `uv add --optional serve <pkg>`), then commit the updated top-level `uv.lock`. On Linux x86_64 the locked torch is PyPI's CUDA 13 build. CUDA 13 still supports the T4 (sm_75) and needs NVIDIA driver 580 or newer. On Windows and macOS it resolves to the CPU build, which is fine for running the tests.

## Layout

```
scissorhands/cache.py      budgeted per-head KV cache, Algorithms 1 & 2
scissorhands/model.py      chunked-prefill forward + greedy decoding through the cache
eval_longbench_v2.py       official LongBench v2 protocol (0-shot prompt, middle truncation, regex answer)
eval_reasoning.py          MATH-500 / GSM8K: short prompt, long chain of thought, eviction during decode
scissorhands/grading.py    \boxed{} extraction and MATH-style answer equivalence
summarize.py               accuracy overall/easy/hard/short/medium/long + KV memory ratio
analyze.py                 each config against the full cache on the same questions: paired tests, savings, verdict
scissorhands/energy.py     Zeus wrapper: GPU joules per answer (prefill / decode / total / dynamic)
serve.py                   FastAPI /generate endpoint with per-request budget + energy
tests/test_cache.py        parity vs HF logits, no-evict == full, budget bounds, heavy-hitter retention, energy plumbing
tests/test_correctness.py  forward pass vs HF on every supported architecture, Algorithm 2 vs brute force, alignment
tests/test_analyze.py      analyze.py statistics against hand-worked values
tests/test_resume.py       result handling, resume rules and eval flags
tests/test_sweep.py        run_sweep.sh and gcp_watchdog.sh with fake uv, tmux and gcloud
tests/check_real_model.py  GPU check run by vm_setup.sh: real model in fp16 at 32k vs HF, A/B/C/D logits only
../pyproject.toml, ../uv.lock   the repo's uv project, shared with the rest of the repo (.python-version = 3.13)
deploy/                    gcloud scripts: create VM, push+setup, sweep, watchdog, fetch+stop
```

## Run on Google Cloud (T4)

From your machine (requires `gcloud` with a project selected, plus GPU quota: **NVIDIA_T4_GPUS ≥ 1** in the region and **GPUS_ALL_REGIONS ≥ 1**):

```bash
PROJECT=my-proj ZONE=us-central1-a ./deploy/gcp_create_vm.sh        # SPOT=1 for a cheaper preemptible VM
PROJECT=my-proj ZONE=us-central1-a ./deploy/gcp_push_and_setup.sh    # installs deps, caches model+data, runs tests
gcloud compute ssh scissorhands-t4 --zone us-central1-a
#   on the VM:
cd scissorhands-kv
tmux new -s sweep './deploy/run_sweep.sh'                            # full cache + ratios 2,3,4,5; Ctrl-b d to detach
#   back on your machine when it's done:
PROJECT=my-proj ZONE=us-central1-a ./deploy/gcp_fetch_and_stop.sh    # add --delete to remove the VM
```

The VM uses the base Deep Learning VM image family `common-cu129-ubuntu-2204-nvidia-580`, which has the NVIDIA driver and CUDA but no framework, on `n1-standard-8`. A T4 can only attach to N1 machines. `vm_setup.sh` installs uv, runs `uv sync --frozen --all-extras` so PyTorch comes from `uv.lock` rather than the image, runs `uv run pytest`, and then checks the real model and Zeus on the GPU. `--frozen` makes setup fail if `uv.lock` is out of date rather than quietly re-resolving. If the image family has been retired by the time you run this, find the current base GPU family on the Deep Learning VM images page and pass it with `IMAGE_FAMILY=...`. If you see `ZONE_RESOURCE_POOL_EXHAUSTED`, try another T4 zone.

Quick smoke run before the full sweep. Limited runs get their own files, so they can't be mistaken for part of a full sweep:

```bash
LIMIT=10 MODE=choice ./deploy/run_sweep.sh
```

`run_sweep.sh` also takes `RATIOS`, `LOAD_IN_4BIT=1` and `ONLY_UNTRUNCATED=1`. The last one needs `EXPECT`, the number of questions that fit (116 for Qwen2.5 at 32000). A sweep has finished only when every run has all its usable rows: `./deploy/run_sweep.sh --check` tests that, and the summary file is written only then.

On a Spot VM, run `deploy/gcp_watchdog.sh` on your own machine instead. It takes the same settings, restarts the VM and sweep after a reclaim, then copies the results and stops the VM. It exits 0 only if the sweep finished and the copy worked. It gives up after `MAX_FAILS` sweep failures in a row (reclaims don't count) or `FAIL_LIMIT` seconds of SSH or `gcloud` errors, such as an expired login. As a backup, the VM stops itself after 30 minutes with no sweep running. To use the VM by hand during that time, run `tmux kill-session -t autostop`.

### Analysing results

```bash
uv run python analyze.py results/X_full.jsonl results/X_r2.jsonl results/X_r3.jsonl --margin 3
```

For each configuration against the baseline, on the same questions, this reports the accuracy change with a bootstrap CI and exact McNemar test, reference lines, how many answers changed, KL divergence between answer distributions (rows with `choice_logits`), savings, and breakdowns with Holm correction. The verdict is `safe`, `harmful` or `inconclusive` against a margin you set up front.

### Serving

```bash
uv run python serve.py --model Qwen/Qwen2.5-3B-Instruct --budget 4096        # binds 127.0.0.1:8000
# from your laptop:
gcloud compute ssh scissorhands-t4 --zone us-central1-a -- -L 8000:localhost:8000
curl -s localhost:8000/generate -H 'content-type: application/json' \
     -d '{"prompt":"...long document... Summarise it.","max_new_tokens":200,"budget":"2048"}'
```

## Energy per answer (Zeus)

Every answer is measured with [Zeus](https://ml.energy/zeus/) (`scissorhands/energy.py`). On the T4, as on any Volta-or-newer GPU, Zeus reads NVML's hardware energy counter and synchronises CUDA at window boundaries, so each number is a counter difference rather than an estimate from power samples. Each result row gets:

| field | meaning |
|---|---|
| `energy_prefill_j`, `energy_decode_j` | GPU joules for reading the prompt and for generating the answer |
| `energy_total_j` | GPU joules for the whole answer (prefill + decode + Scissorhands compression) |
| `gpu_idle_w` | idle GPU power, measured once at start-up (`--energy_idle_s`, default 5 s) |
| `energy_dynamic_j` | `energy_total_j − idle_W × seconds`: the part caused by the work itself |
| `energy_per_token_j` | `energy_total_j / (prompt + generated tokens)` |
| `energy_cpu_j`, `energy_dram_j` | only with `--energy_cpu`, which needs Intel RAPL. GCE VMs normally don't expose it, so expect these to be empty. |

`summarize.py` adds `J/ans`, `dynJ/ans`, `mJ/tok` and total `Wh` columns, and `serve.py` returns the same fields in `stats` for each request. `--no_energy` turns it off. If Zeus or a GPU isn't available, the run continues without energy numbers.

Caveats:
* Zeus's figures cover the **GPU only**. CPU, RAM and the rest of the VM aren't included unless RAPL is available.
* In `--mode choice` nothing is decoded, so there's no decode window: `energy_decode_j` is empty and everything shows up as prefill.
* Each process measures idle power once, so `energy_dynamic_j` shifts slightly between restarts. `analyze.py` recomputes it with a single idle value.
* Scissorhands's extra scoring pass is included in the totals, which is what you want for a fair energy comparison against the full cache.

## T4-specific choices

* **Model.** The default is `Qwen/Qwen2.5-3B-Instruct`: 32k native context, ~6 GB in fp16, and not gated. For 7B/8B use `--load_in_4bit`, e.g. `--model Qwen/Qwen2.5-7B-Instruct --load_in_4bit`. Llama-3.x models also work but need an HF token (`huggingface-cli login`).
* **fp16, not bf16.** Turing has no fast bf16. Importance scoring and the decode softmax run in fp32. The prefill softmax runs in fp16 unless you pass `--fp32_attention`, and prefill produces every `--mode choice` answer.
* **`--max_len 32000`.** This matches Qwen2.5's native window. LongBench v2 contexts run from 8k to 2M words, so most prompts get middle-truncated, exactly as the official harness does. Full-cache KV at 32k for Qwen2.5-3B is ~1.2 GB because of GQA (2 KV heads). The memory win from Scissorhands is real but small in absolute terms on this model. The benefit grows with MHA models, bigger batches, or longer windows.
* **`--mode choice`.** This forces `The correct answer is (` and picks the argmax over A/B/C/D, so it needs no decode loop. It's about 2× faster than the official free-form `generate` mode and has no unparseable answers. Report `generate` if you want numbers comparable with the leaderboard.

## Budget / ratio cheat sheet

* `--budget none` gives the full cache (reference).
* `--budget 4096` gives a fixed 4096 tokens per KV head per layer.
* `--ratio 4` sets B = prompt_len/4 per example. This is "4×" in the paper's plots, and `summarize.py` reports the measured ratio as `KVx`: bytes a full cache would hold / most bytes this cache held across all layers, including the stored queries that scoring needs. It's under R because of those queries and because peak is B + chunk. Rows from before this field existed use a token count instead, which leaves the queries out. `KV MB` is that same peak. Failed rows such as OOMs appear as `errs`. They aren't scored, and they're retried when you rerun the same command.
* A budget must be large enough to keep the r most recent tokens through a compression: at the defaults, B ≥ 17. Lower values are refused.
* Rerunning with different settings on an existing `--out` file is refused, so a file can't mix experiments. Each row's `run` field records the settings, model and dataset revisions and GPU, and `git_sha` records the code version. Use `--model_revision` and `--dataset_revision` to pin versions.
* `--history_window 400 --recent_window 10 --drop_frac 0.5` are the paper defaults.
* `--prefill_chunk 512` sets peak KV to B + chunk. Smaller values cost more prefill passes.
* `--score_chunk 128` sets how many stored queries are scored at once during compression. Smaller values use less memory.

## Experiment flags

| flag | what it's for |
|---|---|
| `--only_untruncated` | skips questions over `--max_len`, so every document is read whole and eviction is the only thing removing evidence |
| `--closed_book` | removes the document. If the score barely drops, the benchmark can't judge eviction on that model |
| `--policy random`, `--policy recent` | evict at random, or keep the last B. Does the scoring rule beat doing nothing clever? |
| `--question_first` | also puts the question and options before the document, so the cache fills with the question in view |
| `--protect_question` | with `--question_first`: never evicts the question sentence before the document (not its choices), under any policy. Rows record `protected_tokens`, and the budget floor makes room for them. In the sweep: `PROTECT_QUESTION=1`, `_protq` files |
| `--shuffle_choices` | reorders each question's options, reproducibly. Does a weak letter follow the position or the questions? |
| `--fp32_attention` | runs the prefill softmax in fp32. With a different `--prefill_chunk`, this measures how many answer changes are just numerics |

In `--mode choice`, every row stores `choice_logits` (A/B/C/D), which `analyze.py` uses for measures much more sensitive than right or wrong. Rows also record `truncated`, `peak_cache_mb`, `compress_s`, `evict_tie_share` (evictions decided by tied counts), `kept_by_position` (share of tokens kept per tenth of the sequence), `gpu_temp_c` and `gpu_clock_mhz`.

## Compute-heavy tasks: MATH-500 and GSM8K (`eval_reasoning.py`)

LongBench v2 mostly tests whether eviction keeps the right part of a long *prompt*. `eval_reasoning.py`
tests the opposite case: a short problem (~100–300 tokens) and a long chain of thought (300–2000 tokens),
so the cache fills during **decode** and Scissorhands keeps choosing which of the model's own reasoning steps
to keep. That is the setting the paper's persistence-of-importance idea was proposed for, and the 3B model
is well above chance here, so accuracy losses are easy to see. Same cache, forward pass, energy fields,
resume rules, `summarize.py` and `analyze.py` as LongBench v2.

* Datasets: `--task math500` (HuggingFaceH4/MATH-500, 500 problems, default `--max_new_tokens 2048`) or
  `--task gsm8k` (openai/gsm8k test, 1319 problems, 1024). Or `--data_file x.jsonl` with `problem`/`question`
  and `answer` fields (e.g. the files under `eval/reasoning_tasks/data/` on `feature/scissorhands_reasoning_dk`).
* Prompt: Qwen's math system prompt ("reason step by step, … \boxed{}"), greedy decoding.
* Grading (`scissorhands/grading.py`): last `\boxed{}` (GSM8K falls back to "the answer is N" or the last
  number), MATH's `strip_string` normalisation, and exact numeric comparison. No symbolic algebra. Any
  blind spot hits the full cache and every eviction config equally, and `analyze.py` compares them paired.
* Budgets: `--budget N`, `--budget none`, or `--ratio R --ratio_ref results/X_full.jsonl`. The ratio form
  sets B = (prompt + generated tokens of that problem's full-cache answer) / R, which is the paper's
  compression ratio. A ratio based on the prompt alone would mean nothing here.
* Rows also record `hit_max_tokens`. Eviction can make the model loop until it hits the limit, which costs
  both accuracy and energy.

```bash
TASK=math500 ./deploy/run_reasoning_sweep.sh               # full cache, then ratios 2 3 4 5 (in tmux)
TASK=gsm8k LIMIT=300 RATIOS="3 5" KEEP_FIRST=4 ./deploy/run_reasoning_sweep.sh
TASK=gsm8k LIMIT=300 RATIOS="3 5" POLICY=recent FULL=0 ./deploy/run_reasoning_sweep.sh   # baseline
```

The sweep writes `results/<model>_<task>..._summary.txt`, with `summarize.py`'s table and `analyze.py`'s
paired report against the full cache (accuracy CI, McNemar, time and energy savings, breakdown by MATH
`level` and `subject`). On a T4, the 3B model decodes at roughly 20–30 tokens/s, so MATH-500 takes a few
hours per config. Start with `LIMIT=100`.

## Expectations

The paper reports no accuracy loss up to ~5× on OPT models for short-context tasks. LongBench v2 is much harder (humans score 53.7%, and the best direct-answer model scores ~50%), and small models sit near the 25% chance level. Compare against the `full` run of the *same* model and `max_len`, not against the leaderboard. The `hard`/`long` buckets will be noisy (a few dozen examples each).
