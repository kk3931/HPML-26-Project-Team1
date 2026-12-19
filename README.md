# HPML Final Project: Energy-Aware KV Cache Optimization for Efficient LLM Inference

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team Information

- **Team ID:** 1
- **Team Name (optional):** HPML-26-Project-Team1
- **Members:**
  - Kushal Kumar (kk3931, GitHub: [@kk3931](https://github.com/kk3931)): VaSE harness, decode-loop optimizations (`nosync`, `cudagraph`), profiling and energy measurement
  - Daniel Krasner (dk3460, GitHub: [@krasner75](https://github.com/krasner75)): Scissorhands KV eviction harness (`scissorhands-kv/`), LongBench v2 / planted-facts / MATH-500 studies, GCP deployment
  - Daniel DeMasi (djd2196, GitHub: [@djd2196-ux](https://github.com/djd2196-ux)): H2O heavy-hitter eviction in vLLM/Tangram (`baselines/h2o/`)
  - Veronica Koval (vtk2106, GitHub: [@VerKoval](https://github.com/VerKoval)): LRU KV eviction with span pooling and question-aware scoring (`lru-kv/`), CUDA-graph decode for LRU

### Contribution Statements

*Each member writes their own 2 to 4 sentences: what you built or measured, which files, and which workflow steps you led.*

- **Kushal Kumar:** Brought the VaSE harness into our repo with GPU energy measurement and profiled its decode loop: the GPU sat idle most of each step waiting on CPU-GPU syncs and CUDA kernel launches, so energy measured on an unoptimized harness is mostly idle power and hides the differences between methods and budgets. Removing the syncs and replaying each decode step from a CUDA graph (`impls.py`, `cuda_graph.py`) made decode 3.4–3.7× faster and halved energy per token with identical outputs; I shared this finding with the team, who added CUDA graphs to every harness so all methods were compared on the same fast decode path. I also replaced VaSE's growing-cache baseline with a fair no-eviction control, showed that eviction saves energy only up to a budget before runaway rollouts erase it, and ran and analyzed the final sweep with all methods aligned on decoding, token limit and CUDA graphs.
- **Daniel Krasner:** Implemented Scissorhands KV-cache eviction on a T4 GPU and tested how eviction affects inference energy and accuracy. Studied how eviction changes when the question comes before the context, since prompt order shifts which tokens get attention and are kept. Built the first sweep of combined methods, run from a single orchestrator on an A100.
- **Daniel DeMasi:** Implemented H2O into Tangram (vLLM fork) so it works with FlashAttention and actually frees GPU memory for a more meaningful experiment. Key files are baselines/h2o/, patches/tangram-h2o.patch, longbench.py and planted.py. Ran the dense vs H2O tests on an L4 with LongBench v2 and the planted fact test. Used Perfetto to find the scoring bottleneck in my implementation and batched it to cut decode time and then checked whether it helped energy per correct answer.
- **Veronica Koval:** Built the LRU KV-cache eviction harness (lru-kv/) and tested it on a T4 with Qwen2.5-3B, using planted facts and MATH-500 to see how eviction affects energy and accuracy. Profiled it to find the bottlenecks, then added cheaper tracking, FP16 attention, CUDA graphs, pooling and question scoring, and added LRU to the team's combined sweep.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/kk3931/HPML-26-Project-Team1 |
| Experiment-tracking dashboard (public) | https://forge.coreweave.com/wandb/HPML-26-Project-Team1/projects (projects `VaSE`, `Final-Sweep`, `H2O`, `LRU`) |
| Final report | [`deliverables/Team1_HPML_Final_Report.pdf`](deliverables/) |
| Final presentation | [`deliverables/HPML_Final_Project_1.pptx`](deliverables/HPML_Final_Project_1.pptx) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

We optimize **LLM inference**, specifically long autoregressive decoding (long reasoning chains and long-document QA), where the KV cache grows with every token. KV-cache eviction methods (Scissorhands, H2O, VaSE, LRU) promise cheaper generation by holding the cache at a fixed budget. We ask what actually determines the **GPU energy per correct answer** of such methods: the eviction algorithm, or the implementation around it. Profiling showed that for small models the decode step is **launch- and synchronization-bound (CPU overhead)**, not memory-bandwidth-bound, so we target that overhead first and then measure what eviction adds on top.

---

## 2. Model and Setup

- **Models:** Qwen3-0.6B (main sweep), Qwen3-4B / 14B (full sweep config), Qwen2.5-3B-Instruct and Qwen2.5-7B-Instruct-1M (Scissorhands and LRU studies), Qwen3-4B-Instruct-2507 (H2O studies).
- **Framework:** PyTorch + Hugging Face Transformers (Scissorhands, VaSE, LRU harnesses); vLLM built from a pinned Tangram checkout with an H2O patch (H2O harness). Energy measured with [Zeus](https://ml.energy/zeus/).
- **Datasets:** MATH-500, GPQA-Diamond, AIME25/26, HMMT25, GSM8K, LongBench v2 (503 questions), and our own **planted-facts** needle set (120 prompts, generated by `make_planted.py`). All downloaded from the Hugging Face Hub by `orchestrate.py --prepare`.
- **Changes from upstream:** VaSE ([Chang et al., 2026](https://arxiv.org/abs/2606.03928), MIT) was vendored into `src/hpml_26_project_team1/eval/reasoning_tasks/` and given a pre-allocated cache, a no-sync decode loop and a CUDA-graph decode path (`impls.py`, `cuda_graph.py`), plus energy and cache instrumentation. H2O is a patch on Tangram/vLLM (`baselines/h2o/patches/`). Scissorhands and LRU are our own implementations. `orchestrate.py` runs all four harnesses as one sweep with a common results schema (`combine_results.py`).
- **Hardware:** 1–8 × NVIDIA A100-SXM4-40GB (VaSE, main sweep; GCP Spot `a2-highgpu-*g` and lab machine), GCP Spot T4 16GB (Scissorhands, LRU studies), GCP L4 24GB (H2O studies). NVIDIA driver 580, Linux. Sweep env: Python 3.13, PyTorch 2.13 (CUDA 13.0), Transformers 5.19, flash-attn; H2O env: Python 3.12. VaSE profiling and standalone runs: PyTorch 2.4.1 (CUDA 12.4), Transformers 5.0, flash-attn 2.8.3.

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** VaSE's Hugging Face decode loop with no eviction (`dense`, eager), Qwen3-0.6B, bf16, greedy, one answer per question, `max_new_tokens` 8192, one A100. In the full sweep it scores **63.4% on MATH-500 at 170.8 s, 13,141 J per answer and 20,727 J per correct answer** ([`combined.csv`](results/qwen3_0.6b/combined.csv)). The profiler measures its decode step at 31.5–32.5 ms.
- **Bottleneck:** CPU-side overhead. The PyTorch profiler shows **~1,700 kernel launches and 33–34 CPU-GPU syncs per step, with the GPU busy only 36–37% of the step** ([`profiling/postreboot/RESULTS.md`](src/hpml_26_project_team1/eval/reasoning_tasks/profiling/postreboot/RESULTS.md)). Energy is therefore roughly idle-ish power × wall time, and eviction's saving on attention work is hidden.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Per-step `DynamicCache` reallocation and unfused attention waste time | Pre-allocated cache + fused attention (no-eviction control) | Lower J per correct answer at equal accuracy | Not separated in the sweep: its no-eviction control has this and `cudagraph` together (combined effect in the `cudagraph` row) |
| 33–34 syncs/step stall the GPU | `nosync`: remove per-step `.item()` / host reads | Step time ↓, GPU busy ↑ | Not in the sweep (`cudagraph` replaces it). Profiler: syncs 33–34 → 3–4, steps only **1.03–1.08× faster**, J/token unchanged, so launches, not syncs, dominate |
| ~1,700 CUDA kernel launches per step keep the GPU idle | `cudagraph`: record one decode step as a CUDA graph and replay it | Step time ↓ ~3×, energy/token ↓ ~half | Sweep, vs eager: answers **6.4–7.2× faster** and **J per correct answer −68% to −74%** on MATH-500 and GPQA, with no accuracy loss. Profiler: step 31.5–32.5 → 8.6–9.5 ms (3.4–3.7×), GPU busy 36% → 93–98%, identical logits |
| Once overhead is gone, less attention work should show up as energy | Eviction (VaSE, H2O, Scissorhands, LRU) at budget 512–4096 on the `cudagraph` path | J/token falls with eviction ratio | **No saving.** The best MATH-500 config (VASE-DKV, budget 1024: 59.2%, 6,053 J per correct) lies inside the 5,450–6,677 J range of the 5 no-eviction controls. At budget 512, VaSE methods drop to 35.6–50.8% and answers grow longer |
| Recency is a strong, cheap eviction baseline if facts are kept together | LRU + span pooling + question-aware scoring | Match full cache at high compression | Planted needles: **97.5% at budget 1024 (93% evicted)** vs 99.2% for the full cache, at 1,339 vs 2,308 J per correct answer. On MATH-500 it falls to 53.4% (full cache 61.0%) |

---

## 4. Results Summary

All results below come from one full orchestrator sweep (`orchestrate.py --config configs/qwen3_0.6b.toml`): Qwen3-0.6B, bf16, greedy, one answer per question, `max_new_tokens` 8192, every question of four tasks (MATH-500 500, GPQA-Diamond 198, AIME 2026 30, planted needles 120), four harnesses (VaSE, H2O, Scissorhands, LRU) × KV budgets 512–4096, on A100-40GB GPUs. That makes 212 finished configurations, with 0 errors. Raw table: [`results/qwen3_0.6b/combined.csv`](results/qwen3_0.6b/combined.csv); figures: [`results/qwen3_0.6b/figures/`](results/qwen3_0.6b/figures/).

**Baseline vs optimized decode.** VaSE `dense` with the eager Hugging Face decode loop (baseline) vs VaSE with no eviction on the `cudagraph` path (optimized). The sweep runs the optimized no-eviction control once per VaSE method, so the optimized column gives the range over those 5 identical runs.

| Metric | Task | Baseline (eager) | Optimized (`cudagraph`) | Change |
| --- | --- | --- | --- | --- |
| Accuracy | MATH-500 | 63.4% | 64.0% | +0.6 pts (SE ±2.2) |
| | GPQA-Diamond | 11.6% | 13.1% | +1.5 pts (SE ±2.4) |
| | AIME 2026 | 0.0% | 10.0% | +3 of 30 (SE ±5.6) |
| | Planted needles | 93.3% | 94.2% | +0.9 pts (SE ±2.1) |
| Seconds per answer | MATH-500 | 170.8 | 23.7–24.6 | **6.9–7.2× faster** |
| | GPQA-Diamond | 240.1 | 36.0–37.3 | 6.4–6.7× faster |
| | AIME 2026 | 309.6 | 44.5–45.8 | 6.8–7.0× faster |
| | Planted needles | 9.5 | 2.8–2.9 | 3.3–3.4× faster |
| GPU energy per answer | MATH-500 | 13,141 J | 3,488–4,274 J | **−67% to −73%** |
| | GPQA-Diamond | 16,969 J | 5,534–5,986 J | −65% to −67% |
| | AIME 2026 | 23,015 J | 7,450–7,621 J | −67% to −68% |
| | Planted needles | 958 J | 582–591 J | −38% to −39% |
| GPU energy per correct answer | MATH-500 | 20,727 J | 5,450–6,677 J | −68% to −74% |
| | GPQA-Diamond | 146,081 J | 42,141–45,585 J | −69% to −71% |
| | Planted needles | 1,027 J | 618–628 J | −39% to −40% |
| Peak GPU memory | MATH-500 | 2,059 MB | 2,079–2,086 MB | ~+25 MB (graph buffers) |

**Eviction at budget 1024** (75–97% of the KV cache evicted). The no-eviction reference of each harness is listed first.

| Method | Harness | MATH-500 accuracy | MATH-500 J per correct | Planted accuracy | Planted J per correct |
| --- | --- | --- | --- | --- | --- |
| No eviction (`cudagraph` control) | VaSE | 64.0% | 5,450–6,677 | 94.2% | 618–628 |
| No eviction (dense) | H2O (vLLM) | 60.4% | 6,487 | 96.7% | 452 |
| No eviction (full cache) | Scissorhands | 63.0% | 8,699 | 98.3% | 2,247 |
| No eviction (full cache) | LRU | 61.0% | 9,427 | 99.2% | 2,308 |
| VASE-ATTNV | VaSE | 60.6% | 7,081 | 85.8% | 824 |
| VASE-DKV | VaSE | 59.2% | 6,053 | 45.0% | 12,235 |
| CurDKV | VaSE | 51.6% | 7,974 | 30.8% | 42,197 |
| R-KV | VaSE | 58.4% | 7,304 | 90.8% | 1,071 |
| SnapKV | VaSE | 51.8% | 9,704 | 91.7% | 685 |
| H2O | H2O (vLLM) | 45.6% | 11,566 | 21.7% | 17,008 |
| Scissorhands | Scissorhands | 39.2% | 16,347 | 42.5% | 5,462 |
| Random | Scissorhands | 16.2% | 41,048 | 0.0% | – |
| Recent window | Scissorhands | 15.8% | 42,011 | 0.0% | – |
| LRU | LRU | 46.0% | 18,195 | 46.7% | 4,313 |
| LRU + pooling (+ scoring) | LRU | 53.4% | 12,293 | **97.5%** | 1,339 |

**Measurement method:** total GPU energy from Zeus (NVML) per job. Each GPU's idle power and a fixed reference workload are measured before its first job (`gpu_idle.json`), so jobs on different GPUs can be compared. GPU 0 is excluded because it reads high on energy. J per correct answer = J per answer ÷ accuracy. Each harness keeps its own decode path, so compare absolute energy across harnesses with care: the H2O and LRU full-cache runs reach similar accuracy at different energy.

**Headline result:** In the full sweep, replacing VaSE's per-step CUDA kernel launches with CUDA-graph replay made answers **6.4–7.2× faster and cut GPU energy per correct answer by 68–74% on the reasoning tasks**, with no accuracy loss. No eviction method at any budget beat the no-eviction `cudagraph` control on energy per correct answer by more than the spread between the 5 identical control runs. This holds at one answer per question (batch 1). In VaSE's own runs with 8 rollouts per question as one batch, VASE-DKV at budget 1024–2048 cuts J per correct answer by 22–24% on MATH-500 (all 500 questions, [`results/full/`](src/hpml_26_project_team1/eval/reasoning_tasks/results/full/)), and on the planted needles LRU + span pooling at budget 2048 cuts it by 51% at 99.2% accuracy: eviction pays when the cache is a large share of each step (larger batches, long prompts).

---

## 5. Repository Structure

```
.
├── README.md
├── pyproject.toml, uv.lock        # pinned env for scissorhands-kv, VaSE, LRU and the orchestrator
├── orchestrate.py                 # one sweep over all four harnesses on a pool of GPUs
├── combine_results.py             # combined.csv / combined.md across harnesses
├── configs/                       # sweep configs: qwen3_0.6b.toml (the one we ran), full.toml
├── scripts/                       # plot_summary.py, plot_results.py: the sweep figures from combined.csv
├── results/qwen3_0.6b/            # the full sweep: combined.csv, gpu_idle.json, figures/
├── requirements.txt               # pinned versions (exported from uv.lock); H2O: baselines/h2o/requirements.txt
├── LICENSE                        # MIT
├── deploy/                        # GCP Spot A100 scripts (create VM, setup, watchdog, fetch)
├── docs/SWEEP.md                  # full orchestrator, metrics and deployment guide
├── src/hpml_26_project_team1/eval/reasoning_tasks/
│   ├── vase.py, impls.py, cuda_graph.py   # VaSE harness and decode-loop optimizations
│   ├── profiling/                 # profile_decode.py, energy_decode.py, check_equivalence.py; profiles in postreboot/ (prereboot/ = first session)
│   ├── results/                   # metrics and figures per run set; results/README.md lists each folder
│   ├── Worklog.md                 # development log
│   └── log_wandb.py               # upload runs to W&B
├── scissorhands-kv/               # Scissorhands eviction harness, results/SUMMARY_2026-11-08.md
├── lru-kv/                        # LRU eviction harness and results
├── baselines/h2o/                 # H2O in vLLM/Tangram (own env), patch and evaluation
├── tests/                         # orchestrator and deploy tests
└── deliverables/                  # final report PDF and presentation
```

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/kk3931/HPML-26-Project-Team1.git
cd HPML-26-Project-Team1
curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv
uv sync                                           # creates .venv with pinned versions from uv.lock
source .venv/bin/activate
```

**Requirements:** Python 3.13, CUDA 13 (NVIDIA driver ≥ 580), an Ampere-or-newer GPU (A100 40GB used; VaSE needs Ampere for flash-attn), `nvcc` for the one-time flash-attn build on Linux. H2O builds its own env via `baselines/h2o/setup.sh` (see [`baselines/h2o/TANGRAM.md`](baselines/h2o/TANGRAM.md)).

### 6.2 Data

```bash
uv run python orchestrate.py --config configs/qwen3_0.6b.toml --prepare
```

Datasets are not committed (except small task files). `--prepare` downloads the model and datasets from the Hugging Face Hub, builds the planted-facts set and exports shared task files for every harness.

### 6.3 Baseline and Optimized Runs

From `src/hpml_26_project_team1/eval/reasoning_tasks/`:

```bash
# baseline: HF decode loop
python vase.py --model Qwen/Qwen3-0.6B --tasks math,gpqa --methods range_sink_sample_attn,cur_resample_gauss \
    --budgets 1024,8192 --max_tokens 8192 --n_examples 10 --zeus --impl baseline
# optimized: CUDA-graph decode (the default impl)
python vase.py --model Qwen/Qwen3-0.6B --tasks math,gpqa --methods range_sink_sample_attn,cur_resample_gauss \
    --budgets 1024,8192 --max_tokens 8192 --n_examples 10 --zeus --impl cudagraph
```

Budget 8192 (= `--max_tokens`) is the no-eviction control. The full cross-harness sweep (212 jobs) is `uv run python orchestrate.py --config configs/qwen3_0.6b.toml`; see [`docs/SWEEP.md`](docs/SWEEP.md).

### 6.4 Evaluation

Accuracy and energy are written to each run's `metrics.json` by `vase.py`. Aggregate and plot:

```bash
python aggregate_results.py
python plot.py
uv run python orchestrate.py --config configs/qwen3_0.6b.toml --aggregate   # combined.csv / combined.md for the sweep
```

### 6.5 Profiling

```bash
cd src/hpml_26_project_team1/eval/reasoning_tasks
bash profiling/run_impl.sh cudagraph          # profiles, equivalence check and energy per step vs baseline
python profiling/compare.py profiling/postreboot   # writes profiling/postreboot/RESULTS.md
# open the start.json.gz traces in https://ui.perfetto.dev
```

See [`profiling/README.md`](src/hpml_26_project_team1/eval/reasoning_tasks/profiling/README.md) for single-config commands.

### 6.6 Quickstart: Headline Result

Reproduces the Section 4 baseline-vs-`cudagraph` comparison on 8 × A100-40GB:

```bash
uv sync && uv run python orchestrate.py --config configs/qwen3_0.6b.toml --prepare
cd src/hpml_26_project_team1/eval/reasoning_tasks
bash profiling/run_impl.sh cudagraph
```

**Checkpoints:** not needed (public Hugging Face models, no fine-tuning).

---

## 7. Experiment Tracking

- **Dashboard:** https://forge.coreweave.com/wandb/HPML-26-Project-Team1/projects
- **Platform:** Weights & Biases (entity `HPML-26-Project-Team1`). `VaSE`: one run per VaSE results folder with its figures. `Final-Sweep`: the full sweep's combined table and figures. `H2O` and `LRU`: per-harness runs (`baselines/h2o/wandb_import.py`, `lru-kv/upload_wandb.py`).

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** For every decode-loop optimization we compare against baseline on the same inputs: teacher-forced logits on 2 questions × 8 configs must match exactly (tolerance 0). Result: **max |Δlogit| = 0, top-1 agreement 100%** for `nosync` and `cudagraph`; `src/hpml_26_project_team1/eval/reasoning_tasks/tests/test_cuda_graph_vase.py` checks graph replay equals eager execution bit for bit through evictions and batch shrinks. In the full sweep the `cudagraph` control matches eager accuracy within 2 standard errors on all four tasks (table in Section 4).

**Observations (all from the full sweep, [`combined.csv`](results/qwen3_0.6b/combined.csv)):**

- **CUDA graphs are the largest saving:** without eviction, `cudagraph` cuts GPU energy per answer by 65–73% on the three reasoning tasks and by 38–39% on the short planted-needle answers, at equal generated length (MATH-500: 4,283 vs 4,204 tokens per answer).
- **Eviction does not save energy at this model size:** on MATH-500 the cheapest eviction config (VASE-DKV at budget 1024, 6,053 J per correct) lies inside the 5,450–6,677 J range of the 5 identical no-eviction controls. A 0.6B model's KV cache is small, so attention over the full cache is cheap, and eviction makes up for it with longer answers.
- **Eviction makes answers longer:** at small budgets the model loses its place and runs to the 8,192-token cap. Scissorhands at budget 512 on MATH-500 hits the cap on 98% of answers (full cache: 26%), raising energy per answer from 5,481 J to 7,558 J while accuracy falls from 63.0% to 18.8%.
- **Retrieval tasks separate the methods:** on planted needles, LRU + span pooling keeps 95.8–99.2% at 87–97% evicted, as does SnapKV at budget ≥ 1024 (91.7–95.0%). VASE-DKV (45.0%), H2O (21.7%) and plain LRU (46.7%) lose most needles at budget 1024, and random and recent-window eviction find none below budget 4096.
- **Scissorhands beats naive eviction but not the full cache:** on MATH-500 at budget 1024, Scissorhands scores 39.2% against 16.2% (random) and 15.8% (recent window), but never matches the full cache's 63.0% below budget 4096.
- **Trade-offs:** H2O runs in vLLM, which pre-allocates ~36 GB of GPU memory whatever the budget, so peak reserved memory shows no saving; the KV blocks actually in use do fall (70–85% fewer in our L4 planted-fact sweep).
- **What did not work:** GPQA and AIME 2026 are near the floor for a 0.6B model: 13.1% on GPQA, below the 25% chance rate because 64% of answers hit the token cap, and 3 of 30 on AIME. Eviction's effect on accuracy there falls within the standard error.

![MATH-500, full sweep: accuracy, time, energy per correct answer, generated tokens, cut-off answers and evicted KV by budget](results/qwen3_0.6b/figures/summary_math500.png)
![Planted needles, full sweep: the same six metrics by budget](results/qwen3_0.6b/figures/summary_planted.png)

Figures for GPQA and AIME 2026 are in [`results/qwen3_0.6b/figures/`](results/qwen3_0.6b/figures/) (`summary_<task>.png`; one plot per metric in the subfolders). Redraw them with `python scripts/plot_summary.py`.

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude | Code assistance for the VaSE decode-loop optimizations, the profiling and plotting scripts, the Scissorhands harness, the LRU harness (cheaper tracking, fp16 attention, CUDA graphs, pooling and question scoring), the cross-harness orchestrator, the H2O sweep integration and the GCP deploy scripts; help editing the README, result summaries and slides, and drafting the LRU section of the report | **VaSE** (`src/hpml_26_project_team1/eval/reasoning_tasks/`): `impls.py`, `cuda_graph.py`, `generation_utils.py`, `modified/transformers/cache_utils.py`, `profiling/`, `plot.py`, `log_wandb.py`<br>**Scissorhands** (`scissorhands-kv/`): the harness and `results/SUMMARY_*.md`<br>**LRU** (`lru-kv/`): the harness (`lru/`, `eval_*.py`), `tests/`, `deploy/`, `upload_wandb.py`, `make_runs_summary.py`<br>**Sweep**: `orchestrate.py`, `combine_results.py`, `deploy/`, `scripts/plot_summary.py`<br>**Docs**: README | Every change was reviewed and committed by a team member. All code changes were verified by hand and evaluated with before-and-after runs to confirm the intended effect: the optimized decode gives identical teacher-forced logits to the original, the cheaper LRU tracking gives identical answers on all 360 needle runs, profiles and energy runs compare each change with the run before it, and the test suite passes on the GPU machine. |
| GitHub Copilot | Boilerplate, debugging, and help exploring the Tangram codebase to integrate H2O, background research on papers and documentation, Tangram environment and GCP GPU setup, editing the H2O report sections and slides, and the W&B figure script | **H2O** (`baselines/h2o/`): parts of `patches/tangram-h2o.patch`, `common.py`, `benchmark.py`, `longbench.py`, `planted.py`, `evaluate.py`, `evaluation/`, `setup.sh`, `bootstrap_tangram.sh`, `wandb_import.py`.<br>**Docs**: H2O report section and slides. | I reviewed every change by hand. The parity test (no eviction) matched dense outputs exactly, unit tests checked H2O scoring against an independent reference, and every reported number was checked against the raw result files. |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the MIT License. See [`LICENSE`](LICENSE). The vendored VaSE code keeps its own MIT license ([`reasoning_tasks/LICENSE`](src/hpml_26_project_team1/eval/reasoning_tasks/LICENSE)). The H2O harness applies a patch (`baselines/h2o/patches/tangram-h2o.patch`) to [Tangram](https://github.com/aiha-lab/TANGRAM), which is built on vLLM (Apache-2.0); Tangram is downloaded at setup and not redistributed here.

```bibtex
@misc{team1_2026hpml,
  title  = {Energy-Aware KV Cache Optimization for Efficient LLM Inference},
  author = {Kumar, Kushal and Krasner, Daniel and DeMasi, Daniel and Koval, Veronica},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/kk3931/HPML-26-Project-Team1}
}
```

**Contact:** open a GitHub Issue, or email the team member who built the part:

| Member | Part | Email |
| --- | --- | --- |
| Kushal Kumar | VaSE harness (`src/hpml_26_project_team1/eval/reasoning_tasks/`) | kk3931@columbia.edu |
| Daniel Krasner | Scissorhands (`scissorhands-kv/`), GCP deployment | dk3460@columbia.edu |
| Daniel DeMasi | H2O in vLLM/Tangram (`baselines/h2o/`) | djd2196@columbia.edu |
| Veronica Koval | LRU with span pooling (`lru-kv/`) | vtk2106@columbia.edu |
