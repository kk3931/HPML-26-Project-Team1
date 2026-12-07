# Findings

Report- and demo-ready findings, each with its evidence. Setup unless stated: Qwen3-0.6B, bf16,
one A100-SXM4-40GB, 8 rollouts per question (10 questions in findings 1-12, full datasets in 13), `max_tokens` 8192; details and raw tables in
`Worklog.md`, results in `results/`, profiles in `profiling/`.

## Research question

KV-cache eviction methods such as VaSE are proposed to make long reasoning cheaper by keeping
the cache at a fixed budget. We ask what actually determines the energy of generating with them:
the eviction algorithm, or the implementation around it.

Hypothesis: on a GPU, decode for these models is dominated by implementation overhead (cache
management, CPU-GPU synchronization, kernel launches), so energy is roughly baseline power x
time, and implementation choices change energy per correct answer as much as the eviction
algorithm does. Removing the overhead should both lower energy directly and make eviction's own
saving (less attention work) a larger, more visible share of each step.

We decompose the energy saving relative to HF's default dense generation into levels, each
measured as energy per correct answer at equal accuracy (math and GPQA):

| Level | What changes | Status |
|---|---|---|
| Cache implementation | dense `DynamicCache` -> pre-allocated cache + fused attention (no-eviction control) | measured: -37% J per correct answer on math (finding 1) |
| `nosync` | remove per-step CPU-GPU synchronizations (finding 9) | measured: steps 1.03-1.08x faster; no measurable change in GPU energy per token |
| `cudagraph` | remove per-step kernel-launch overhead (CUDA graphs) | measured: steps 3.4-3.7x faster; GPU energy per token -43% to -62% (finding 10) |
| Eviction algorithm | control -> VASE-ATTNV / VASE-DKV at a budget | measured on `cudagraph` (finding 11): energy per token -15% to -45% at 67-92% of the KV entries removed; energy per correct answer -20% for VASE-DKV on math at budgets 1024-2048, not for VASE-ATTNV |

Every level must keep VaSE's outputs: teacher-forced logits identical to the previous level, and
accuracy unchanged within noise in the macro sweeps; otherwise a saving could come from computing
something different. Faster levels also make larger sweeps affordable, which accuracy claims
need (standard error ~12 points at 10 questions, finding 6).

Findings 1, 2, 9 and 10 measure the levels; 3-5 and 8 describe the overheads and measurement;
6 and 7 bound what the 10-question sweeps can claim; finding 13 repeats the eviction level on the
full datasets and is the reference for it; findings 14 and 15 cover cut-off rollouts and batch 32.

**Summary of the 10-question sweeps** (`results/postreboot/`; Qwen3-0.6B, `max_tokens` 8192, 10
questions x 8 rollouts per config, the 4 configs VASE-ATTNV and VASE-DKV at budget 1024 and as
no-eviction control, all three impls in one session; one A100-SXM4-40GB per config, 8 running at
once; GPU energy from Zeus). Each row pools the 4 configs: accuracy is their mean; J per token and
J per correct answer are total energy over total tokens / correct rollouts; power is total energy
over total batch time; "batch time" is the batch times summed over the 4 configs. J per question
is the energy of one question's 8 rollouts (one batch; `energy_per_batch_j` in `metrics.json`,
`J/batch` in `aggregate_results.py`), averaged over the 40 questions.

| Task | Impl | Accuracy | Tokens / rollout | J / token | J / question | J / correct | Avg GPU power | Batch time |
|---|---|---|---|---|---|---|---|---|
| Math (MATH-500) | baseline | 78.8% | 3,283 | 0.503 | 13.2 kJ | 2,096 | 82 W | 108 min |
| | nosync | 77.8% | 3,318 | 0.513 (+2%) | 13.6 kJ | 2,187 (+4%) | 94 W | 97 min (0.90x) |
| | cudagraph | 76.9% | 3,312 | 0.239 (-52%) | 6.3 kJ | 1,029 (-51%) | 152 W | 28 min (0.26x) |
| GPQA (diamond) | baseline | 9.1% | 6,514 | 0.475 | 24.7 kJ | 34,115 | 97 W | 171 min |
| | nosync | 11.6% | 6,410 | 0.470 (-1%) | 24.1 kJ | 26,033 (-24%) | 97 W | 165 min (0.97x) |
| | cudagraph | 11.3% | 6,276 | 0.250 (-47%) | 12.5 kJ | 13,922 (-59%) | 171 W | 49 min (0.29x) |

Accuracy differences are within the ~12-point standard error at 10 questions (finding 6), and
GPQA J per correct answer rests on 7-9 correct rollouts out of 80 per config; read the J per token
column. `cudagraph` roughly halves GPU energy per token on both tasks and takes 3.5-3.9x less time;
`nosync` changes neither energy nor (beyond ~5-10%) time.

## Where this is headed: utilization first, then occupancy

Two different inefficiencies, tackled in order:

| Step | Problem | What we did | Status |
|---|---|---|---|
| 1. Utilization | The GPU waited on the CPU: it ran kernels only ~37% of each decode step, but drew its idle-power floor the whole time. | `cudagraph` (finding 10): ~97% busy, energy per token about halved. `nosync` changed nothing. | Measured on the full datasets (finding 13) |
| 2. Eviction at a useful batch size | At batch 8 a step is mostly fixed cost, so reading a smaller cache saves little. | Batch 32 (finding 15): J/token falls 34-63% and eviction's own saving roughly doubles. | Measured on 50 questions (finding 16) |
| 3. Occupancy | A batch runs until its longest rollout ends. Eviction raises the share of rollouts that hit the token cap (finding 14), so late steps run few rows: little work per step, most of the cost fixed. | Not yet. Idea: detect rollouts that will not finish correctly and stop them early. | Hypothesis; feasibility offline test first |

Utilization is how much of a step the GPU spends running kernels; occupancy is how many rollouts
are still active in it. A GPU can be 97% busy with two rows running, and that step costs about
as much energy as one with eight. A predictor would address occupancy; utilization is already
~97%.

**The setting is simplified.** Every result here comes from one harness setting, and the
conclusions should be read with it:
- A batch is the rollouts of one question: same prompt, same cache length in every row, correlated
  difficulty. The code assumes one cache length, eviction step and position for all rows, so
  different prompts in a batch are not supported (padded prompts would be attended).
- Rows that finish leave the batch within 16 steps and are not refilled. A serving engine would
  refill the slot, so killing a spiller would free a slot (throughput) instead of shortening the
  batch.
- One model (Qwen3-0.6B), `max_tokens` 8192, one eviction window (residual 64), one trial per
  config, one GPU per config (~6% spread).
- Energy is GPU only, measured per batch; accuracy is the mean over rollouts (one-sample
  accuracy), not best-of-n.

## Working notes: claims we want to support (not findings)

**Claim 1. J/correct has a sweet spot in the token budget, and accuracy alone does not reveal it.**
Evidence in finding 16: VASE-DKV on math, 25-30% below the control at 1024-2048 on 0.6B and 4B (8%
on 8B), larger and deeper at batch 32; VASE-ATTNV rarely beats its control, while losing only 2-5
accuracy points. No clear sweet spot on GPQA. Still needed: dependence on `max_tokens`, a second trial.

**Claim 2. Eviction sometimes elicits reasoning that goes nowhere (longer, non-finishing rollouts), and
stopping such rollouts early would recover energy.** Parts, with status:
1. Eviction raises the share of rollouts that hit the token cap: supported (findings 14, 17).
2. Those rollouts are unproductive: mostly supported (correct among cut-off: GPQA 1-8%; math 4-25% at
   control on 4B and 8B). Loops explain them on 0.6B only; on 4B and 8B they are long, non-repeating
   reasoning (finding 17).
3. They can be recognised early, without touching rollouts that would finish: untested.
4. Stopping them saves energy at no accuracy cost: only modelled (finding 17); needs an in-loop run.
5. The two claims meet in one figure: J/correct against budget with and without early stopping.

## Measurement methods

Five kinds of runs, each answering a different question. All use Qwen3-0.6B, 8 rollouts per
question, and two eviction methods (VASE-ATTNV, VASE-DKV) at budget 1024 plus the no-eviction
control (budget = `max_tokens`).

| Run | Question it answers | Questions | Stops at EOS | Measures | Tool |
|---|---|---|---|---|---|
| Profile | Why is a decode step slow, and how much faster is an impl? | 1 (question 0) | no | time per decode step, GPU busy time, kernel launches and CPU-GPU syncs per step | `profiling/profile_decode.py` |
| Equivalence | Does an impl compute the same thing as baseline? | 2 (questions 0, 1) | yes | logit differences against baseline, token agreement | `profiling/check_equivalence.py` |
| Macro sweep | Does the impl change accuracy or GPU energy in real use? | 10 (the first 10) | yes | accuracy, GPU energy (J per token, J per correct answer), wall time | `vase.py --n_examples 10 --zeus` |
| Full sweep | Same as the macro sweep, with enough questions for accuracy claims | all (500 math, 198 GPQA) | yes | same as the macro sweep | `vase.py --zeus` |
| Energy per step | Where does an impl's energy saving come from? | 1 (question 0) | no | GPU energy, time and power over 256 decode steps; idle power | `profiling/energy_decode.py` |

**Profile.** Generates 1,536 tokens for 8 rollouts of one question and ignores EOS, so every impl
does identical work in every step and the rows never leave the batch. Step time is measured with
CUDA events over decode steps 1100-1163 (past the budget; the window contains one eviction),
3 timed runs. GPU busy time, launches and synchronizations per step come from a separate
profiler trace of the same steps. The result is a mechanism measurement: it depends on batch
size, cache length and code path, not on what the model writes, so one question is enough
(sd across runs about 0.05 ms per step). It reports no accuracy or energy.

**Equivalence.** Two checks, both seeded. (1) Teacher-forced: baseline generates a reference
sequence; the same tokens are then fed through baseline and through the impl, and the logits
are compared at every step (max absolute difference, top-1 agreement). This tests that the impl
computes the same function. (2) Sampled: both generate with the same seed; outputs agree up to
the step after the first rollout finishes, then differ because the impls shrink the batch at
different steps and so consume the random numbers differently (a sampling difference, not a
numerical one). Exactness holds or fails, so two questions that exercise graph replay, eviction
and batch shrinking are enough.

**Energy per step.** The profile's setup (one question, 8 rollouts, EOS ignored, fixed seed) with
a Zeus window over decode steps 1100-1355. The impls run interleaved in one process on one GPU,
in a rotated order each of 3 rounds, after one untimed warmup generation per impl; idle power is
measured for 15 s before and after.

**Macro and full sweeps.** Real generation: sampling unseeded, up to `max_tokens` 8192, stopping
at EOS, with GPU energy from Zeus on the GPU that runs the batch. The outcomes (accuracy, energy
per answer) depend on which tokens are sampled and when rollouts end, so they vary strongly
between questions (finding 6), and a difference between impls needs many questions to show. The
macro sweep is the 10-question pilot used while developing an impl; the full sweep is the same
run on the whole dataset and is only run for the final impl and its baseline, in the same
session and at the same concurrency.

All runs compare an impl with baseline measured in the same session; profile and sweep numbers
from different sessions (driver, kernel or machine updates) are not comparable.

## 1. Most of the energy saving against dense comes from the KV-cache implementation, not eviction

| Math, max_tokens 8192 | Accuracy | J per correct answer |
|---|---|---|
| Dense (HF `DynamicCache`) | 80.0% | 3904 |
| No-eviction control (ATTNV path) | 80.0% | 2458 (-37%) |
| No-eviction control (DKV path) | 75.0% | 2863 (-27%) |

On GPQA, J per token drops from 1.016 (dense) to 0.611 / 0.619 (controls), about -40%.

- The no-eviction control runs VaSE's eviction code path with the budget at or above
  `max_tokens`, so it never evicts: a pre-allocated KV cache written in place, attended with the
  fused `flash_attn_with_kvcache` kernel. It computes the same model as dense; accuracy agrees
  within noise (standard error ~12 points at 10 questions).
- Mechanism: HF's `DynamicCache` appends each token with `torch.cat`, copying the whole cache
  every decode step. In a dense decode profile this copy is 17.8% of GPU-busy time
  (`CatArrayBatchedCopy`), and dense's cost per token grows with sequence length while the
  pre-allocated cache's does not (`results/figures/*decode_cost.png`).
- Consequence: dense vs. eviction comparisons mix two effects. We use the no-eviction control as
  the baseline for eviction (same code path, apples to apples) and report dense -> control
  separately as the cache-implementation effect.

## 2. Eviction adds a smaller, budget-dependent saving on top of the control

| Math, J per correct answer | 512 | 1024 | 2048 | control |
|---|---|---|---|---|
| VASE-ATTNV | 4784 | 2754 | 2283 | 2458 |
| VASE-DKV | 2228 | 2243 | 2196 | 2863 |

- VASE-DKV stays at ~2200 J per correct answer across budgets 512-2048, 10-23% below the
  controls; VASE-ATTNV only beats its control at 2048.
- Small budgets can cost more overall: at ATTNV 512, 48 of 80 rollouts ran to the 8192-token
  limit (dense: 16 of 80) and accuracy fell to 62.5%, so the lowest J per token (0.56) gave the
  highest J per correct answer. Lost context plausibly makes it harder for the model to finish.

## 3. Prefill repeats identical work for every rollout

The harness expands one question into `bs` identical rows (8 for math and GPQA) and prefills
them as one batch: rows x prompt tokens (math question 0: 8 x 71 = 568 tokens), the same
computation 8 times, and 8 identical copies of the prompt's KV cache. A serving system would
prefill the prompt once and share its cache across rollouts (prefix sharing). For these
short-prompt reasoning tasks the cost is small: prefill is ~0.04-0.1% of a config's energy
(dense math: 0.108 of 249.9 kJ). It grows with prompt length (long-context tasks) and batch size.

## 4. Decode is overhead-bound, so energy is mostly baseline power x time

- Decode is >99.9% of generation time; a step takes 31-36 ms, while reading the 0.6B model's
  ~1.2 GB of weights takes ~1 ms at A100 bandwidth.
- First-pass profile: the GPU is busy ~20% of each decode step; the rest is Python / HF /
  kernel-launch overhead, and the loop synchronizes CPU and GPU several times per step. Average
  power is ~100 W of the GPU's 400 W. (Being re-measured with `profiling/profile_decode.py`.)
- Consequence: absolute J per token reflect this implementation as much as the methods. Removing
  the overhead (optimizations in `impls.py`) should lower energy and make attention, and so
  eviction, a larger share of each step.

## 5. Each batch waits for its longest rollout

Rollouts of a question finish at different lengths; finished rows are dropped but not refilled,
so batch occupancy is 64-76% over a decode and the GPU runs ever-smaller batches toward the end.
Configs with long rollouts take longer (ATTNV 512: 80k decode steps vs. ~45k for the others).

## 6. Uncertainty comes from the number of questions, not rollouts

Subsampling 1 or 3 of the 8 rollouts per question leaves mean accuracy unchanged; the standard
error is 10-15 points at 10 questions either way. Fewer rollouts save little time (65-76% of
the steps with 1 rollout, 84-90% with 3): step time barely depends on batch size and each batch
lasts as long as its longest rollout. More questions, not fewer rollouts, is the efficient way
to tighten results.

## 7. GPQA with this model and data: energy only

Every config scores below chance (25%, four choices): dense 15.0%, eviction 1.2-11.2%. Many
rollouts hit the length limit without an answer (dense 32 of 80). The harness's GPQA file has the
correct answer as option A for all 198 questions (choices not shuffled), so scores also depend on
the model's letter preference and are not comparable to standard GPQA evaluations.

## 8. Measuring energy correctly

- Zeus windows synchronize CUDA at their start and end, so they cover exactly the GPU work
  launched inside them.
- NVML's energy counter updates in steps: windows of a few ms can read 0 J or catch a whole
  update (one 4 ms window read 6.9 J); only aggregate short windows (prefill, postprocess).
- The first batch of each process includes one-time CUDA initialization (~0.4 s, 30-50 J).
- GPU energy only: CPU / DRAM counters are shared by concurrent processes.
- GPUs of one machine differ in power. The identical workload (math VASE-DKV 1024, 3 interleaved
  rounds, all 8 GPUs at once) took 2.71-3.03 J/step on GPUs 1-7 for baseline and 1.28-1.45 J/step
  for `cudagraph` (a spread of +-6%), and 3.48 and 1.56 J/step on GPU 0 (+21% and +16%), at
  identical step times; idle power is 80 W on GPU 0 against 61-69 W. So energy of configs that
  ran on different GPUs carries ~6% from this alone (+16-21% on GPU 0). GPU 0 is kept free for
  development, runs use GPUs 1-7, and `config.json` records the GPU index (from the full sweep on).
  The three 10-question configs that had run on GPU 0 were rerun on GPUs 1-5; the originals are in
  `results/gpu0_runs/`.

## 9. VaSE's decode loop synchronizes CPU and GPU ~34 times per step

PyTorch queues GPU work asynchronously: Python launches kernels and moves on while the GPU runs
them. Reading a GPU value on the CPU (`.item()`, `int(t)`, `if t:`) forces a *synchronization*:
the CPU waits until every queued kernel has finished, so CPU and GPU take turns instead of
overlapping. In an overhead-bound loop (finding 4) a step then costs about CPU time + GPU time
rather than max(CPU time, GPU time).

Two places in VaSE's loop synchronize every decode step:

1. **Per layer, deciding whether to evict (28 per step for Qwen3-0.6B).** Each layer has its own
   cache object, and after its attention it reads the cache length back from the GPU
   (`modified/transformers/cache_utils.py`, `EvictLayer.post_attention_update`):

   ```python
   self.cache_seqlens += n_new                               # length counter lives on the GPU
   cur_len = int(self.cache_seqlens[0].item())               # GPU -> CPU read: synchronizes
   if is_decode and cur_len > self.token_budget and cur_len % self.residual_length == 0:
       self._run_eviction(cur_len)
   ```

   All 28 layers always hold the same length, which only changes by one token per step, so the
   value is known on the CPU without asking the GPU.

2. **Per step, checking for finished rollouts (2-3 per step).** After sampling, the loop checks
   whether any rollout produced EOS, to drop it from the batch (`generation_utils.py`,
   `batch_exist_generate`):

   ```python
   if finished.all():                                        # truth value of a GPU tensor
       break
   active_local = ~finished[cur_to_orig]
   if active_local.sum().item() < cur_to_orig.shape[0]:      # GPU -> CPU read
       active_indices_local = torch.nonzero(active_local, ...).squeeze(-1)
       current_cache.batch_select_indices(active_indices_local)
   ```

The eviction itself (every 64 steps) and EOS detection (after the last layer and sampling) do
not need these per-step reads; only the bookkeeping does.

**Fix (impl `nosync`, `impls.py`):** `EvictLayer` mirrors the cache length in a Python int
(`host_cache_len`), and the loop checks for finished rollouts every 16 steps (`check_every`);
rollouts that finished in between are fed EOS until the check drops them, so outputs are
unchanged but up to 15 extra steps are spent on them.

**Remaining synchronizations under `nosync` (~4 per step, `sync_sources.txt`):** transformers'
attention-mask check (`masking_utils.flash_attention_mask`, run because the loop passes an
`attention_mask` that the patched attention does not use), the top-p sampler
(`logits_process.py`), and ~2.5 per step from code outside the harness and transformers.

**Results** (steady window = decode steps 1100-1163, budget 1024 and no-eviction control, 3 timing
runs; `profiling/RESULTS.md`):

- Synchronizations per step 33-34 -> 3.1-4.0; kernel launches (~1,700 per step) and GPU busy time
  (~11.5 ms) unchanged.
- Step time 1.01-1.08x faster (re-profiled after a driver and kernel update, all impls in one
  session: 1.03-1.08x) (math: 33.2 -> 30.9 ms for VASE-ATTNV at budget 1024; 31.0 -> 30.8 ms
  for the DKV control). GPU busy stays ~37% of the step: the CPU still launches every kernel one
  by one, so the step is launch-bound, not wait-bound (finding 4).
- Teacher-forced logits identical to baseline (max |difference| 0, top-1 agreement 100%) on 2
  questions per config.

**Macro sweeps** (10 questions x 8 rollouts, `max_tokens` 8192, budgets 1024 and control),
`nosync` against baseline run in the same session (`results/postreboot/`): J per token changes by
-8% to +10% across the 8 math and GPQA configs (math -8%, +1%, +10%, +7%; GPQA +4%, -3%, -6%, +2%),
with no consistent direction (each impl ran on a different GPU, so ~6% of this is the GPU, finding
8). Average GPU power is 84-118 W against 78-105 W for baseline.

An earlier comparison against a baseline from another session (`baseline_recheck`) showed +4% to
+20% on math; it does not reproduce. The same baseline code gives J per token that differs by up
to 30% between sessions: VASE-ATTNV control on math took 0.655, 0.639 and 0.465 J/token in three
sessions, with average power of 102, 115 and 79 W. Part of this is the GPU: the first two
sessions ran math on GPU 0, the third on GPU 1 (finding 8); the rest (driver update, 8 GPUs
running at once) is not separated. So only comparisons within one session and GPU assignment
count, and a single 10-question sweep resolves only large effects.

So `nosync` makes steps 3-8% faster and has no measurable effect on GPU energy per token. Energy
here is GPU energy only (Zeus on one GPU; host CPU not included).

## 10. CUDA graphs cut decode step time 3.5x and GPU energy per token by about half

After `nosync` the step is still launch-bound (finding 4): ~1,700 kernels launched from Python
keep the GPU busy ~37% of a ~30 ms step. Impl `cudagraph` (`cuda_graph.py`) records one decode
step as a CUDA graph and replays it with a single launch. Prefill and the eviction step (every
64 steps) run eagerly, and the graph is recorded again when the batch shrinks. Three things that
a replay cannot do from Python are moved to the GPU or around the graph: the position written to
the query buffer is a GPU tensor, the cache-length counters are advanced by the replay code, and
decode steps pass no attention mask (the patched attention ignores it; building it reads a GPU
value).

**Profile** (`profiling/postreboot/`: all impls in one session; one question, steps 1100-1163):

| Impl | Step ms | GPU busy | Launches / step | Syncs / step | Decode tokens/s |
|---|---|---|---|---|---|
| baseline | 31.5-32.5 | 36-37% | 1,661-1,705 | 33-34 | 248-256 |
| nosync | 29.4-31.5 | 37-39% | 1,659-1,704 | 3-4 | 254-273 |
| cudagraph | 8.6-9.5 | 93-98% | 45-88 | 2-3 | 890-932 |

Ranges over the 8 configs (math and GPQA, VASE-ATTNV and VASE-DKV, budget 1024 and control).
Speedup over baseline: 3.4-3.7x. The GPU's own busy time also falls (~11.6 to ~8.5 ms), which I
expect comes from back-to-back kernels and the skipped mask construction; not isolated.

**Same outputs:** teacher-forced logits identical to baseline (max |difference| 0, top-1 100%)
in all 8 configs on 2 questions each, and graph replay equals eager execution bit for bit on a
small model through evictions and a batch shrink (`tests/test_cuda_graph.py`).

**Macro sweeps** (same settings as in finding 9, same session as the baseline):

| Config | J/token baseline | J/token cudagraph | Change | Avg GPU power (W) |
|---|---|---|---|---|
| Math VASE-DKV 1024 | 0.578 | 0.222 | -62% | 78 -> 152 |
| Math VASE-DKV control | 0.500 | 0.262 | -48% | 92 -> 164 |
| Math VASE-ATTNV 1024 | 0.471 | 0.216 | -54% | 78 -> 141 |
| Math VASE-ATTNV control | 0.465 | 0.259 | -44% | 79 -> 154 |
| GPQA VASE-DKV 1024 | 0.418 | 0.213 | -49% | 89 -> 158 |
| GPQA VASE-DKV control | 0.530 | 0.281 | -47% | 105 -> 177 |
| GPQA VASE-ATTNV 1024 | 0.470 | 0.235 | -50% | 105 -> 176 |
| GPQA VASE-ATTNV control | 0.489 | 0.278 | -43% | 88 -> 173 |

The GPU draws about twice the power because it is now busy ~95% of the time, and each step takes
3.5x less time, so energy per token falls by 43-62%. The sweep took 13 minutes instead of 45.
Energy per correct answer falls by 36-74% (it also moves with the accuracy differences below).

- Accuracy: math is 1-2.5 points lower than baseline in all four configs (77.5, 76.3, 75.0,
  78.8% against 78.8, 78.8, 76.3, 81.3%); GPQA moves by -2.5 to +7.5 points. All within the
  ~12-point standard error at 10 questions, but the math differences share a sign: check on the
  full dataset.
- Output length (mean tokens per rollout, 4 configs x 10 questions x 8 rollouts): math 3,283
  baseline, 3,318 `nosync`, 3,312 `cudagraph`; GPQA 6,514, 6,410, 6,276. Differences from baseline
  (paired by config and question, mean +- SE): math `nosync` +35 +- 96, `cudagraph` +29 +- 99;
  GPQA `nosync` -105 +- 106, `cudagraph` -238 +- 90. The last one is 2.7 standard errors (3.7%
  shorter) and one of four comparisons; the logits are identical, so I do not expect a real
  difference. The full-dataset run will show.
- Eviction against the control under `cudagraph`: finding 11.
- Measured on Qwen3-0.6B with 8 rollouts per question; peak GPU memory is unchanged (2.7-3.3 GB).
  Not tested on the larger Qwen3 models or GLM.

### Where the energy saving comes from

The profile shows `cudagraph` does the same kernels (GPU busy time ~11.6 -> ~8.5 ms) in 3.5x less
time, yet energy falls by about half. To attribute it, GPU energy was measured per decode step
(`profiling/energy_decode.py`, `profiling/postreboot/energy/`):

- **Model and hardware:** Qwen3-0.6B, bf16, flash-attention 2.8.3; one NVIDIA A100-SXM4-40GB per
  config, 8 configs running at once; driver 580.196.07, kernel 7.0.0-1018-aws, torch 2.4.1,
  transformers 5.0.0, Zeus 0.16.0 (NVML energy counter; the window synchronizes the GPU at both
  ends).
- **Workload:** question 0 of MATH-500 (71-token prompt) and of GPQA diamond (125-token prompt),
  expanded to 8 rollouts, sampled with a fixed seed, EOS ignored so every impl does identical work;
  1,357 new tokens. Eviction cache with residual 64; budget 1024 (VASE-ATTNV with 256 large-value
  tokens, smoothing on; VASE-DKV) and a control with a budget above prompt + generation (1,472).
- **Measurement:** energy over decode steps 1100-1355 (256 steps; the budget-1024 window holds 4
  evictions), 3 rounds with the impls interleaved and rotated, after one warmup generation per
  impl. Idle power: 15 s with no work, before and after (59-84 W, mean 66 W; the reading rises by
  1-10 W over the run as the GPU warms).

Pooled over the 8 configs (math and GPQA, 4 configs each; sd over rounds within a config is
0.01-0.10 J):

| Impl | Time / step | GPU power | Energy / step | idle power x time | above idle |
|---|---|---|---|---|---|
| baseline | 34.7 ms | 86 W | 2.97 J | 2.27 J | 0.70 J |
| nosync | 32.6 ms | 93 W | 3.02 J | 2.13 J | 0.88 J |
| cudagraph | 9.0 ms | 153 W | 1.38 J | 0.59 J | 0.79 J |

"idle power x time" uses each config's own measured idle power; "above idle" is the rest. Per
config, baseline takes 2.59-3.83 J/step at 71-112 W and `cudagraph` 1.26-1.61 J/step at 142-170 W
(a step carries 8 rows, so 0.37 and 0.17 J per token, in line with the sweeps' -43% to -62%).

- **The saving is the idle floor.** Of the 1.59 J/step saved (-54%), the idle-power term accounts
  for 1.68 J and the part above idle rises by 0.09 J. The work itself (0.7-0.9 J/step) does not
  get cheaper; the GPU stops spending ~66 W of floor power during the ~25 ms per step it used to
  wait for the CPU. With a lower floor of 50 W, the floor still carries 58% of baseline energy
  and 1.28 of the 1.59 J saved; at 60 W, 1.54 J.
- **`nosync` saves time but not energy:** its floor term falls by 0.14 J (6% shorter steps) while
  the part above idle rises by 0.18 J (the GPU draws 7 W more once the CPU stays ahead), so
  energy per step is unchanged.
- **Limits:** one of the 8 configs (math VASE-ATTNV 1024) ran on GPU 0, which uses 16-21% more
  energy for the same work (finding 8); without it the pooled baseline and `cudagraph` energy per
  step are 2.85 and 1.35 J (-53%), so the conclusion holds. The floor is an estimate. The idle reading depends on temperature and possibly on
  the 7 neighbouring GPUs being busy, and a GPU waiting inside the decode loop may draw more than a GPU
  with no process. Zeus step times are wall-clock between two synchronizations and run 5-10% above
  the CUDA-event times of the profile table (math VASE-ATTNV control: 42.8 ms for baseline against
  32.5 ms in the profile; not explained). One question per dataset; GPU energy only (the CPU,
  busy launching kernels in the baseline, is not measured).


## 11. Under `cudagraph`, eviction lowers energy per token; energy per correct answer only for VASE-DKV on math

Setup as in finding 10 (`cudagraph`, Qwen3-0.6B, 10 questions x 8 rollouts, `max_tokens` 8192,
`results/postreboot/`), budgets 512, 1024, 2048, 4096 and the control (budget = `max_tokens`),
one config per GPU on GPUs 1-7 (so ~6% of any difference between configs can be the GPU, finding
8). Eviction ratio: share of the KV entries created during generation that eviction removed
(token-weighted over rollouts; `plot.py`). Changes are against the method's own control.

| Math | Ratio | Accuracy | J / token | J / correct | Peak KV / rollout | Tokens / rollout |
|---|---|---|---|---|---|---|
| VASE-DKV control | 0% | 76.2% | 0.262 | 1,113 | 384 MB | 3,237 |
| 4096 | 25% | 80.0% | 0.259 (-1%) | 1,027 (-8%) | 283 MB (-26%) | 3,172 |
| 2048 | 49% | 77.5% | 0.209 (-20%) | 894 (-20%) | 201 MB (-48%) | 3,312 |
| 1024 | 67% | 77.5% | 0.222 (-15%) | 891 (-20%) | 123 MB (-68%) | 3,111 |
| 512 | 86% | 67.5% | 0.179 (-32%) | 988 (-11%) | 66 MB (-83%) | 3,725 |
| VASE-ATTNV control | 0% | 78.8% | 0.259 | 1,039 | 374 MB | 3,155 |
| 4096 | 30% | 77.5% | 0.305 (+18%) | 1,347 (+30%) | 285 MB (-24%) | 3,420 |
| 2048 | 52% | 76.2% | 0.254 (-2%) | 1,172 (+13%) | 201 MB (-46%) | 3,518 |
| 1024 | 73% | 75.0% | 0.216 (-17%) | 1,079 (+4%) | 124 MB (-67%) | 3,747 |
| 512 | 89% | 70.0% | 0.184 (-29%) | 1,248 (+20%) | 66 MB (-82%) | 4,748 |

| GPQA | Ratio | Accuracy | J / token | J / correct | Peak KV / rollout | Tokens / rollout |
|---|---|---|---|---|---|---|
| VASE-DKV control | 0% | 15.0% | 0.281 | 10,834 | 688 MB | 5,793 |
| 4096 | 38% | 10.0% | 0.256 (-9%) | 15,391 (+42%) | 442 MB (-36%) | 6,004 |
| 2048 | 67% | 10.0% | 0.222 (-21%) | 13,535 (+25%) | 237 MB (-66%) | 6,110 |
| 1024 | 84% | 8.8% | 0.213 (-24%) | 15,988 (+48%) | 125 MB (-82%) | 6,563 |
| 512 | 92% | 2.5% | 0.156 (-45%) | 44,573 (+311%) | 66 MB (-90%) | 7,165 |
| VASE-ATTNV control | 0% | 13.8% | 0.278 | 11,675 | 686 MB | 5,776 |
| 4096 | 37% | 8.8% | 0.315 (+13%) | 21,142 (+81%) | 444 MB (-35%) | 5,870 |
| 2048 | 67% | 12.5% | 0.259 (-7%) | 12,506 (+7%) | 240 MB (-65%) | 6,038 |
| 1024 | 85% | 7.5% | 0.235 (-16%) | 21,810 (+87%) | 125 MB (-82%) | 6,971 |
| 512 | 93% | 2.5% | 0.179 (-36%) | 57,216 (+390%) | 66 MB (-90%) | 7,981 |

- **Energy per token falls as more entries are evicted**, for VASE-DKV on both tasks (math -1% to
  -32%, GPQA -9% to -45% from 25-38% to 86-92% removed) and for VASE-ATTNV from 1024 down (math
  -17% to -29%, GPQA -16% to -36%). VASE-ATTNV at budget 4096 is higher than its control on both
  tasks (+18%, +13%), more than the ~6% GPU spread and unexplained; VASE-DKV does not show it.
- **Energy per correct answer:** VASE-DKV on math is 20% below the control at budgets 1024 and
  2048 with unchanged accuracy (77.5% against 76.2%), and 11% below at 512, where accuracy falls
  9 points. VASE-ATTNV on math is not below its control (+4% to +30%): it generates more tokens
  (3,747 at budget 1024 against 3,155, and 4,748 at 512), which offsets the cheaper steps.
- **GPQA:** accuracy is 2.5-15% (standard error ~12 points at 10 questions), so energy per correct
  answer follows a handful of correct rollouts and ranks nothing; read energy per token.
- **Peak KV cache per rollout** falls with the ratio (-24% to -90%), more than energy per token:
  the attention that reads the cache is ~14-17% of GPU time at the ~1.2k entries of the profile
  window (findings 4 and 10), and the cache grows toward 8k entries only late in long rollouts.
- **Dense** (`nosync` loop, no pre-allocated cache) uses 0.714 J/token on math and 0.877 on GPQA
  against 0.26-0.28 for the controls, but the controls run `cudagraph`; under `nosync` the control
  uses ~0.5 (finding 9), so about 1.4x of the dense gap is the cache implementation.
- One trial of 10 questions per config and ~6% GPU spread: differences below ~8% are not resolved.
  The full-dataset sweep is the reference.

## 12. Raising `max_tokens` from 8192 to 16384 does not change the picture on GPQA

Qwen3-0.6B, GPQA, first 10 questions, 8 rollouts, `cudagraph`, one trial per config. 8192 data is
the `postreboot` pilot (finding 11); 16384 data is `results/maxtokens16k`. "Cut off" is the share
of rollouts that hit the token cap; "finished acc." is accuracy over the rollouts that did not.
Both runs sit at the same GPU-spread caveat (~6%).

| Method | Budget | Acc. 8192 | Acc. 16384 | Cut off 8192 | Cut off 16384 | Finished acc. 8192 | Finished acc. 16384 |
|---|---|---|---|---|---|---|---|
| VASE-DKV | 1024 | 8.8% | 6.2% | 62% | 64% | 17% | 7% |
| VASE-DKV | 2048 | 10.0% | 12.5% | 53% | 33% | 18% | 19% |
| VASE-DKV | 4096 | 10.0% | 15.0% | 48% | 16% | 19% | 18% |
| VASE-DKV | control | 15.0% | 18.8% | 36% | 11% | 22% | 18% |
| VASE-ATTNV | 1024 | 7.5% | 7.5% | 83% | 85% | 21% | 8% |
| VASE-ATTNV | 2048 | 12.5% | 13.8% | 53% | 60% | 24% | 9% |
| VASE-ATTNV | 4096 | 8.8% | 26.2% | 38% | 23% | 14% | 29% |
| VASE-ATTNV | control | 13.8% | 20.0% | 38% | 8% | 22% | 22% |

- **Control accuracy rises by 4-6 points** (15.0 to 18.8%, 13.8 to 20.0%) as the cut-off share
  falls from ~37% to 8-11%. At 10 questions the standard error is ~10 points, so this is within
  noise. Accuracy of finished rollouts stays at 18-22% for the controls: the extra rollouts that
  finish are not more often right.
- **Truncation remains the main cost of eviction.** At budgets of 1024 and 2048, 33-85% of
  rollouts still hit 16384, as they did 8192. Eviction at small budgets lengthens rollouts more
  than doubling the cap removes.
- **Energy per token rises at 16384** (control 0.36-0.40 J/token against 0.28): rollouts that run
  longer attend over a larger cache. Energy per correct answer for the controls (15.0-15.2 kJ)
  is above the 8192 values (10.8-11.7 kJ), because the extra tokens did not buy extra correct
  answers.
- **Conclusion:** 16384 does not change which budgets or methods look good, and it raises the
  cost per token and per correct answer. The 0.6B model does not benefit from the longer cap, so
  the full sweep stays at 8192. Eviction budgets in the full sweep are read against their own
  controls.

## 13. Full datasets (500 math, 198 GPQA questions): eviction cuts energy per token; energy per correct answer falls only on math at budgets 1024-2048

`results/full/`: Qwen3-0.6B, `cudagraph`, `max_tokens` 8192, 8 rollouts per question, 20 configs
(VASE-ATTNV and VASE-DKV at budgets 4096, 2048, 1024, 512, plus the no-eviction control at 8192,
on both tasks), one trial. The sweep ran on GPUs 1-7 of one machine (113 GPU-hours, 18.0 kWh,
55,840 generations, commit def09fa, clean tree). Each change is against the control of the same
method and task; brackets are 95% bootstrap intervals over questions. Energy is as measured, with
no per-GPU correction.

**Hardware caveat.** Each config ran on one GPU and the same workload uses different energy on
different GPUs (calibration factors 0.945 to 1.068 against the mean of GPUs 1-7, stable to 0.017
before and after the sweep; `results/full_calibration/`). The intervals cover question sampling
only, so a change carries an extra ~5% (up to ~10%) from which GPU each config landed on.
Dividing by the calibration factors moves a change by up to 10 points (J per token) and 14.5
points (J per correct answer), and changes a sign in only two cells that are near zero (math
VASE-ATTNV 1024 J per correct answer +5% raw, -2% corrected; GPQA VASE-DKV 4096 J per token -7%
raw, -4% corrected, J per correct answer -3% against 0%). The largest shift is VASE-ATTNV at
4096: math J per token +20% raw, +10% corrected; GPQA -17% raw, -8% corrected.

Math (MATH-500, control accuracy 66.2%):

| Method | Budget | Evicted | Accuracy | J / token | J / correct answer |
|---|---|---|---|---|---|
| VASE-DKV | 4096 | 30% | +1 pt | -12% [-13, -11] | -13% [-15, -10] |
| | 2048 | 55% | -2 pts | -23% [-24, -22] | -22% [-24, -18] |
| | 1024 | 75% | -6 pts | -31% [-33, -30] | -24% [-26, -21] |
| | 512 | 89% | -17 pts | -33% [-35, -31] | +6% [-0, +11] |
| VASE-ATTNV | 4096 | 31% | 0 | +20% [+18, +21] | +21% [+17, +24] |
| | 2048 | 56% | 0 | -10% [-11, -8] | -9% [-12, -6] |
| | 1024 | 77% | -6 pts | -13% [-15, -12] | +5% [+2, +9] |
| | 512 | 91% | -22 pts | -37% [-38, -36] | +35% [+27, +43] |

The controls use 0.300 (DKV) and 0.273 (ATTNV) J/token and 1,858 / 1,708 J per correct answer.

GPQA (diamond, control accuracy 19.1% DKV, 21.5% ATTNV):

| Method | Budget | Evicted | Accuracy | J / token | J / correct answer |
|---|---|---|---|---|---|
| VASE-DKV | 4096 | 34% | -1 pt | -7% [-8, -6] | -3% [-14, +10] |
| | 2048 | 65% | -5 pts | -26% [-27, -24] | +9% [-5, +28] |
| | 1024 | 83% | -9 pts | -36% [-37, -34] | +44% [+21, +74] |
| | 512 | 92% | -11 pts | -35% [-37, -34] | +106% [+68, +166] |
| VASE-ATTNV | 4096 | 34% | -1 pt | -17% [-17, -16] | -10% [-19, +2] |
| | 2048 | 66% | -5 pts | -11% [-12, -9] | +27% [+13, +42] |
| | 1024 | 85% | -8 pts | -40% [-41, -39] | +25% [+9, +48] |
| | 512 | 93% | -12 pts | -41% [-42, -39] | +88% [+56, +133] |

The GPQA controls use 0.294 / 0.315 J/token and 7,993 / 7,651 J per correct answer.

- **Energy per token falls with the eviction ratio on both tasks and both methods at budgets of
  1024 and below** (-13% to -41%), the direction seen in the pilot (finding 11). Peak KV cache
  per rollout falls -30% to -89% (math: 481 to 66 MB). Between budgets 4096 and 2048 the trend
  is less regular (see the ATTNV bullet below).
- **Energy per correct answer falls only on math: VASE-DKV at 4096-1024 (-13% to -24%, for +1 to
  -6 accuracy points) and VASE-ATTNV at 2048 (-9%).** At budget 512 the accuracy loss outweighs
  the cheaper tokens (+6% DKV, +35% ATTNV). On GPQA, where accuracy is already 19-22%, it rises
  at budgets of 1024 and 512 (+25% to +106%) and for VASE-ATTNV at 2048; the 4096 cells and VASE-DKV at 2048 are within noise of zero.
- **Why accuracy falls: truncation.** Rollouts that hit the 8192-token cap count as wrong. On
  math 23.5% of control rollouts are cut off, against 48-68% at budget 512; on GPQA 27-29% at
  the control, 83-93% at 512. The accuracy of the rollouts that finish stays about constant
  (math 84-91%, GPQA 22-38%). Eviction at small budgets makes rollouts longer (math VASE-ATTNV:
  4,138 to 5,979 tokens per rollout at 512), so more of them reach the cap. Finding 12 shows that
  doubling the cap on 10 GPQA questions does not remove this at budgets of 1024-2048.
- **VASE-ATTNV at budget 4096 on math costs more energy per token than its control (+20%
  measured, +10% after correcting for the GPU it ran on; pilot: +18%)**, although its cache is
  30% smaller. The cause is not established; the eviction scoring costs more per step than
  VASE-DKV's, and its 4096 config also ran at a higher power (194 W against 163 W for the
  control, on different GPUs).
- **The 10-question pilot overestimated math accuracy** (76-79% against 66.2%), so accuracy
  claims in finding 11 should be read against this table.
- **Best operating point on math:** VASE-DKV at budget 2048 (-22% J per correct answer for -2
  accuracy points) or 1024 (-24% for -6 points).

## 14. Eviction raises the share of rollouts that hit the token cap

Full sweep (finding 13), batch 8, `max_tokens` 8192. A rollout is cut off when it generates up to
the cap; it has no final answer and is almost always wrong (5.5% correct on math, 1.8% on GPQA,
control). The control is the same method with a budget of 8192, so nothing is evicted; each budget
row is a separate run with its own samples.

| Task | Method, budget | Cut off, control | Cut off, eviction |
|---|---|---|---|
| Math | VASE-DKV 2048 / 1024 / 512 | 23.5% | 24.3% / 30.6% / 48.0% |
| Math | VASE-ATTNV 2048 / 1024 / 512 | 23.8% | 26.7% / 40.8% / 68.2% |
| GPQA | VASE-DKV 2048 / 1024 / 512 | 27.5% | 41.0% / 61.4% / 82.8% |
| GPQA | VASE-ATTNV 2048 / 1024 / 512 | 28.9% | 49.2% / 79.9% / 92.7% |

- Two independent no-eviction runs agree within 0.3 points on math and 1.4 on GPQA, so these
  rises are not sampling noise.
- Rollouts that do finish are shorter under eviction (math VASE-ATTNV: 2,916 to 2,150 tokens at
  1024). That is selection: only short rollouts escape the cap.
- Cut-off rollouts cluster in hard questions: 47% of control batches (math, VASE-ATTNV) contain at
  least one, not the 88% expected if rollouts were cut off independently.
- Per question, a question with no cut-off rollout in one control run shows one in a second
  control run 13-18% of the time. Only shares clearly above that (math VASE-ATTNV 1024: 37%;
  GPQA at 1024: 75-82%) show eviction making a new question spill; math VASE-DKV 2048 (17%) does
  not.

## 15. Batch 32 halves energy per token and doubles eviction's saving (10-question pilot)

`results/bs32_pilot/`: the 10-question pilot (`results/postreboot`) repeated with 32 rollouts per
question decoded as one batch (`--rollouts 32`), `cudagraph`, no dense. Batch 64 does not fit a
40 GB card (the 8192-token control needs ~0.9 GB of KV cache per rollout); batch 32 peaked at
33-34 GB. `cudagraph` matches the baseline loop at batch 32 (teacher-forced logits identical;
math and GPQA configs checked). Energy is as measured, one trial, one GPU per config (~6% spread).

J/token at batch 8 against batch 32, same 10 questions:

| Task | Method | Budget | Batch 8 | Batch 32 | Change |
|---|---|---|---|---|---|
| Math | VASE-DKV | control | 0.262 | 0.147 | -44% |
| | | 1024 | 0.221 | 0.098 | -56% |
| | VASE-ATTNV | control | 0.259 | 0.153 | -41% |
| | | 1024 | 0.216 | 0.103 | -52% |
| GPQA | VASE-DKV | control | 0.280 | 0.168 | -40% |
| | | 1024 | 0.213 | 0.096 | -55% |
| | VASE-ATTNV | control | 0.278 | 0.184 | -34% |
| | | 1024 | 0.234 | 0.086 | -63% |

J/token saving of eviction against its own control:

| Task | Method | Budget | Batch 8 | Batch 32 |
|---|---|---|---|---|
| Math | VASE-DKV | 2048 / 1024 / 512 | -20% / -16% / -32% | -20% / -33% / -43% |
| | VASE-ATTNV | 2048 / 1024 / 512 | -2% / -17% / -29% | -12% / -33% / -35% |
| GPQA | VASE-DKV | 2048 / 1024 / 512 | -21% / -24% / -45% | -34% / -43% / -63% |
| | VASE-ATTNV | 2048 / 1024 / 512 | -7% / -16% / -36% | -32% / -53% / -60% |

- A batch-8 step is mostly fixed cost (launches, weight reads, idle power), shared by 8 rows. A
  batch-32 step shares it across 32 rows, so J/token falls 34-63%; power rises from ~150 to
  ~210 W.
- Reading the cache is a larger share of a batch-32 step (step time 9 ms at a short cache to
  29-38 ms at ~7-8k entries), so eviction saves more per token.
- Ten questions leave about 10 points of accuracy noise, so budgets are not ranked here.
- Design limit: the harness decodes the rollouts of one question as a batch, with the same
  prompt and cache length in every row; it does not refill finished rows, which a serving
  engine would.

## 16. 50-question sweeps: J/correct has a sweet spot for VASE-DKV on math; it weakens with model size and deepens with batch size

The first 50 questions of each task, 8 rollouts (32 for the batch-32 run), `cudagraph`, `max_tokens`
8192. Qwen3-0.6B at batch 8 is the first 50 questions of the full sweep (finding 13); Qwen3-4B and
Qwen3-8B (`results/qwen3-4b_n50`, `results/qwen3-8b_n50`) ran at batch 8; Qwen3-0.6B at batch 32 is
`results/bs32_n50`. Intervals are 95% over questions. Energy is as measured (GPU spread ~6%, one trial per
config). Figures: `results/n50_comparison/`.

J/correct against the control of the same method, math (accuracy change in points for VASE-DKV in the last row):

| Method, budget | 0.6B, batch 8 | 0.6B, batch 32 | 4B | 8B |
|---|---|---|---|---|
| DKV 4096 | -16% | 0% | -8% | +4% |
| DKV 2048 | -30% | -28% | -25% | -8% |
| DKV 1024 | -29% | -40% | -27% | -9% (interval -18 to +2) |
| DKV 512 | -3% (-17 to +15) | -25% | -8% (-18 to +4) | +11% (-3 to +27) |
| ATTNV 4096 | +24% | -2% | -4% | +5% |
| ATTNV 2048 | -12% | -9% | +13% | +19% |
| ATTNV 1024 | +1% | -22% | +2% | +7% |
| ATTNV 512 | +32% | +15% | +38% | +52% |
| Control J/token (DKV, ATTNV) | 0.301, 0.270 | 0.160, 0.159 | 0.606, 0.530 | 0.759, 0.746 |
| DKV accuracy at 4096 / 2048 / 1024 / 512 | +1.0 / +1.8 / -3.3 / -13.8 | +0.4 / -0.2 / -3.6 / -14.0 | +0.5 / +0.8 / -1.8 / -8.5 | +1.4 / -0.3 / -1.0 / -7.3 |

- **Sweet spot.** For VASE-DKV on math, J/correct is U-shaped in the budget: the minimum is at 1024-2048,
  25-30% below the control on 0.6B and 4B, and at 512 the saving is gone. Accuracy falls smoothly and
  shows no kink at that point.
- **Accuracy alone does not locate it.** 4B VASE-ATTNV at 2048 loses 2.0 accuracy points and costs 13%
  more per correct answer; 8B at 2048 loses 4.6 points and costs 19% more.
- **VASE-ATTNV rarely helps.** Its energy per token is often higher than its control at 2048-4096 (+9% on
  4B, +12% on 8B, +22% on 0.6B at 4096, batch 8), consistent with the cost of computing attention scores
  at each eviction, which VASE-DKV avoids.
- **Larger models save less.** Energy per token against the control for VASE-DKV at 1024: math -32%
  (0.6B), -24% (4B), -7% (8B); GPQA -32%, -24%, -16%. The control costs 2.0x (4B) and 2.5x (8B) the 0.6B
  energy per token.
- **Batch 32 deepens it.** On 0.6B, control J/token falls 47% on math and 40% on GPQA, eviction's own
  saving grows (math VASE-DKV at 1024: -32% to -43%), accuracy is unchanged (67.0% against 67.6% on
  math), and 512 is still 25% below the control against -3% at batch 8.
- **GPQA.** No clear sweet spot: 4B VASE-DKV at 1024 is -15% (interval -26 to +1); 8B VASE-DKV at 1024 is
  +15%; 0.6B accuracy is near chance.

## 17. Cut-off rollouts: loops on 0.6B, long reasoning on 4B and 8B; the energy at stake

Same runs as finding 16. A rollout is cut off when it reaches the token cap. Share of cut-off rollouts
whose last 1,500 words are over 50% repeated 6-grams (0.6B from the 500-question sweep):

| Config | 0.6B math | 0.6B GPQA | 4B math | 4B GPQA | 8B math | 8B GPQA |
|---|---|---|---|---|---|---|
| DKV control | 0% | 3% | 0% | 1% | 1% | 0% |
| DKV 1024 | 8% | 24% | 0% | 4% | 0% | 0% |
| ATTNV 1024 | 23% | 39% | 0% | 2% | 2% | 6% |
| ATTNV 512 | 44% | 57% | 4% | 6% | 8% | 4% |

No finished rollout is a loop in any config. Cut-off rollouts that are correct anyway (control): math 2-3% (0.6B),
11-15% (4B), 23-25% (8B); GPQA 1-8%. Spill clusters by question: at control, 56-76% of math batches have no
cut-off rollout, against 12-28% if rollouts were cut off independently.

Energy a perfect detector could recover (model fit of batch energy to steps and rows x cache entries,
R2 0.86-0.98; kills every rollout that is cut off and wrong, at token 0 / at token 4096), share of energy:

| | Control | VASE budget 1024 or 512 |
|---|---|---|
| Math, 0.6B / 4B / 8B | 30-38 / 19-22 / 19% (at 4096: 23-28 / 12-13 / 10-11%) | 33-40 / 21-33 / 18-33% |
| GPQA, 0.6B / 4B / 8B | 25 / 41-42 / 33-43% (at 4096: 18-19 / 25-26 / 19-25%) | 43-77 / 38-57 / 52-57% |

These are upper bounds: a real rule cannot tell wrong from late-but-correct, and in a lock-step batch the
batch ends only when its last rollout does.
