# Findings

Report- and demo-ready findings, each with its evidence. Setup unless stated: Qwen3-0.6B, bf16,
one A100-SXM4-40GB, 10 questions x 8 rollouts, `max_tokens` 8192; details and raw tables in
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
| Eviction algorithm | control -> VASE-ATTNV / VASE-DKV at a budget | measured on baseline code: -10 to -23% (DKV, finding 2); to re-measure on each optimized level |

Every level must keep VaSE's outputs: teacher-forced logits identical to the previous level, and
accuracy unchanged within noise in the macro sweeps; otherwise a saving could come from computing
something different. Faster levels also make larger sweeps affordable, which accuracy claims
need (standard error ~12 points at 10 questions, finding 6).

Findings 1, 2, 9 and 10 measure the levels; 3-5 and 8 describe the overheads and measurement;
6 and 7 bound what the current sweeps can claim.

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
| Math (MATH-500) | baseline | 79.4% | 3,310 | 0.529 | 14.0 kJ | 2,205 | 88 W | 106 min |
| | nosync | 77.2% | 3,459 | 0.535 (+1%) | 14.8 kJ | 2,396 (+9%) | 102 W | 97 min (0.91x) |
| | cudagraph | 77.5% | 3,337 | 0.262 (-50%) | 7.0 kJ | 1,129 (-49%) | 164 W | 29 min (0.27x) |
| GPQA (diamond) | baseline | 9.1% | 6,514 | 0.475 | 24.7 kJ | 34,115 | 97 W | 171 min |
| | nosync | 11.6% | 6,410 | 0.470 (-1%) | 24.1 kJ | 26,033 (-24%) | 97 W | 165 min (0.97x) |
| | cudagraph | 11.3% | 6,276 | 0.250 (-47%) | 12.5 kJ | 13,922 (-59%) | 171 W | 49 min (0.29x) |

Accuracy differences are within the ~12-point standard error at 10 questions (finding 6), and
GPQA J per correct answer rests on 7-9 correct rollouts out of 80 per config; read the J per token
column. `cudagraph` roughly halves GPU energy per token on both tasks and runs 3.4-3.7x faster;
`nosync` changes neither energy nor (beyond ~5-10%) time.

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
-8% to +7% across the 8 math and GPQA configs (math -8%, +1%, +4%, +7%; GPQA +4%, -3%, -6%, +2%),
with no consistent direction. Average GPU power is 84-119 W against 78-105 W for baseline.

An earlier comparison against a baseline from another session (`baseline_recheck`) showed +4% to
+20% on math; it does not reproduce. The same baseline code gives J per token that differs by up
to 30% between sessions: VASE-ATTNV control on math took 0.655, 0.639 and 0.465 J/token in three
sessions, with average power of 102, 115 and 79 W. So only comparisons within one session count,
and a single 10-question sweep resolves only large effects.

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
| Math VASE-ATTNV 1024 | 0.572 | 0.298 | -48% | 105 -> 181 |
| Math VASE-ATTNV control | 0.465 | 0.259 | -44% | 79 -> 154 |
| GPQA VASE-DKV 1024 | 0.418 | 0.213 | -49% | 89 -> 158 |
| GPQA VASE-DKV control | 0.530 | 0.281 | -47% | 105 -> 177 |
| GPQA VASE-ATTNV 1024 | 0.470 | 0.235 | -50% | 105 -> 176 |
| GPQA VASE-ATTNV control | 0.489 | 0.278 | -43% | 88 -> 173 |

The GPU draws about twice the power because it is now busy ~95% of the time, and each step takes
3.5x less time, so energy per token falls by 43-62%. The sweep took 13 minutes instead of 45.
Energy per correct answer falls by 36-74% (it also moves with the accuracy differences below).

- Accuracy: math is 1-2.5 points lower than baseline in all four configs (77.5, 76.3, 77.5,
  78.8% against 78.8, 78.8, 78.8, 81.3%); GPQA moves by -2.5 to +7.5 points. All within the
  ~12-point standard error at 10 questions, but the math differences share a sign: check on the
  full dataset.
- Output length (mean tokens per rollout, 4 configs x 10 questions x 8 rollouts): math 3,310
  baseline, 3,459 `nosync`, 3,337 `cudagraph`; GPQA 6,514, 6,409, 6,276. Differences from baseline
  (paired by config and question, mean +- SE): math `nosync` +149 +- 100, `cudagraph` +27 +- 93;
  GPQA `nosync` -105 +- 106, `cudagraph` -238 +- 90. The last one is 2.7 standard errors (3.7%
  shorter) and one of four comparisons; the logits are identical, so I do not expect a real
  difference. The full-dataset run will show.
- The eviction saving against the control is not resolved at 10 questions: under `cudagraph`,
  VASE-DKV is below its control on both tasks (math -15%, GPQA -24%), VASE-ATTNV on GPQA (-16%)
  but above it on math (+15%).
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
- **Limits:** the floor is an estimate. The idle reading depends on temperature and possibly on
  the 7 neighbouring GPUs being busy, and a GPU waiting inside the decode loop may draw more than a GPU
  with no process. Zeus step times are wall-clock between two synchronizations and run 5-10% above
  the CUDA-event times of the profile table (math VASE-ATTNV control: 42.8 ms for baseline against
  32.5 ms in the profile; not explained). One question per dataset; GPU energy only (the CPU,
  busy launching kernels in the baseline, is not measured).
