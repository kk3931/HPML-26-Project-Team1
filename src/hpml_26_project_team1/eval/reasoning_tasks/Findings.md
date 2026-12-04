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
| `nosync` | remove per-step CPU-GPU synchronizations (finding 9) | measured: step time 1.01-1.08x faster, GPU energy per token not lower (+4 to +20% on math, no clear change on GPQA) |
| `cudagraph` | remove per-step kernel-launch overhead (CUDA graphs) | planned, if the `nosync` profiles show launch overhead still dominates |
| Eviction algorithm | control -> VASE-ATTNV / VASE-DKV at a budget | measured on baseline code: -10 to -23% (DKV, finding 2); to re-measure on each optimized level |

Every level must keep VaSE's outputs: teacher-forced logits identical to the previous level, and
accuracy unchanged within noise in the macro sweeps; otherwise a saving could come from computing
something different. Faster levels also make larger sweeps affordable, which accuracy claims
need (standard error ~12 points at 10 questions, finding 6).

Findings 1, 2 and 9 measure the levels; 3-5 and 8 describe the overheads and measurement;
6 and 7 bound what the current sweeps can claim.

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
- Step time 1.01-1.08x faster (math: 33.2 -> 30.9 ms for VASE-ATTNV at budget 1024; 31.0 -> 30.8 ms
  for the DKV control). GPU busy stays ~37% of the step: the CPU still launches every kernel one
  by one, so the step is launch-bound, not wait-bound (finding 4).
- Teacher-forced logits identical to baseline (max |difference| 0, top-1 agreement 100%) on 2
  questions per config.

**Macro sweeps** (10 questions x 8 rollouts, `max_tokens` 8192, budgets 1024 and 8192), against a
baseline sweep run in the same period (`baseline_recheck`):

| Math | J/token baseline_recheck -> nosync | Avg GPU power (W) |
|---|---|---|
| VASE-DKV 1024 | 0.546 -> 0.655 (+20%) | 97 -> 115 |
| VASE-DKV 8192 | 0.657 -> 0.701 (+7%) | 107 -> 139 |
| VASE-ATTNV 1024 | 0.601 -> 0.651 (+8%) | 101 -> 117 |
| VASE-ATTNV 8192 | 0.639 -> 0.663 (+4%) | 115 -> 122 |

On GPQA, J/token changes by -8%, -2%, -1% and +3% across the four configs, with no consistent
direction. Two baseline sweeps of the same code agree within +-5% in J/token (+-12 W), so only the
20% increase for DKV 1024 is clearly outside the noise. Sweep wall time does not separate the
impls either (per-config differences of up to +-10% between the two baselines): a batch waits for
its longest rollout (finding 5) and sampling is unseeded.

So `nosync` makes steps slightly faster but does not lower GPU energy; on math it probably raises
it, because the GPU draws more power while running the same kernels. Energy here is GPU energy
only (Zeus on one GPU; host CPU not included). Why power rises is not yet shown.
