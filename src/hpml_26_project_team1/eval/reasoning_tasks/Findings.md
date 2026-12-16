# Findings

Evidence for what determines the energy of generating with KV-cache eviction (VaSE). Setup unless stated:
Qwen3-0.6B / 4B / 8B, bf16, one A100-SXM4-40GB per config, GPU energy from Zeus, `max_tokens` 8192, 8 rollouts
per question (one question's rollouts are one batch), one trial per config. Raw tables are in `Worklog.md`,
results in `results/`, profiles in `profiling/`. Working notes on the paper claims and the detector idea are
at the end of this file and in `Early-Exit-KV-Eviction.md` (workspace root).

## Summary

1. **Utilization (systems).** CUDA graphs (`cudagraph`) cut decode step time 3.4-3.7x on 0.6B and GPU energy per
   token by 43-62%, with identical logits; the saving is the idle-power floor the GPU used to burn waiting for
   the CPU. Removing CPU-GPU synchronizations (`nosync`) does not change energy. On 8B the step is 1.9-2.1x faster.
2. **Cache implementation.** Dense `DynamicCache` against the pre-allocated no-eviction control: -37% J per
   correct answer on math, so dense-vs-eviction comparisons mix two effects; we compare with the control.
3. **Eviction (0.6B, full datasets).** Energy per token falls 13-41% at budgets of 1024 and below, but energy per
   correct answer falls only for VASE-DKV on math (-13% to -24% at 4096-1024). The accuracy loss is rollouts
   cut off at the token cap, not worse answers.
4. **Sweet spot.** For VASE-DKV on math, J/correct is U-shaped in the budget: the minimum is at 1024-2048
   (-25% to -30% on 0.6B and 4B, -8% on 8B) and the saving is gone at 512. Accuracy alone does not show it.
5. **Batch size.** Going from batch 8 to 16 (4B, 8B) or 32 (0.6B) cuts control energy per token by 31-49% (19% for 4B VASE-ATTNV on
   AIME), deepens eviction's saving, and makes the aggressive budgets cheaper; accuracy and cut-off shares do not change
   (section "Batch size").
6. **Cut-off rollouts.** Eviction raises the share of rollouts that hit the cap and they cluster by question. On 0.6B
   they are repetition loops; on 4B and 8B verbatim loops are rare and the tails are only slightly more repetitive
   than finished rollouts (they read as circling between candidate answers).

## Measurement methods

| Run | Answers | Questions | Tool |
|---|---|---|---|
| Profile | why a decode step is slow; how much faster an impl is | 1, EOS ignored | `profiling/profile_decode.py` |
| Equivalence | does an impl compute the same function (teacher-forced logits, sampled tokens) | 2 | `profiling/check_equivalence.py` |
| Energy per step | where an impl's energy saving comes from | 1, EOS ignored | `profiling/energy_decode.py` |
| Sweep | accuracy and GPU energy in real use (sampling unseeded, stops at EOS) | 10, 50, or all (500 math, 198 GPQA) | `vase.py --zeus [--rollouts N]` |

- **Profile.** 1,536 tokens for 8 rollouts of one question, EOS ignored, so every impl does identical work. Step time
  from CUDA events over decode steps 1100-1163 (3 runs); GPU busy time, launches and synchronizations per step from a
  profiler trace of the same steps. It measures mechanism, not accuracy or energy.
- **Equivalence.** Teacher-forced logits through baseline and the impl (max absolute difference, top-1 agreement), and
  a sampled run with the same seed (agrees until the first rollout finishes, then differs only because the batch
  shrinks at different steps). Checked for 0.6B (batch 8 and 32), 4B (batch 8 and 16) and 8B (batch 8 and 16): max
  difference 0, top-1 100%.
- **Energy per step.** The profile's setup with a Zeus window over decode steps 1100-1355; impls interleaved and
  rotated over 3 rounds on one GPU; idle power measured for 15 s before and after.
- **Sweeps.** Outcomes vary strongly between questions, so differences need many questions (see Caveats). Compare
  only configs from the same session; results from different sessions (driver, kernel) are not comparable.
- Energy is GPU only (CPU and DRAM counters are shared by concurrent processes). Zeus windows synchronize CUDA at
  both ends; NVML's counter updates in steps, so only aggregate short windows; the first batch of a process
  includes ~0.4 s (30-50 J) of CUDA initialization.

**Reading a result folder.** A sweep writes
`results/<root>/<task>/<model>/max_tokens_<N>/n_<questions>/<impl>/<method>/<task>_bs<rollouts>_budget=<B>_<method>.../`
with `config.json` (parameters and provenance: git commit, `git_dirty`, GPU index), `metrics.json` (accuracy and
energy summary), `per_question.jsonl` (per question: `correct[]`, `generate_len[]` per rollout, and `energy` for the
batch with prefill/decode split and `prefill_tokens`; the prompt length is `prefill_tokens / rollouts` and a
rollout is cut off when its length reaches `max_tokens` minus the prompt length), `run_<k>/other_info.json`
(batch times and energies, lengths) and `run_<k>/completions.jsonl` (the full text including the prompt); the
per-run files (`run_<k>/` contents and `total_is_correct_arr.npy`) are not in git for results added from the
batch-16 runs on (older roots still have them committed), and are kept locally and on the GPU machine. `plot.py --results <root>` redraws the per-root figures into
`<root>/figures/`; `aggregate_results.py <folder>` prints a table per config. The tables and cross-run figures in
this file come from analysis scripts kept outside the repo (`HPML/scratch/`: `an50.py` tables, bootstrap
intervals, energy fit and oracle; `bs_table.py` the batch-size table; `loops_n50.py` loop shares; `det_sim.py`
and `amdahl_and_qlevel.py` the detector estimates in the notes).

## Utilization: the systems findings (0.6B, 10 questions)

*Artifacts:* profiles and equivalence `profiling/postreboot/<impl>/<task>_<config>/` (`summary.json`,
`equivalence.json`, `sync_sources.txt`; traces are gitignored), table `profiling/postreboot/RESULTS.md` (from
`profiling/compare.py`); 8B `profiling/qwen3-8b/RESULTS.md`; energy per step
`profiling/postreboot/energy/<task>_<config>.json`; 10-question sweeps `results/postreboot/` (figures in
`results/postreboot/figures/`; pooled table: `aggregate_results.py results/postreboot/math/Qwen3-0.6B/max_tokens_8192/n_10`);
dense against control `results/math/Qwen3-0.6B/max_tokens_8192/n_10/baseline/` (and `results/gpqa/...`, figure
`results/figures/*decode_cost.png`); code `impls.py`, `cuda_graph.py`, `generation_utils.py`
(`batch_exist_generate`), `modified/transformers/cache_utils.py` (`EvictLayer`); tests `tests/test_cuda_graph.py`,
`tests/test_impls.py`; the 4B and 8B equivalence runs are on the GPU machine under `/efs/kushlku/HPML/archive/`.

**Where the time goes.** Decode is over 99.9% of generation time. A baseline step takes 31-36 ms although reading the
0.6B weights takes ~1 ms: the GPU is busy ~37% of the step, the rest is Python, HF and ~1,700 kernel launches, plus
about 34 CPU-GPU synchronizations per step. Prefill is 0.04-0.1% of a config's energy (the harness prefills the same
prompt once per row; prefix sharing would remove that, but it is small for these prompts).

**The synchronizations** (`nosync`, `impls.py`): each of the 28 layers read its cache length back from the GPU every
step to decide whether to evict (the value is known on the CPU), and the loop read GPU state every step to drop
finished rollouts. `nosync` mirrors the length on the host and checks for finished rollouts every 16 steps (finished
rows are fed EOS until the check, so outputs are unchanged). Syncs per step fall from 33-34 to 3-4; steps are only
1.03-1.08x faster because the step is still launch-bound, and energy per token does not change.

**CUDA graphs** (`cudagraph`, `cuda_graph.py`): one decode step is recorded as a graph and replayed with a single
launch; prefill and eviction steps run eagerly, and the graph is re-recorded when the batch shrinks.

| Impl | Step ms | GPU busy | Launches / step | Syncs / step | Decode tokens/s |
|---|---|---|---|---|---|
| baseline | 31.5-32.5 | 36-37% | 1,661-1,705 | 33-34 | 248-256 |
| nosync | 29.4-31.5 | 37-39% | 1,659-1,704 | 3-4 | 254-273 |
| cudagraph | 8.6-9.5 | 93-98% | 45-88 | 2-3 | 890-932 |

Ranges over 8 configs (math and GPQA, VASE-ATTNV and VASE-DKV, budget 1024 and control). Outputs are identical to
baseline. Qwen3-8B (batch 8): 40-43 ms to 20.3-21.5 ms (1.94-2.09x), GPU busy 54-56% to 97-99%.

10-question sweeps, all impls in one session (`results/postreboot/`; the 4 configs VASE-ATTNV and VASE-DKV at
budget 1024 and as control, pooled):

| Task | Impl | Accuracy | Tokens / rollout | J / token | J / correct | Avg GPU power | Batch time |
|---|---|---|---|---|---|---|---|
| Math | baseline | 78.8% | 3,283 | 0.503 | 2,096 | 82 W | 108 min |
| | nosync | 77.8% | 3,318 | 0.513 (+2%) | 2,187 (+4%) | 94 W | 97 min (0.90x) |
| | cudagraph | 76.9% | 3,312 | 0.239 (-52%) | 1,029 (-51%) | 152 W | 28 min (0.26x) |
| GPQA | baseline | 9.1% | 6,514 | 0.475 | 34,115 | 97 W | 171 min |
| | nosync | 11.6% | 6,410 | 0.470 (-1%) | 26,033 (-24%) | 97 W | 165 min (0.97x) |
| | cudagraph | 11.3% | 6,276 | 0.250 (-47%) | 13,922 (-59%) | 171 W | 49 min (0.29x) |

Accuracy differences are within the ~12-point standard error at 10 questions, and GPQA J/correct rests on 7-9 correct
rollouts per config; read J/token.

**Where the saving comes from** (energy per step, pooled over 8 configs, `profiling/postreboot/energy/`):

| Impl | Time / step | GPU power | Energy / step | idle power x time | above idle |
|---|---|---|---|---|---|
| baseline | 34.7 ms | 86 W | 2.97 J | 2.27 J | 0.70 J |
| nosync | 32.6 ms | 93 W | 3.02 J | 2.13 J | 0.88 J |
| cudagraph | 9.0 ms | 153 W | 1.38 J | 0.59 J | 0.79 J |

The saving is the idle floor: of the 1.59 J/step saved (-54%) the idle-power term accounts for 1.68 J and the part
above idle rises by 0.09 J. The work itself (0.7-0.9 J/step) does not get cheaper; the GPU stops spending ~66 W
during the ~25 ms per step it used to wait for the CPU (idle power 59-84 W, mean 66 W; a 50 W floor still gives 1.28
of the 1.59 J). `nosync` saves time but its floor saving (0.14 J) is offset by 7 W more draw. One question per
dataset; one of the 8 configs ran on GPU 0 (+16-21% energy), without it the saving is -53%.

**Cache implementation** (math, 10 questions): dense `DynamicCache` 80.0% accuracy, 3,904 J/correct; no-eviction
control (pre-allocated cache, fused `flash_attn_with_kvcache`) 80.0%, 2,458 J (-37%) on the ATTNV path and 75.0%,
2,863 J (-27%) on the DKV path. Dense appends with `torch.cat`, copying the whole cache every step (17.8% of GPU-busy
time in a dense profile). On GPQA J/token falls from 1.016 to 0.611 / 0.619 (-40%). The control never evicts (budget
at or above `max_tokens`).

## Eviction on 0.6B, full datasets (500 math, 198 GPQA questions)

*Artifacts:* `results/full/<task>/Qwen3-0.6B/max_tokens_8192/n_<500|198>/cudagraph/<method>/...`, figures
`results/full/figures/` (`acc_vs_ratio`, `jcorrect_vs_ratio`, `acc_vs_jcorrect`, `key_metrics`, `rollout_use` for cut-off shares), GPU
calibration `results/full_calibration/{before,after}/gpu<k>/` (energy per step of an identical workload),
16K-token experiment `results/maxtokens16k/` (GPQA, 10 questions).

`results/full/`: `cudagraph`, 20 configs (VASE-ATTNV and VASE-DKV at 4096, 2048, 1024, 512 and the control), 113
GPU-hours. Each change is against the control of the same method; brackets are 95% bootstrap intervals over
questions. Energy is as measured, without per-GPU correction: the GPUs differ by 0.945-1.068 in energy for the same
work (calibrated before and after, `results/full_calibration/`), so a change carries ~5% (up to ~10%) from which GPU
it ran on. Correcting changes a sign in only two near-zero cells.

Math (control accuracy 66.2%; control 0.300 / 0.273 J/token and 1,858 / 1,708 J/correct for DKV / ATTNV):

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

GPQA (control accuracy 19.1% DKV, 21.5% ATTNV; control 0.294 / 0.315 J/token, 7,993 / 7,651 J/correct):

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

- Energy per token falls with the eviction ratio on both tasks and methods at budgets of 1024 and below (-13% to
  -41%); peak KV cache per rollout falls 30-89%.
- Energy per correct answer falls only on math: VASE-DKV at 4096-1024 (-13% to -24% for +1 to -6 accuracy points)
  and VASE-ATTNV at 2048 (-9%). At 512 the accuracy loss outweighs the cheaper tokens. On GPQA it rises at 1024
  and 512 (+25% to +106%). Best math point: VASE-DKV at 2048 (-22% for -2 points) or 1024 (-24% for -6).
- The accuracy loss is truncation: 23.5% of math control rollouts hit the cap, against 48-68% at 512 (GPQA 27-29%
  against 83-93%); accuracy of the rollouts that finish stays about constant (math 84-91%, GPQA 22-38%).
- VASE-ATTNV at 4096 on math costs more energy per token than its control (+20%; +10% after the GPU correction),
  likely the attention-score cost at each eviction, which VASE-DKV avoids; not isolated.
- Output lengths grow under eviction (math VASE-ATTNV: 4,138 to 5,979 tokens per rollout at 512).
- Raising `max_tokens` from 8192 to 16384 (GPQA, 10 questions, `results/maxtokens16k`) cuts control cut-off from
  ~37% to 8-11% and raises control accuracy 4-6 points (within noise), but accuracy of finished rollouts stays at
  18-22%, 33-85% of rollouts still hit the cap at budgets 1024-2048, and J/token and J/correct rise (control
  0.36-0.40 J/token and 15.0-15.2 kJ/correct against 0.28 and 10.8-11.7 kJ); all work stays at 8192.

## Model size and sweet spot (50-question runs, batch 8)

*Artifacts:* `results/qwen3-4b_n50/`, `results/qwen3-8b_n50/` (each with `figures/`), the first 50 rows of
`per_question.jsonl` in `results/full/` for 0.6B, cross-model figure `results/n50_comparison/models_batch8.png`
(rows: math, GPQA; columns: accuracy, cut-off share, J/token, J/correct against budget; bars are 95% bootstrap
intervals over questions).

First 50 questions of each task; 0.6B is the first 50 questions of the full sweep; 4B and 8B in
`results/qwen3-4b_n50`, `results/qwen3-8b_n50`. J/correct against the control of the same method, math:

| Method, budget | 0.6B | 4B | 8B |
|---|---|---|---|
| DKV 4096 | -16% | -8% | +4% |
| DKV 2048 | -30% | -25% | -8% |
| DKV 1024 | -29% | -27% | -9% (interval -18 to +2) |
| DKV 512 | -3% (-17 to +15) | -8% (-18 to +4) | +11% (-3 to +27) |
| ATTNV 4096 | +24% | -4% | +5% |
| ATTNV 2048 | -12% | +13% | +19% |
| ATTNV 1024 | +1% | +2% | +7% |
| ATTNV 512 | +32% | +38% | +52% |
| DKV accuracy at 4096 / 2048 / 1024 / 512 (points) | +1.0 / +1.8 / -3.3 / -13.8 | +0.5 / +0.8 / -1.8 / -8.5 | +1.4 / -0.3 / -1.0 / -7.3 |
| Control J/token (DKV, ATTNV) | 0.301, 0.270 | 0.606, 0.530 | 0.759, 0.746 |

- **Sweet spot.** For VASE-DKV on math, J/correct is U-shaped in the budget with the minimum at 1024-2048; accuracy
  falls smoothly with no kink there. Larger models gain less: DKV at 1024 saves 32% / 24% / 7% energy per token on
  math (0.6B / 4B / 8B) and 32% / 24% / 16% on GPQA, because weights, not cache, dominate a larger model's step
  (fixed per-step cost is 61-63% of energy on 0.6B, 74-79% on 4B, 86-88% on 8B at batch 8 and control; the cache-dependent
  part is the rest).
- **Accuracy alone does not locate it.** 4B VASE-ATTNV at 2048 loses 2.0 points and costs 13% more per correct
  answer; 8B at 2048 loses 4.6 points and costs 19% more.
- **VASE-ATTNV rarely helps.** Its J/token is often above its control at 2048-4096 (+9% on 4B, +12% on 8B at 2048).
- **GPQA** has no clear sweet spot (4B VASE-DKV at 1024: -15%, interval -26 to +1; 8B: +15%; 0.6B accuracy is near
  chance).

## Batch size (all models, methods and tasks)

*Artifacts:* `results/bs32_n50/`, `results/qwen3-4b_bs16_n50/`, `results/qwen3-8b_bs16_n50/`, and for AIME 2026
`results/qwen3-4b_aime26_n30/`, `results/qwen3-8b_aime26_n30/` (batch 8 and 16 in one root, `bs8` and `bs16` in the
config names; `run_<k>/` files stay on the GPU machine); figures
`results/n50_comparison/qwen3-0.6b_batch8_vs_batch32.png` and `results/n50_comparison/models_batch8_vs_batch16.png`;
the larger batches are run with `vase.py --rollouts N` (`profiling/run_impl.sh` takes `ROLLOUTS`); memory tests
(batch 64 on 0.6B, batch 16 on 8B) are on the GPU machine under `/efs/kushlku/HPML/archive/`.

Same 50 questions at a small and a large batch: 0.6B at 8 vs 32 rollouts (`results/bs32_n50`), 4B and 8B at 8 vs 16
(`results/qwen3-4b_bs16_n50`, `results/qwen3-8b_bs16_n50`). AIME 2026 rows use all 30 questions (4B and 8B, 8 vs 16 rollouts, `max_tokens` 8192). Batch 64 does not fit a 40 GB card for 0.6B (an
8192-token control needs ~0.9 GB of KV cache per rollout; batch 32 peaks at 33-34 GB); 8B at batch 16 peaks at
36.8 GB and only fits prompts up to ~530 tokens (the full GPQA set has prompts up to 2,758 tokens). Each cell is
batch 8 -> larger batch.

| Model | Task | Method | Control J/token | Control J/correct | J/token vs control at 1024 | J/correct vs control at 1024 | J/correct vs control at 512 |
|---|---|---|---|---|---|---|---|
| 0.6B (32) | math | DKV | 0.301 -> 0.160 (-47%) | 1,733 -> 906 (-48%) | -32% -> -43% | -29% -> -40% | -3% -> -25% |
| | | ATTNV | 0.270 -> 0.159 (-41%) | 1,552 -> 868 (-44%) | -13% -> -36% | +1% -> -22% | +32% -> +15% |
| | GPQA | DKV | 0.286 -> 0.173 (-40%) | 5,904 -> 4,056 (-31%) | -32% -> -51% | +53% -> -15% | +101% -> +1% |
| | | ATTNV | 0.312 -> 0.158 (-49%) | 6,664 -> 3,439 (-48%) | -39% -> -44% | +6% -> +7% | +124% -> +26% |
| 4B (16) | math | DKV | 0.606 -> 0.386 (-36%) | 3,020 -> 1,908 (-37%) | -24% -> -29% | -27% -> -30% | -8% -> -24% |
| | | ATTNV | 0.530 -> 0.351 (-34%) | 2,657 -> 1,758 (-34%) | -9% -> -17% | +2% -> -7% | +38% -> +29% |
| | GPQA | DKV | 0.568 -> 0.373 (-34%) | 9,204 -> 6,166 (-33%) | -24% -> -15% | -15% -> -1% | +52% -> +10% |
| | | ATTNV | 0.536 -> 0.365 (-32%) | 8,175 -> 5,471 (-33%) | -15% -> -24% | +29% -> +5% | +208% -> +164% |
| | AIME | DKV | 0.592 -> 0.359 (-39%) | 18,369 -> 10,459 (-43%) | -29% -> -32% | -32% -> -35% | +58% -> +70% |
| | | ATTNV | 0.502 -> 0.408 (-19%) | 15,394 -> 13,291 (-14%) | -18% -> -27% | +4% -> +14% | +2723% -> +1234% |
| 8B (16) | math | DKV | 0.759 -> 0.465 (-39%) | 3,947 -> 2,391 (-39%) | -7% -> -12% | -9% -> -12% | +11% -> +10% |
| | | ATTNV | 0.746 -> 0.472 (-37%) | 3,691 -> 2,417 (-35%) | -4% -> -9% | +7% -> -2% | +52% -> +42% |
| | GPQA | DKV | 0.785 -> 0.481 (-39%) | 11,530 -> 7,602 (-34%) | -16% -> -21% | +15% -> +5% | +119% -> +82% |
| | | ATTNV | 0.752 -> 0.472 (-37%) | 12,038 -> 7,111 (-41%) | -14% -> -18% | +9% -> +17% | +204% -> +164% |
| | AIME | DKV | 0.819 -> 0.519 (-37%) | 25,855 -> 16,541 (-36%) | -25% -> -33% | -6% -> -31% | +167% -> +159% |
| | | ATTNV | 0.736 -> 0.450 (-39%) | 23,713 -> 14,139 (-40%) | -4% -> -18% | +181% -> +79% | n/a -> +2461% |

- **Control energy.** J/token and J/correct fall 31-49% in every model, task and method (except 4B VASE-ATTNV on AIME:
  -19% and -14%), because a step is mostly
  fixed cost (launches, weight reads, idle power) shared by more rows; GPU power rises (0.6B: ~150 to ~210 W).
- **Eviction's saving.** On math and GPQA the J/token saving at 1024 is larger at the bigger batch in 11 of 12 cells (the exception
  is 4B GPQA VASE-DKV), because the cache is a larger share of a bigger step. J/correct at 512 improves in all 12
  cells and at 1024 in 10 of 12; the sweet spot deepens or moves toward smaller budgets (0.6B math VASE-DKV: -29%
  to -40% at 1024, -3% to -25% at 512).
- **No change in behaviour.** Control accuracy stays within 3 points (0.6B math 67.0% -> 67.6%; 4B math 82.0% ->
  81.9%; 8B math VASE-DKV 80.8% -> 80.8%) and cut-off shares are unchanged (4B math 14.8% -> 15.0%). With 50
  questions the accuracy interval is about +-10 points.
- **Fixed share.** On 0.6B the fixed per-step cost falls from 61% (math control, batch 8) to 40% (batch 32).
- **AIME 2026 (4B and 8B, all 30 questions).** Control accuracy is 24-26% in every cell at both batch sizes, and
  80-84% of control rollouts reach the cap, so almost every question's batch runs all 8,192 steps. Control J/token falls
  37-39% for VASE-DKV and for 8B VASE-ATTNV, and 19% for 4B VASE-ATTNV (each config ran on whichever of GPUs 1-3 was free, and
  GPUs differ by about 6%; one trial). The J/token saving at 1024 is larger at batch 16 in all four cells. VASE-DKV at 2048 has
  the lowest J/correct on both models and batch sizes (-49% -> -38% on 4B, -35% -> -40% on 8B against the control), at +11 / +6
  (4B) and +4 / +5 (8B) accuracy points, within the noise of 30 questions. VASE-ATTNV is mixed: at 2048 J/correct is +32% -> -15%
  (4B) and +3% -> +6% (8B). At 512 accuracy collapses (VASE-DKV 6-11%, VASE-ATTNV 1% or less), so J/correct is +58% to +2,723% above
  the control, and 8B VASE-ATTNV at batch 8 had no correct rollout.
- VASE-ATTNV still costs more energy per token than its control at 2048-4096 at batch 16 (+17% on 8B GPQA at
  4096, +13% on 4B GPQA at 4096); its J/correct rarely beats the control.

## Cut-off rollouts

*Artifacts:* cut-off shares, correctness among cut-off and the all/mixed/none batch buckets come from
`per_question.jsonl` of the roots above; loop shares from `run_<k>/completions.jsonl` (last 1,500 words,
6-gram repeats; local copies for `results/full/`, `results/qwen3-4b_n50/`, `results/qwen3-8b_n50/`); the oracle
energy prize from a least-squares fit of each batch's decode energy to (steps, sum of rows x cache entries) over all
configs of a model and task (`HPML/scratch/an50.py`, `fit_energy` and `oracle`). Related notes:
`Early-Exit-KV-Eviction.md`, simulations `HPML/scratch/det_sim.py`, `amdahl_and_qlevel.py`.

A rollout is cut off when it reaches the token cap. The control is the same method with a budget of 8192, so nothing
is evicted; each budget row is a separate run with its own samples. Two independent controls agree within 0.3 points
on math and 1.4 on GPQA, so the rises below are not sampling noise.

| Task | Method, budget | Cut off, control | Cut off, eviction |
|---|---|---|---|
| Math | VASE-DKV 2048 / 1024 / 512 | 23.5% | 24.3% / 30.6% / 48.0% |
| Math | VASE-ATTNV 2048 / 1024 / 512 | 23.8% | 26.7% / 40.8% / 68.2% |
| GPQA | VASE-DKV 2048 / 1024 / 512 | 27.5% | 41.0% / 61.4% / 82.8% |
| GPQA | VASE-ATTNV 2048 / 1024 / 512 | 28.9% | 49.2% / 79.9% / 92.7% |

(0.6B, 500 and 198 questions.) At 1024 on 50 questions the rise is smaller on larger models: math 0.6B +4 / +17
points (DKV / ATTNV), 8B 0 / +6; GPQA 0.6B +34 / +52, 8B +11 / +10 (their controls already sit at 51-53%).

- **They cluster by question.** At control, 56-76% of math batches have no cut-off rollout, against 12-28% if rollouts
  were cut off independently. A question with no cut-off rollout in one control run shows one in a second control run
  13-18% of the time, so only larger shares (math VASE-ATTNV 1024: 37%; GPQA at 1024: 75-82%) show eviction making a
  new question spill.
- **They are mostly wrong.** Correct among cut-off rollouts at control: GPQA 1-8%; math 2-3% (0.6B), 11-15% (4B),
  23-25% (8B). Rollouts that finish are shorter under eviction (selection: only short ones escape the cap).
- **Verbatim loops on 0.6B only.** Share of cut-off rollouts whose last 1,500 words are over 50% repeated 6-grams
  (0.6B from the 500-question sweep). This is a strict test: it misses paraphrased re-examination, which the
  VaSE paper also describes as looping (see the compressibility check below):

| Config | 0.6B math | 0.6B GPQA | 4B math | 4B GPQA | 8B math | 8B GPQA |
|---|---|---|---|---|---|---|
| DKV control | 0% | 3% | 0% | 1% | 1% | 0% |
| DKV 1024 | 8% | 24% | 0% | 4% | 0% | 0% |
| ATTNV 1024 | 23% | 39% | 0% | 2% | 2% | 6% |
| ATTNV 512 | 44% | 57% | 4% | 6% | 8% | 4% |

  No finished rollout is a loop. Compressibility of the last 8,000 characters (zlib ratio, lower = more repetitive):
  cut-off rollouts are always more compressible than finished ones, strongly on 0.6B (median 0.03-0.28 against
  0.25-0.38) and mildly on 4B and 8B (0.22-0.29 against 0.26-0.34), so a softer form of repetition exists there
  but separates the two groups much less.
- **Energy at stake** (model fit of batch energy to steps and rows x cache entries, R2 0.84-0.98; a perfect detector
  stops every cut-off and wrong rollout, at token 0 / at token 4096; upper bounds, because a real rule cannot
  tell wrong from late-but-correct and a lock-step batch ends only when its last rollout does):

| | Control | VASE budget 1024 or 512 |
|---|---|---|
| Math, 0.6B / 4B / 8B | 30-38 / 19-22 / 19% (at 4096: 23-28 / 12-13 / 10-11%) | 33-40 / 21-33 / 18-33% |
| GPQA, 0.6B / 4B / 8B | 25 / 41-42 / 33-43% (at 4096: 18-19 / 25-26 / 19-25%) | 43-77 / 38-57 / 52-57% |

## Caveats

- **Questions, not rollouts, set the uncertainty.** Subsampling 1 or 3 of the 8 rollouts leaves mean accuracy
  unchanged; the standard error is 10-15 points at 10 questions and about 5 at 50 (a 95% interval of about +-10 points). More questions is the efficient way
  to tighten results; fewer rollouts save little time because step time barely depends on batch size.
- **GPUs differ in power.** The identical workload took 2.71-3.03 J/step on GPUs 1-7 (baseline, +-6%) and 3.48 on GPU 0
  (+21%), at identical step times (idle 80 W on GPU 0 against 61-69 W). GPU 0 is kept free; runs use GPUs 1-7;
  `config.json` records the GPU index. Sessions also differ (the same baseline gave 0.465-0.655 J/token across three
  sessions, part of it GPU 0), so only same-session comparisons count.
- **Harness setting.** A batch is the rollouts of one question (same prompt and cache length in every row, correlated
  difficulty); the code assumes one cache length, eviction step and position for all rows, so different prompts per
  row are not supported. Rows that finish leave the batch within 16 steps and are not refilled.
- **GPQA.** Every 0.6B config scores below chance (25%); the harness's GPQA file has the correct answer as option A
  for all 198 questions (choices not shuffled), so scores also reflect the model's letter preference and are not
  comparable to standard GPQA evaluations.
- Accuracy is the mean over rollouts (one-sample accuracy), not best-of-n. One trial per config.

## Working notes: claims we want to support (not findings)

**Claim 1. J/correct has a sweet spot in the token budget, and accuracy alone does not reveal it.** Supported for
VASE-DKV on math (section "Model size and sweet spot"), deeper at larger batch; no clear sweet spot on GPQA. Still
needed: dependence on `max_tokens`, a second trial.

**Claim 2. Eviction sometimes elicits reasoning that goes nowhere (longer, non-finishing rollouts), and stopping
such rollouts early would recover energy.**
1. Eviction raises the share of rollouts that hit the cap: supported.
2. Those rollouts are unproductive: mostly supported (correct among cut-off: GPQA 1-8%; math 2-25% at control);
   verbatim loops on 0.6B, only mild repetition on 4B and 8B.
3. They can be recognised early without touching rollouts that would finish: untested.
4. Stopping them saves energy at no accuracy cost: only modelled; needs an in-loop run.
5. The two claims meet in one figure: J/correct against budget with and without early stopping.

The detector idea, related work (KV-Rescue, EpiKV, Dynasor/Certaindex, early-exit probes), baselines, hypotheses
and limitations are in `Early-Exit-KV-Eviction.md`.
