# Results

One folder per set of runs. Inside each: `<task>/<model>/max_tokens_<N>/n_<questions>/<impl>/<method>/<config>/`
with `config.json`, `metrics.json`, `overall_summary.txt` and `per_question.jsonl`. Budget 8192 is the
no-eviction control. All runs: A100-SXM4-40GB, 8 rollouts per question unless noted (AIME 2026 on 0.6B: 16).

| Folder | Runs |
|---|---|
| `full/` | Qwen3-0.6B, all questions: MATH-500 (500), GPQA (198), AIME 2026 (30); VASE-ATTNV and VASE-DKV, budgets 512-4096 and control; CUDA graph |
| `postreboot/` | Qwen3-0.6B, 10 questions, MATH-500 and GPQA: baseline, nosync and cudagraph decode loops in one session, and dense |
| `math/`, `gpqa/` | Qwen3-0.6B, 10 questions: first sweeps with VaSE's original loop (baseline), before the reboot |
| `qwen3-4b_n50/`, `qwen3-8b_n50/` | Qwen3-4B and 8B, first 50 questions of MATH-500 and GPQA, batch 8 |
| `bs32_n50/` | Qwen3-0.6B, first 50 questions of MATH-500 and GPQA, batch 32 |
| `qwen3-0.6b_bs16_n50/` | Qwen3-0.6B, first 50 MATH-500 questions, batch 16 |
| `qwen3-4b_bs16_n50/`, `qwen3-8b_bs16_n50/` | Qwen3-4B and 8B, first 50 questions, batch 16 |
| `qwen3-4b_aime26_n30/`, `qwen3-8b_aime26_n30/` | Qwen3-4B and 8B, AIME 2026 (30 questions), batch 8 and 16 |
| `maxtokens16k/` | Qwen3-0.6B, GPQA, 10 questions, `max_tokens` 16384 |
| `full_calibration/` | energy of an identical workload on each GPU, before and after the full runs |
| `n50_comparison/` | figures comparing the 50-question runs across models and batch sizes |
| `figures/` | figures of the first 10-question sweeps |
| `bs32_pilot/`, `qwen3-0.6b_aime26_n10/` | 10-question pilots of batch 32 and AIME 2026, replaced by the runs above |
| `gpu0_runs/` | runs from GPU 0, repeated on GPUs 1-7 because GPU 0 draws about 20% more power |

Redraw a folder's figures with `python plot.py --results results/<folder>`; `python aggregate_results.py <path>`
prints a table per config.
