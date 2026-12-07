# Phase 3 H2O Evaluation Harness

This is the common Phase 3 entry point for LongBench v2, custom deterministic planted-fact NIAH, MATH-500, and gated GPQA Diamond. It preserves the historical LongBench/NIAH files and their schemas; new runs use `h2o-eval-v1` JSONL records.

All commands run from the repository root with the isolated environment:

```bash
bash baselines/h2o/setup.sh
```

## Dry Runs

```bash
uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset longbench-v2 --mode h2o --dry-run --limit 1 \
  --prompt-order question-last --max-model-len 16384 --max-new-tokens 64 \
  --out /tmp/h2o-longbench-question-last-dry.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset niah --mode h2o --dry-run --limit 1 \
  --prompt-order question-first --context-tokens 2048 \
  --max-model-len 9216 --max-new-tokens 64 \
  --out /tmp/h2o-niah-question-first-dry.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset math-500 --mode dense --dry-run --limit 1 \
  --max-model-len 9216 --max-new-tokens 64 \
  --out /tmp/h2o-math500-dry.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset gpqa-diamond --mode dense --dry-run --limit 1 \
  --max-model-len 9216 --max-new-tokens 64 \
  --out /tmp/h2o-gpqa-dry.jsonl
```

GPQA Diamond is official `Idavidrein/gpqa` with config `gpqa_diamond` and the `train` split, which is the repository's Diamond subset. Access is gated; the command requires an authenticated Hugging Face account with accepted dataset access. An access failure is explicit, and no other dataset is substituted. On the authenticated L4, the command performs the official CPU-only field-mapping and token-count dry run without persisting the raw question or answer choices.

## One-Sample GPU Smoke

Use no warmup by default and keep `--max-new-tokens 64` or lower. The result file must not already exist unless `--overwrite` is supplied.

```bash
uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset math-500 --mode dense --limit 1 --max-new-tokens 64 \
  --max-model-len 9216 --out /tmp/h2o-math500-dense-smoke.jsonl
```

Repeat with `--mode h2o --h2o-budget-tokens 2048 --h2o-observation-window 0` to compare the exact same deterministic sample and prompt. Pass `--pair-with /tmp/h2o-math500-dense-smoke.jsonl` on the H2O run. Pairing is validated from the run's prepared sample manifest before GPU initialization or inference, and it is independent of completion/failure records.

## Full Team Runs on an A100

Select the desired prompt order and run dense and H2O separately. These are full-run commands, not Phase 3 smoke commands.

```bash
uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset longbench-v2 --mode dense --prompt-order question-last \
  --max-model-len 32768 --max-new-tokens 256 \
  --out baselines/h2o/results/phase3-longbench-ql-dense.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset longbench-v2 --mode h2o --prompt-order question-last \
  --max-model-len 32768 --max-new-tokens 256 \
  --h2o-budget-tokens 2048 --h2o-observation-window 0 \
  --pair-with baselines/h2o/results/phase3-longbench-ql-dense.jsonl \
  --out baselines/h2o/results/phase3-longbench-ql-h2o-full.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset niah --mode dense --prompt-order question-first \
  --context-tokens 16384 --niah-depths 10,50,90 \
  --max-model-len 32768 --max-new-tokens 64 \
  --out baselines/h2o/results/phase3-niah-qf-dense.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset niah --mode h2o --prompt-order question-first \
  --context-tokens 16384 --niah-depths 10,50,90 \
  --max-model-len 32768 --max-new-tokens 64 \
  --h2o-budget-tokens 2048 --h2o-observation-window 0 \
  --pair-with baselines/h2o/results/phase3-niah-qf-dense.jsonl \
  --out baselines/h2o/results/phase3-niah-qf-h2o-full.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset math-500 --mode dense --max-model-len 32768 \
  --max-new-tokens 8192 \
  --out baselines/h2o/results/phase3-math500-dense.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset math-500 --mode h2o --max-model-len 32768 \
  --max-new-tokens 8192 --h2o-budget-tokens 2048 \
  --h2o-observation-window 0 \
  --pair-with baselines/h2o/results/phase3-math500-dense.jsonl \
  --out baselines/h2o/results/phase3-math500-h2o-full.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset gpqa-diamond --mode dense --max-model-len 32768 \
  --max-new-tokens 8192 \
  --out baselines/h2o/results/phase3-gpqa-diamond-dense.jsonl

uv run --frozen --project baselines/h2o python baselines/h2o/evaluate.py \
  --dataset gpqa-diamond --mode h2o --max-model-len 32768 \
  --max-new-tokens 8192 --h2o-budget-tokens 2048 \
  --h2o-observation-window 0 \
  --pair-with baselines/h2o/results/phase3-gpqa-diamond-dense.jsonl \
  --out baselines/h2o/results/phase3-gpqa-diamond-h2o-full.jsonl
```

Use the same model/dataset revisions, seed, prompt order, context values, and output cap for paired runs. The configured seed reaches both LLM initialization and `SamplingParams` generation; historical `longbench.py` callers retain the backward-compatible default seed `0`. GPU and hardware identity are embedded in every sample record; do not compare energy across hardware labels without qualification.

## Measurement Boundaries

- Natural EOS is enabled. `output-capped` is emitted when vLLM reports `finish_reason=length` or the completion cap is reached.
- Wall time is measured around `LLM.generate` after a CUDA synchronization. Request metrics provide TTFT, prefill, and decode timings where available.
- Zeus measures per-request GPU energy. Separate prefill/decode energy is unavailable in the offline generation API and is recorded as unavailable rather than estimated.
- Physical KV pool usage and eviction-free calls/blocks reuse the existing `longbench.CacheObserver` instrumentation.
- LongBench and GPQA answers require one unambiguous A/B/C/D. MATH requires a complete final `\\boxed{}` and uses `math-verify`, with the locked extended LaTeX parser for symbolic fallback.
- LongBench prompts are never truncated. Provably impossible prompts are detected before full tokenization when their UTF-8 payload exceeds the pinned tokenizer's conservative per-token byte bound. Those records have `input_tokens=null`, `prompt_hash=null`, and an explicit preflight exclusion reason rather than an invented exact count; all other prompts receive exact Qwen chat-template tokenization.
- NIAH generated contexts match `--context-tokens` exactly after tokenization.
- Energy per correct is `null` when there are zero correct answers.

NIAH is labeled `custom deterministic planted-fact NIAH`; it is not reported as an official NIAH benchmark result.
