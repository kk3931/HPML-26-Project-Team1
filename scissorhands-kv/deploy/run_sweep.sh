#!/usr/bin/env bash
# Runs ON the VM: full-cache baseline + Scissorhands at the paper's compression ratios.
#   tmux new -s sweep './deploy/run_sweep.sh'      (detach: Ctrl-b d)
#   ./deploy/run_sweep.sh --check                  exit 0 only if every run has all its usable rows
# Env knobs: MODEL, MAX_LEN, MODE (generate|choice), LIMIT, RATIOS (or "none"), LOAD_IN_4BIT=1, ONLY_UNTRUNCATED=1, EXPECT
# EXPECT is the usable rows each run must reach (default: LIMIT, or else all 503 questions).
# ONLY_UNTRUNCATED=1 needs it set, because how many questions fit depends on the tokenizer and MAX_LEN.
# Exits 0 and writes the summary only if the whole sweep finished. Rerun it to resume.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
# Growing the KV cache chunk by chunk fragments CUDA memory: at 64k on a T4 the allocator hits the
# limit, frees its cache and retries, which costs time. Expandable segments grow blocks in place.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
MAX_LEN="${MAX_LEN:-32000}"
MODE="${MODE:-generate}"
RATIOS="${RATIOS:-2 3 4 5}"
LIMIT="${LIMIT:-}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-}"
ONLY_UNTRUNCATED="${ONLY_UNTRUNCATED:-}"
EXPECT="${EXPECT:-}"
if [ -n "$ONLY_UNTRUNCATED" ] && [ -z "$EXPECT" ]; then
  echo "ONLY_UNTRUNCATED=1 needs EXPECT, the number of questions that fit (116 for Qwen2.5 at 32000)" >&2
  exit 2
fi
EXPECT="${EXPECT:-${LIMIT:-503}}"

# Each kind of run gets its own files, so a smoke run can't be mistaken for part of a full sweep.
TAG=$(basename "$MODEL")_${MAX_LEN}_${MODE}
ARGS=(--model "$MODEL" --max_len "$MAX_LEN" --mode "$MODE")
if [ -n "$LOAD_IN_4BIT" ]; then TAG+=_4bit; ARGS+=(--load_in_4bit); fi
if [ -n "$ONLY_UNTRUNCATED" ]; then TAG+=_whole; ARGS+=(--only_untruncated); fi
if [ -n "$LIMIT" ]; then TAG+=_limit$LIMIT; ARGS+=(--limit "$LIMIT"); fi
SUMMARY="results/${TAG}_summary.txt"
# RATIOS=none: the full-cache run only (an empty RATIOS falls back to the default above).
if [ "$RATIOS" = "none" ]; then RATIOS=""; SUMMARY="results/${TAG}_fullonly_summary.txt"
elif [ "$RATIOS" != "2 3 4 5" ]; then SUMMARY="results/${TAG}_r${RATIOS// /-}_summary.txt"; fi

FILES=("results/${TAG}_full.jsonl")
for R in $RATIOS; do FILES+=("results/${TAG}_r${R}.jsonl"); done

PY="uv run --frozen python"
complete() { $PY summarize.py --expect "$EXPECT" "${FILES[@]}"; }

if [ "${1:-}" = "--check" ]; then
  complete
  exit $?
fi

mkdir -p results logs
rm -f "$SUMMARY"
$PY eval_longbench_v2.py "${ARGS[@]}" --budget none --out "results/${TAG}_full.jsonl" 2>&1 | tee "logs/${TAG}_full.log"

for R in $RATIOS; do
  $PY eval_longbench_v2.py "${ARGS[@]}" --ratio "$R" --out "results/${TAG}_r${R}.jsonl" 2>&1 | tee "logs/${TAG}_r${R}.log"
done

if ! complete; then
  echo "SWEEP NOT FINISHED: no summary written. Rerun to resume." >&2
  exit 1
fi
$PY summarize.py "${FILES[@]}" | tee "$SUMMARY"
