#!/usr/bin/env bash
# Runs ON the VM: several run_reasoning_sweep.sh configurations one after another, so the watchdog can
# drive them as one sweep (SWEEP_SCRIPT=run_reasoning_chain.sh). Each step resumes where it stopped.
#   TASK=math500 ./deploy/run_reasoning_chain.sh            run every step, then write a combined summary
#   TASK=math500 ./deploy/run_reasoning_chain.sh --check    exit 0 only if every step is complete
# The full-cache run must already be complete (every step uses FULL=0 and its answer lengths as budgets).
# Steps (each line: env settings for run_reasoning_sweep.sh). Override with STEPS (newline-separated).
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
TASK="${TASK:-math500}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
export TASK MODEL
DEFAULT_STEPS='RATIOS="2 3"
RATIOS=2 KEEP_FIRST=4
RATIOS=2 KEEP_FIRST=4 POLICY=recent'
STEPS="${STEPS:-$DEFAULT_STEPS}"
TAG=$(basename "$MODEL")_${TASK}
REF="results/${TAG}_full.jsonl"

run_steps() {  # $1: extra argument for every step ("" or --check)
  local rc=0
  while IFS= read -r step; do
    [ -n "$step" ] || continue
    if ! env -u RATIOS -u BUDGETS -u POLICY -u KEEP_FIRST FULL=0 bash -c "$step ./deploy/run_reasoning_sweep.sh $1"; then rc=1; [ -n "$1" ] || break; fi
  done <<< "$STEPS"
  return $rc
}

if [ "${1:-}" = "--check" ]; then run_steps --check >/dev/null 2>&1; exit $?; fi
if ! run_steps ""; then
  echo "CHAIN NOT FINISHED: rerun to resume." >&2
  exit 1
fi
FILES=("$REF")
for f in results/${TAG}_r*.jsonl; do FILES+=("$f"); done
SUMMARY="results/${TAG}_chain_summary.txt"
PY="uv run --frozen python"
{ $PY summarize.py "${FILES[@]}"; echo; $PY analyze.py --baseline "$REF" "${FILES[@]}"; } | tee "$SUMMARY"
