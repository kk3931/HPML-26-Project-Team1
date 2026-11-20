#!/usr/bin/env bash
# Runs ON the VM: full-cache baseline + Scissorhands on a compute-heavy reasoning task (eval_reasoning.py).
#   tmux new -s reason 'TASK=math500 ./deploy/run_reasoning_sweep.sh'      (detach: Ctrl-b d)
#   TASK=math500 ./deploy/run_reasoning_sweep.sh --check                   exit 0 only if every run is complete
# Env knobs:
#   TASK=math500|gsm8k (default math500), MODEL, LIMIT (first N problems; default all: 500 / 1319),
#   MAX_NEW (default per task: 2048 / 1024), LOAD_IN_4BIT=1
#   RATIOS="2 3 4 5": B = full-cache answer length / R per problem (needs the full run, which goes first)
#   BUDGETS="128 256": fixed budgets (--budget B). POLICY=random|recent: baselines (_<policy> suffix).
#   KEEP_FIRST=4: never evict the first 4 tokens (attention sinks; _sink4 suffix).
#   FULL=0 skips the full-cache run (its file must already exist for RATIOS).
# Writes the summary only if the whole sweep finished. Rerun it to resume.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
TASK="${TASK:-math500}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
LIMIT="${LIMIT:-}"
MAX_NEW="${MAX_NEW:-}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-}"
RATIOS="${RATIOS:-2 3 4 5}"
BUDGETS="${BUDGETS:-}"
POLICY="${POLICY:-scissorhands}"
KEEP_FIRST="${KEEP_FIRST:-}"
FULL="${FULL:-1}"
case "$TASK" in
  math500) N=500 ;;
  gsm8k) N=1319 ;;
  *) echo "unknown TASK $TASK (math500 or gsm8k)" >&2; exit 2 ;;
esac
EXPECT="${LIMIT:-$N}"

TAG=$(basename "$MODEL")_${TASK}
ARGS=(--task "$TASK" --model "$MODEL")
if [ -n "$MAX_NEW" ]; then TAG+=_new$MAX_NEW; ARGS+=(--max_new_tokens "$MAX_NEW"); fi
if [ -n "$LOAD_IN_4BIT" ]; then TAG+=_4bit; ARGS+=(--load_in_4bit); fi
if [ -n "$LIMIT" ]; then TAG+=_limit$LIMIT; ARGS+=(--limit "$LIMIT"); fi
PSUF=""
if [ "$POLICY" != "scissorhands" ]; then PSUF="_$POLICY"; fi
COMP_ARGS=(--policy "$POLICY")
if [ -n "$KEEP_FIRST" ] && [ "$KEEP_FIRST" != 0 ]; then PSUF+="_sink$KEEP_FIRST"; COMP_ARGS+=(--keep_first "$KEEP_FIRST"); fi
if [ "$RATIOS" = "none" ]; then RATIOS=""; fi
REF="results/${TAG}_full.jsonl"

FILES=()
if [ "$FULL" != "0" ]; then FILES+=("$REF"); fi
for R in $RATIOS; do FILES+=("results/${TAG}_r${R}${PSUF}.jsonl"); done
for B in $BUDGETS; do FILES+=("results/${TAG}_b${B}${PSUF}.jsonl"); done
if [ ${#FILES[@]} -eq 0 ]; then echo "nothing to run" >&2; exit 2; fi
S=""
if [ "$FULL" = "0" ]; then S+="_nofull"; fi
if [ -n "$RATIOS" ]; then S+="_r${RATIOS// /-}"; fi
if [ -n "$BUDGETS" ]; then S+="_b${BUDGETS// /-}"; fi
if [ -n "$RATIOS$BUDGETS" ]; then S+="$PSUF"; fi
SUMMARY="results/${TAG}${S}_summary.txt"

PY="uv run --frozen python"
complete() { $PY summarize.py --expect "$EXPECT" "${FILES[@]}"; }
if [ "${1:-}" = "--check" ]; then complete; exit $?; fi

mkdir -p results logs
rm -f "$SUMMARY"
if [ "$FULL" != "0" ]; then
  $PY eval_reasoning.py "${ARGS[@]}" --budget none --out "$REF" 2>&1 | tee "logs/${TAG}_full.log"
fi
if [ -n "$RATIOS" ]; then
  # --ratio budgets come from the full run's answer lengths, so it must be finished first.
  if ! $PY summarize.py --expect "$EXPECT" "$REF"; then
    echo "the full-cache run $REF isn't complete; the ratio runs need it" >&2
    exit 1
  fi
fi
for R in $RATIOS; do
  $PY eval_reasoning.py "${ARGS[@]}" "${COMP_ARGS[@]}" --ratio "$R" --ratio_ref "$REF" \
    --out "results/${TAG}_r${R}${PSUF}.jsonl" 2>&1 | tee "logs/${TAG}_r${R}${PSUF}.log"
done
for B in $BUDGETS; do
  $PY eval_reasoning.py "${ARGS[@]}" "${COMP_ARGS[@]}" --budget "$B" \
    --out "results/${TAG}_b${B}${PSUF}.jsonl" 2>&1 | tee "logs/${TAG}_b${B}${PSUF}.log"
done

if ! complete; then
  echo "SWEEP NOT FINISHED: no summary written. Rerun to resume." >&2
  exit 1
fi
{ $PY summarize.py "${FILES[@]}"; echo; if [ -f "$REF" ]; then $PY analyze.py --baseline "$REF" "$REF" "${FILES[@]}"; fi; } | tee "$SUMMARY"
