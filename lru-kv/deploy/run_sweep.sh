#!/usr/bin/env bash
# Full cache plus a sweep of compression ratios. Run on the VM inside tmux.
#
#   ./deploy/run_sweep.sh                      full sweep
#   LIMIT=10 ./deploy/run_sweep.sh             quick smoke run, separate files
#   RATIOS="2 4 8" ./deploy/run_sweep.sh
#   POLICIES="lru recent random" ./deploy/run_sweep.sh
#   SHUTDOWN=1 ./deploy/run_sweep.sh           power the VM off when finished
#
# Reruns resume: finished questions are skipped, so a reclaimed Spot VM only
# costs the question that was in flight.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
DTYPE="${DTYPE:-float16}"        # Turing has no bfloat16
MAX_LEN="${MAX_LEN:-32000}"
MODE="${MODE:-choice}"
RATIOS="${RATIOS:-2 3 4 5}"
POLICIES="${POLICIES:-lru}"
LIMIT="${LIMIT:-}"
KEEP_FIRST="${KEEP_FIRST:-0}"

common=(--model "$MODEL" --dtype "$DTYPE" --max_len "$MAX_LEN" --mode "$MODE"
        --keep_first "$KEEP_FIRST")
tag=""
if [[ -n "$LIMIT" ]]; then
  common+=(--limit "$LIMIT")
  tag="_lim${LIMIT}"          # limited runs get their own files, never mixed with a full sweep
fi

run() {   # run <outfile> <extra flags...>
  local out="results/$1"; shift
  echo
  echo "=== $out ==="
  uv run python eval_longbench_v2.py "${common[@]}" "$@" --out "$out"
}

# Reference: no eviction. Every other number is compared against this.
run "full${tag}.jsonl" --budget none

for policy in $POLICIES; do
  for r in $RATIOS; do
    run "${policy}_r${r}${tag}.jsonl" --ratio "$r" --policy "$policy"
  done
done

echo
echo "=== summary ==="
uv run python summarize.py results/*"${tag}".jsonl

# Power off when done. Results are on the boot disk and survive a stop, so
# start the VM again to collect them, or scp them off before it goes down.
if [[ "${SHUTDOWN:-0}" == "1" ]]; then
  echo
  echo "shutting down in 2 minutes, Ctrl-C then 'sudo shutdown -c' to cancel"
  sleep 120
  sudo poweroff
fi