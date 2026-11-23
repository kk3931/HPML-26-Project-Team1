#!/usr/bin/env bash
# Run a sweep. On the VM, inside tmux.
#
#   ./deploy/run_sweep.sh                                  LongBench v2, lru, ratios 2-5
#   DATA_FILE=data/planted_v1.jsonl KEEP_FIRST=4 \
#     POLICIES="lru recent random" RATIOS="2 3 5 20" \
#     ./deploy/run_sweep.sh                                planted facts, the real experiment
#   LIMIT=10 ./deploy/run_sweep.sh                         smoke run, separate files
#   MODE=choice ./deploy/run_sweep.sh                    old behaviour: no decode, faster
#   NO_FORCE=1 MAX_NEW=1024 ./deploy/run_sweep.sh         free reasoning, where eviction can lengthen output
#   SHUTDOWN=1 ./deploy/run_sweep.sh                       power off when finished
#
# Reruns resume: finished questions are skipped, so a reclaimed Spot VM only
# costs the question in flight.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
DTYPE="${DTYPE:-float16}"        # Turing has no bfloat16
MAX_LEN="${MAX_LEN:-32000}"
MODE="${MODE:-generate}"         # generate measures decode energy and output length; choice skips decoding
MAX_NEW="${MAX_NEW:-128}"        # identical output cap for every config
NO_FORCE="${NO_FORCE:-}"         # 1 = let the model reason freely instead of forcing "The correct answer is ("
RATIOS="${RATIOS:-2 3 4 5}"
POLICIES="${POLICIES:-lru}"
LIMIT="${LIMIT:-}"
KEEP_FIRST="${KEEP_FIRST:-0}"    # 4 protects attention sinks; required for a fair policy comparison
DATA_FILE="${DATA_FILE:-}"       # a planted-facts jsonl, or empty for LongBench v2
FULL="${FULL:-1}"                # also run the uncompressed reference
CLOSED_BOOK="${CLOSED_BOOK:-}"   # 1 adds the no-document control

common=(--model "$MODEL" --dtype "$DTYPE" --max_len "$MAX_LEN" --mode "$MODE"
        --keep_first "$KEEP_FIRST" --max_new_tokens "$MAX_NEW")
[[ "$NO_FORCE" == "1" ]] && common+=(--no_force)
[[ -n "$DATA_FILE" ]] && common+=(--data_file "$DATA_FILE")

# Tags keep runs apart: a limited run, a different dataset or a different sink
# setting must never land in the same file as a full sweep.
tag=""
[[ "$MODE" == "generate" ]] && tag="${tag}_gen${MAX_NEW}"
[[ "$NO_FORCE" == "1" ]] && tag="${tag}_free"
[[ -n "$DATA_FILE" ]] && tag="${tag}_$(basename "$DATA_FILE" .jsonl)"
[[ "$KEEP_FIRST" != "0" ]] && tag="${tag}_sink${KEEP_FIRST}"
if [[ -n "$LIMIT" ]]; then
  common+=(--limit "$LIMIT")
  tag="${tag}_lim${LIMIT}"
fi

run() {   # run <name> <extra flags...>
  local out="results/$1${tag}.jsonl"; shift
  echo
  echo "=== $out ==="
  uv run python eval_longbench_v2.py "${common[@]}" "$@" --out "$out"
}

# Reference first: every other number is compared against it.
[[ "$FULL" == "1" ]] && run full --budget none
[[ "$CLOSED_BOOK" == "1" ]] && run closedbook --budget none --closed_book

for policy in $POLICIES; do
  for r in $RATIOS; do
    run "${policy}_r${r}" --ratio "$r" --policy "$policy"
  done
done

echo
echo "=== summary ==="
uv run python summarize.py results/*"${tag}".jsonl

# Marker the boot script checks, so a restart doesn't rerun a finished sweep.
touch results/SWEEP_DONE

# Power off when done. Results live on the boot disk and survive a stop.
if [[ "${SHUTDOWN:-0}" == "1" ]]; then
  echo
  echo "shutting down in 2 minutes, Ctrl-C then 'sudo shutdown -c' to cancel"
  sleep 120
  sudo poweroff
fi
