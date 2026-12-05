#!/usr/bin/env bash
# Run a sweep. On the VM, inside tmux.
#
#   ./deploy/run_sweep.sh                                  LongBench v2, lru, ratios 2-5
#   DATA_FILE=data/planted_v1.jsonl KEEP_FIRST=4 \
#     POLICIES="lru recent random" RATIOS="2 3 5 20" \
#     ./deploy/run_sweep.sh                                planted facts
#   TASK=math PER_LEVEL=20 POLICIES="lru recent" BUDGETS="256 512" \
#     ./deploy/run_sweep.sh                                MATH-500, 100 problems
#   LIMIT=10 ./deploy/run_sweep.sh                         smoke run, separate files
#   MODE=choice ./deploy/run_sweep.sh                      old behaviour: no decode, faster
#   NO_FORCE=1 MAX_NEW=1024 ./deploy/run_sweep.sh          free reasoning
#   SHUTDOWN=1 ./deploy/run_sweep.sh                       power off when finished
#
# Every setting does WARMUP untimed runs first and profiles PROFILE_N prompts in
# an extra untimed run (<file>.profile.json/.txt). REPEAT_N > 0 adds a short
# repeatability run: REPEAT_N prompts measured REPEAT times each, for the full
# cache and for REPEAT_SETTING, to put error bars on the energy numbers.
#
# Reruns resume: finished questions are skipped, so a reclaimed VM only
# costs the question in flight.
set -euo pipefail
cd "$(dirname "$0")/.."

TASK="${TASK:-longbench}"        # longbench (also planted, via DATA_FILE) or math
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
DTYPE="${DTYPE:-float16}"        # Turing has no bfloat16
MAX_LEN="${MAX_LEN:-32000}"
MODE="${MODE:-generate}"         # generate measures decode energy and output length; choice skips decoding
NO_FORCE="${NO_FORCE:-}"         # 1 = let the model reason freely instead of forcing "The correct answer is ("
RATIOS="${RATIOS:-2 3 4 5}"      # longbench/planted: budget = prompt length / ratio
BUDGETS="${BUDGETS:-256 512}"    # math: budget in tokens (the cache grows while decoding)
PER_LEVEL="${PER_LEVEL:-20}"     # math: first N problems of each level (5 levels)
POLICIES="${POLICIES:-lru}"
LIMIT="${LIMIT:-}"
DATA_FILE="${DATA_FILE:-}"       # a planted-facts jsonl, or empty for LongBench v2
FULL="${FULL:-1}"                # also run the uncompressed reference
CLOSED_BOOK="${CLOSED_BOOK:-}"   # 1 adds the no-document control (longbench/planted)
WARMUP="${WARMUP:-1}"
PROFILE_N="${PROFILE_N:-1}"
REPEAT="${REPEAT:-3}"
REPEAT_N="${REPEAT_N:-0}"        # prompts in the repeatability run, 0 = skip it
REPEAT_SETTING="${REPEAT_SETTING:-}"  # e.g. "lru 256"; default: first policy, first budget/ratio

if [[ "$TASK" == "math" ]]; then
  MAX_NEW="${MAX_NEW:-2048}"
  KEEP_FIRST="${KEEP_FIRST:-4}"
  # Math-Verify grades answers as math (1/2 == 0.5); pulled in for this run only
  PY=(uv run --with "math-verify[antlr4_13_2]>=0.5" python eval_math500.py)
  common=(--model "$MODEL" --dtype "$DTYPE" --keep_first "$KEEP_FIRST"
          --max_new_tokens "$MAX_NEW" --per_level "$PER_LEVEL"
          --warmup "$WARMUP" --profile_n "$PROFILE_N")
  tag="_math500_pl${PER_LEVEL}_gen${MAX_NEW}_sink${KEEP_FIRST}"
else
  MAX_NEW="${MAX_NEW:-128}"
  KEEP_FIRST="${KEEP_FIRST:-0}"  # 4 protects attention sinks; required for a fair policy comparison
  PY=(uv run python eval_longbench_v2.py)
  common=(--model "$MODEL" --dtype "$DTYPE" --max_len "$MAX_LEN" --mode "$MODE"
          --keep_first "$KEEP_FIRST" --max_new_tokens "$MAX_NEW"
          --warmup "$WARMUP" --profile_n "$PROFILE_N")
  [[ "$NO_FORCE" == "1" ]] && common+=(--no_force)
  [[ -n "$DATA_FILE" ]] && common+=(--data_file "$DATA_FILE")
  # Tags keep runs apart: a different dataset or setting never shares a file.
  tag=""
  [[ "$MODE" == "generate" ]] && tag="${tag}_gen${MAX_NEW}"
  [[ "$NO_FORCE" == "1" ]] && tag="${tag}_free"
  [[ -n "$DATA_FILE" ]] && tag="${tag}_$(basename "$DATA_FILE" .jsonl)"
  [[ "$KEEP_FIRST" != "0" ]] && tag="${tag}_sink${KEEP_FIRST}"
fi
if [[ -n "$LIMIT" ]]; then
  common+=(--limit "$LIMIT")
  tag="${tag}_lim${LIMIT}"
fi

run() {   # run <name> <extra flags...>
  local out="results/$1${tag}.jsonl"; shift
  echo
  echo "=== $out ==="
  "${PY[@]}" "${common[@]}" "$@" --out "$out"
}

# Reference first: every other number is compared against it.
[[ "$FULL" == "1" ]] && run full --budget none
[[ "$CLOSED_BOOK" == "1" && "$TASK" != "math" ]] && run closedbook --budget none --closed_book

if [[ "$TASK" == "math" ]]; then
  # budget outer, policy inner: a sweep cut short still has matched pairs
  for b in $BUDGETS; do
    for policy in $POLICIES; do run "${policy}_b${b}" --budget "$b" --policy "$policy"; done
  done
else
  for policy in $POLICIES; do
    for r in $RATIOS; do run "${policy}_r${r}" --ratio "$r" --policy "$policy"; done
  done
fi

# Repeatability: same prompts measured REPEAT times, so energy gets error bars.
if (( REPEAT_N > 0 )); then
  read -r rp rb <<<"${REPEAT_SETTING:-$(echo "$POLICIES" | awk '{print $1}') $(
    [[ "$TASK" == "math" ]] && echo "$BUDGETS" | awk '{print $1}' || echo "$RATIOS" | awk '{print $1}')}"
  saved=("${common[@]}"); savedtag="$tag"
  common+=(--repeat "$REPEAT" --limit "$REPEAT_N" --profile_n 0)
  tag="${tag}_rep${REPEAT}x${REPEAT_N}"
  run full --budget none
  if [[ "$TASK" == "math" ]]; then
    run "${rp}_b${rb}" --budget "$rb" --policy "$rp"
  else
    run "${rp}_r${rb}" --ratio "$rb" --policy "$rp"
  fi
  common=("${saved[@]}"); tag="$savedtag"
fi

echo
echo "=== summary ==="
uv run python summarize.py results/*"${tag}"*.jsonl

# Marker the boot script checks, so a restart doesn't rerun a finished sweep.
touch results/SWEEP_DONE

# Power off when done. Results live on the boot disk and survive a stop.
if [[ "${SHUTDOWN:-0}" == "1" ]]; then
  echo
  echo "shutting down in 2 minutes, Ctrl-C then 'sudo shutdown -c' to cancel"
  sleep 120
  sudo poweroff
fi
