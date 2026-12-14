#!/usr/bin/env bash
# Run a sweep. On the VM, inside tmux.
#
#   ./deploy/run_sweep.sh                                  LongBench v2, lru, ratios 2-5
#   DATA_FILE=data/planted_v1.jsonl KEEP_FIRST=4 \
#     POLICIES="lru recent random" RATIOS="2 3 5 20" \
#     ./deploy/run_sweep.sh                                planted facts
#   DATA_FILE=data/planted_v1.jsonl KEEP_FIRST=4 QFIRST=1 BATCH=32 \
#     POLICIES="lru recent" RATIOS="2 5 20" ./deploy/run_sweep.sh   needle, question first, batched
#   TASK=math PER_LEVEL=20 POLICIES="lru recent" BUDGETS="256 512" \
#     ./deploy/run_sweep.sh                                MATH-500, 100 problems
#   POOL=7 QSHARE=0.5 ... ./deploy/run_sweep.sh           span pooling + question-aware scoring
#   CUDA_GRAPH=1 ... ./deploy/run_sweep.sh                 decode replayed from a CUDA graph
#   EVICT_SLACK=1024 ... ./deploy/run_sweep.sh             batched eviction (cache grows 1024 past budget)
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
QFIRST="${QFIRST:-}"             # 1 = question and choices before the document
PROFILE_SIZES="${PROFILE_SIZES:-}"  # 1 = planted: profile one prompt per haystack size
BATCH="${BATCH:-1}"              # most prompts decoded together (needle: by haystack size)
BATCH_TOKENS="${BATCH_TOKENS:-80000}"  # most padded prompt tokens per batch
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
  [[ "$QFIRST" == "1" ]] && common+=(--question_first)
  [[ "$PROFILE_SIZES" == "1" ]] && common+=(--profile_sizes)
  (( BATCH > 1 )) && common+=(--batch_size "$BATCH" --batch_tokens "$BATCH_TOKENS")
  # Tags keep runs apart: a different dataset or setting never shares a file.
  tag=""
  [[ "$MODE" == "generate" ]] && tag="${tag}_gen${MAX_NEW}"
  [[ "$NO_FORCE" == "1" ]] && tag="${tag}_free"
  [[ -n "$DATA_FILE" ]] && tag="${tag}_$(basename "$DATA_FILE" .jsonl)"
  [[ "$KEEP_FIRST" != "0" ]] && tag="${tag}_sink${KEEP_FIRST}"
  [[ "$QFIRST" == "1" ]] && tag="${tag}_qfirst"
  (( BATCH > 1 )) && tag="${tag}_bs${BATCH}"
fi
if [[ -n "$LIMIT" ]]; then
  common+=(--limit "$LIMIT")
  tag="${tag}_lim${LIMIT}"
fi
# ATTN_FP32=1: the old all-fp32 attention, to compare against the default (model dtype)
if [[ "${ATTN_FP32:-}" == "1" ]]; then
  common+=(--attn_fp32)
  tag="${tag}_fp32attn"
fi
# POOL=7: span pooling. QSHARE=0.5: question-aware scoring keeps half the budget for
# the tokens the question attends to most (needle/longbench, question last).
if [[ -n "${POOL:-}" && "${POOL}" != "0" ]]; then
  common+=(--pool "$POOL")
  tag="${tag}_pool${POOL}"
fi
if [[ -n "${QSHARE:-}" && "${QSHARE}" != "0" ]]; then
  common+=(--question_share "$QSHARE")
  tag="${tag}_q${QSHARE}"
fi
# CUDA_GRAPH=1: decode from a captured CUDA graph (single prompts, lru/recent/full)
if [[ "${CUDA_GRAPH:-}" == "1" ]]; then
  common+=(--cuda_graph)
  tag="${tag}_graph"
fi
# EVICT_SLACK=N: batched eviction, the cache grows N tokens past the budget before a cut
if [[ -n "${EVICT_SLACK:-}" && "${EVICT_SLACK}" != "0" ]]; then
  common+=(--evict_slack "$EVICT_SLACK")
  tag="${tag}_slack${EVICT_SLACK}"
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

# Marker queue_run.sh waits for. NO_DONE=1 skips it, for a sweep that another
# sweep follows in the same job (else the VM is cleaned up before the second runs).
[[ "${NO_DONE:-}" == "1" ]] || touch results/SWEEP_DONE

# Power off when done. Results live on the boot disk and survive a stop.
if [[ "${SHUTDOWN:-0}" == "1" ]]; then
  echo
  echo "shutting down in 2 minutes, Ctrl-C then 'sudo shutdown -c' to cancel"
  sleep 120
  sudo poweroff
fi
