#!/usr/bin/env bash
# Evidence for one decode-loop optimization (impls.py), against baseline:
#   1. profiles: baseline (skipped if already done) and IMPL, 8 configs, on GPUs 1-7 as they free up
#   2. equivalence: IMPL vs. baseline on questions 0 and 1 of every config
#   3. profiling/RESULTS.md (compare.py)
#   4. sweeps with energy: one job per (task, method, budget) on GPUs 1-7, started as GPUs free
#      up (default: 10 questions x 8 rollouts, max_tokens 8192, budgets 1024 and control)
#   5. aggregate tables, baseline and IMPL side by side
#
#   bash profiling/run_impl.sh nosync               # all steps
#   bash profiling/run_impl.sh nosync profile       # one step: profile | equiv | compare | sweep | aggregate
#
# Run inside tmux on the GPU machine, with the eval environment active (or PYTHON=/path/to/python).
# Logs: $LOG_DIR (default ~/logs/IMPL). Settings below can be overridden from the environment,
# e.g. PROFILE_ROOT=profiling/postreboot to keep a new session's profiles apart from older ones.
set -uo pipefail

IMPL=${1:?usage: run_impl.sh IMPL [profile|equiv|compare|sweep|aggregate]}
STEP=${2:-all}
PYTHON=${PYTHON:-python}
BUDGET=${BUDGET:-1024}
MAX_TOKENS=${MAX_TOKENS:-8192}
N_EXAMPLES=${N_EXAMPLES-10}              # first N questions per task; empty = the full datasets
BUDGETS=${BUDGETS:-"$BUDGET $MAX_TOKENS"}  # sweep budgets; budget = MAX_TOKENS is the no-eviction control
ROLLOUTS=${ROLLOUTS:-}                    # rollouts per question as one batch; empty = the task default (8)
DENSE=${DENSE:-0}                        # 1: the sweep also runs dense (HF cache)
GPUS=${GPUS:-"1 2 3 4 5 6 7"}            # GPU 0 stays free for development
MODEL=${MODEL:-Qwen/Qwen3-0.6B}
TASKS=${TASKS:-"math gpqa"}
MODES=${MODES:-"range_sink_sample_attn cur_resample_gauss"}
LOG_DIR=${LOG_DIR:-$HOME/logs/$IMPL}
PROFILE_ROOT=${PROFILE_ROOT:-profiling}  # where profiles, equivalence results and RESULTS.md go
RESULTS_ROOT=${RESULTS_ROOT:-results}    # where sweep results go (impl is a folder level inside)

cd "$(dirname "$0")/.." || exit 1   # eval/reasoning_tasks
mkdir -p "$LOG_DIR"
FAILED=0

# Run "label:command" jobs on $GPUS, one job per GPU at a time; a job starts when a GPU is free.
run_parallel() {
  local fifo pids=() labels=() gpu job label cmd
  fifo=$(mktemp -u); mkfifo "$fifo"; exec 3<>"$fifo"; rm -f "$fifo"
  for gpu in $GPUS; do echo "$gpu" >&3; done      # tokens: the free GPUs
  for job in "$@"; do
    label=${job%%:*}; cmd=${job#*:}
    read -r -u 3 gpu
    echo "  GPU $gpu: $label  $(date +%H:%M)"
    ( CUDA_VISIBLE_DEVICES=$gpu bash -c "$cmd" > "$LOG_DIR/$label.log" 2>&1; rc=$?; echo "$gpu" >&3; exit $rc ) &
    pids+=($!); labels+=("$label")
  done
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "  FAILED: ${labels[$i]} (see $LOG_DIR/${labels[$i]}.log)"; FAILED=1
    fi
  done
  exec 3>&-
}

# One job per (task, mode, budget-or-control); prints "label:command" lines.
profile_jobs() {
  local impl=$1
  for task in $TASKS; do for mode in $MODES; do for b in $BUDGET control; do
    if [ -f "$PROFILE_ROOT/$impl/${task}_${mode}_$b/summary.json" ]; then
      echo "  skip (done): $impl ${task}_${mode}_$b" >&2; continue
    fi
    echo "prof_${impl}_${task}_${mode}_$b:$PYTHON profiling/profile_decode.py --impl $impl --task $task --mode $mode --budget $b --model $MODEL --out_root $PROFILE_ROOT"
  done; done; done
}

step_profile() {
  for impl in baseline "$IMPL"; do
    echo "== profile $impl"
    mapfile -t jobs < <(profile_jobs "$impl")
    [ ${#jobs[@]} -gt 0 ] && run_parallel "${jobs[@]}"
  done
}

step_equiv() {
  echo "== equivalence $IMPL vs baseline"
  local jobs=()
  for task in $TASKS; do for mode in $MODES; do for b in $BUDGET control; do
    jobs+=("eq_${task}_${mode}_$b:$PYTHON profiling/check_equivalence.py --impl $IMPL --task $task --mode $mode --budget $b --questions 0,1 --model $MODEL --out_root $PROFILE_ROOT")
  done; done; done
  run_parallel "${jobs[@]}"
}

step_compare() {
  echo "== compare"
  $PYTHON profiling/compare.py "$PROFILE_ROOT" > "$LOG_DIR/compare.log" 2>&1 && echo "  -> $PROFILE_ROOT/RESULTS.md" || { echo "  FAILED: compare"; FAILED=1; }
}

step_sweep() {
  echo "== sweeps $IMPL (energy): tasks $TASKS, budgets $BUDGETS, questions ${N_EXAMPLES:-all}, GPUs $GPUS"
  local jobs=() common n_arg=""
  [ -n "$N_EXAMPLES" ] && n_arg="--n_examples $N_EXAMPLES"
  common="--model $MODEL --max_tokens $MAX_TOKENS $n_arg --zeus --impl $IMPL --output_root $RESULTS_ROOT${ROLLOUTS:+ --rollouts $ROLLOUTS}"
  if [ "$DENSE" = 1 ]; then  # dense (the slowest loop) first, so it does not end up last
    for task in $TASKS; do jobs+=("sweep_${task}_dense:$PYTHON vase.py $common --tasks $task --methods dense"); done
  fi
  for task in $TASKS; do for mode in $MODES; do for b in $BUDGETS; do
    jobs+=("sweep_${task}_${mode}_$b:$PYTHON vase.py $common --tasks $task --methods $mode --budgets $b")
  done; done; done
  run_parallel "${jobs[@]}"
}

step_aggregate() {
  echo "== aggregate"
  local model_name=${MODEL##*/}
  for task in $TASKS; do
    # n_{questions} is N_EXAMPLES, or the task size when that is smaller (full run: 198 for GPQA)
    for dir in "$RESULTS_ROOT/$task/$model_name/max_tokens_$MAX_TOKENS"/n_*; do
      [ -d "$dir" ] || { echo "  FAILED: no results under $dir"; FAILED=1; continue; }
      $PYTHON aggregate_results.py "$dir" | tee "$LOG_DIR/aggregate_${task}_$(basename "$dir").txt" \
        || { echo "  FAILED: aggregate $dir"; FAILED=1; }
    done
  done
}

case $STEP in
  all) step_profile; step_equiv; step_compare; step_sweep; step_aggregate ;;
  profile|equiv|compare|sweep|aggregate) "step_$STEP" ;;
  *) echo "unknown step $STEP"; exit 2 ;;
esac
[ $FAILED -eq 0 ] && echo "done: $IMPL ($STEP)" || { echo "some jobs failed: $IMPL ($STEP)"; exit 1; }
