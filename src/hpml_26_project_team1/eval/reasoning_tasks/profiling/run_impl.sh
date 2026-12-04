#!/usr/bin/env bash
# Evidence for one decode-loop optimization (impls.py), against baseline:
#   1. profiles: baseline (skipped if already done) and IMPL, 8 configs at a time on GPUs 0-7
#   2. equivalence: IMPL vs. baseline on questions 0 and 1 of every config
#   3. profiling/RESULTS.md (compare.py)
#   4. macro sweeps with energy: one job per (task, method, budget or control), 8 at a time on
#      GPUs 0-7 (10 questions x 8 rollouts, max_tokens 8192)
#   5. aggregate tables, baseline and IMPL side by side
#
#   bash profiling/run_impl.sh nosync               # all steps
#   bash profiling/run_impl.sh nosync profile       # one step: profile | equiv | compare | sweep | aggregate
#
# Run inside tmux on the GPU machine, with the eval environment active (or PYTHON=/path/to/python).
# Logs: $LOG_DIR (default ~/logs/IMPL). Settings below can be overridden from the environment,
# e.g. PROFILE_ROOT=profiling_postreboot to keep a new session's profiles apart from older ones.
set -uo pipefail

IMPL=${1:?usage: run_impl.sh IMPL [profile|equiv|compare|sweep|aggregate]}
STEP=${2:-all}
PYTHON=${PYTHON:-python}
BUDGET=${BUDGET:-1024}
MAX_TOKENS=${MAX_TOKENS:-8192}
N_EXAMPLES=${N_EXAMPLES:-10}
MODEL=${MODEL:-Qwen/Qwen3-0.6B}
TASKS=${TASKS:-"math gpqa"}
MODES=${MODES:-"range_sink_sample_attn cur_resample_gauss"}
LOG_DIR=${LOG_DIR:-$HOME/logs/$IMPL}
PROFILE_ROOT=${PROFILE_ROOT:-profiling}  # where profiles, equivalence results and RESULTS.md go
RESULTS_ROOT=${RESULTS_ROOT:-results}    # where sweep results go (impl is a folder level inside)

cd "$(dirname "$0")/.." || exit 1   # eval/reasoning_tasks
mkdir -p "$LOG_DIR"
FAILED=0

# Run "label:command" jobs in parallel, one GPU each (GPU = position in the list).
run_parallel() {
  local gpu=0 pids=() labels=()
  for job in "$@"; do
    local label=${job%%:*} cmd=${job#*:}
    echo "  GPU $gpu: $label"
    CUDA_VISIBLE_DEVICES=$gpu bash -c "$cmd" > "$LOG_DIR/$label.log" 2>&1 &
    pids+=($!); labels+=("$label"); gpu=$((gpu + 1))
  done
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "  FAILED: ${labels[$i]} (see $LOG_DIR/${labels[$i]}.log)"; FAILED=1
    fi
  done
}

# One job per (task, mode, budget-or-control); prints "label:command" lines.
profile_jobs() {
  local impl=$1
  for task in $TASKS; do for mode in $MODES; do for b in $BUDGET control; do
    if [ -f "$PROFILE_ROOT/$impl/${task}_${mode}_$b/summary.json" ]; then
      echo "  skip (done): $impl ${task}_${mode}_$b" >&2; continue
    fi
    echo "prof_${impl}_${task}_${mode}_$b:$PYTHON profiling/profile_decode.py --impl $impl --task $task --mode $mode --budget $b --out_root $PROFILE_ROOT"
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
    jobs+=("eq_${task}_${mode}_$b:$PYTHON profiling/check_equivalence.py --impl $IMPL --task $task --mode $mode --budget $b --questions 0,1 --out_root $PROFILE_ROOT")
  done; done; done
  run_parallel "${jobs[@]}"
}

step_compare() {
  echo "== compare"
  $PYTHON profiling/compare.py "$PROFILE_ROOT" > "$LOG_DIR/compare.log" 2>&1 && echo "  -> $PROFILE_ROOT/RESULTS.md" || { echo "  FAILED: compare"; FAILED=1; }
}

step_sweep() {
  echo "== sweeps $IMPL (energy)"
  local jobs=()
  for task in $TASKS; do for mode in $MODES; do for b in $BUDGET $MAX_TOKENS; do  # budget = max_tokens is the control
    jobs+=("sweep_${task}_${mode}_$b:$PYTHON vase.py --model $MODEL --tasks $task --methods $mode --budgets $b --max_tokens $MAX_TOKENS --n_examples $N_EXAMPLES --zeus --impl $IMPL --output_root $RESULTS_ROOT")
  done; done; done
  run_parallel "${jobs[@]}"
}

step_aggregate() {
  echo "== aggregate"
  local model_name=${MODEL##*/}
  for task in $TASKS; do
    # n_{questions} is N_EXAMPLES, or the task size when that is smaller (full run: 198 for GPQA)
    for dir in "$RESULTS_ROOT/$task/$model_name/max_tokens_$MAX_TOKENS"/n_*; do
      $PYTHON aggregate_results.py "$dir" | tee "$LOG_DIR/aggregate_${task}_$(basename "$dir").txt"
    done
  done
}

case $STEP in
  all) step_profile; step_equiv; step_compare; step_sweep; step_aggregate ;;
  profile|equiv|compare|sweep|aggregate) "step_$STEP" ;;
  *) echo "unknown step $STEP"; exit 2 ;;
esac
[ $FAILED -eq 0 ] && echo "done: $IMPL ($STEP)" || { echo "some jobs failed: $IMPL ($STEP)"; exit 1; }
