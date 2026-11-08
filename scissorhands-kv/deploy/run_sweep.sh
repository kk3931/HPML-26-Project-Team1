#!/usr/bin/env bash
# Runs ON the VM: full-cache baseline + Scissorhands at the paper's compression ratios.
#   tmux new -s sweep './deploy/run_sweep.sh'      (detach: Ctrl-b d)
#   ./deploy/run_sweep.sh --check                  exit 0 only if every run has all its usable rows
# Env knobs: MODEL, MAX_LEN, MODE (generate|choice), LIMIT, RATIOS (or "none"), LOAD_IN_4BIT=1, ONLY_UNTRUNCATED=1, EXPECT, SHUFFLE=1 (reorder each question's options, _shuf files)
# BUDGETS="4000 8000": fixed-budget runs (--budget B) after the ratio runs. POLICY=random|recent: the eviction
# rule for every compressed run (default scissorhands; other policies get a _<policy> file suffix).
# FULL=0 skips the full-cache run, e.g. when another VM already ran the reference.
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
SHUFFLE="${SHUFFLE:-}"
EXPECT="${EXPECT:-}"
BUDGETS="${BUDGETS:-}"
POLICY="${POLICY:-scissorhands}"
FULL="${FULL:-1}"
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
if [ -n "$SHUFFLE" ]; then TAG+=_shuf; ARGS+=(--shuffle_choices); fi
if [ -n "$LIMIT" ]; then TAG+=_limit$LIMIT; ARGS+=(--limit "$LIMIT"); fi
PSUF=""
if [ "$POLICY" != "scissorhands" ]; then PSUF="_$POLICY"; fi
COMP_ARGS=(--policy "$POLICY")
# The summary's name says which runs it covers. RATIOS=none: no ratio runs (an empty RATIOS falls back to the default above).
S=""
if [ "$FULL" = "0" ]; then S+="_nofull"; fi
if [ "$RATIOS" = "none" ]; then RATIOS=""; if [ -z "$BUDGETS" ]; then S+="_fullonly"; fi
elif [ "$RATIOS" != "2 3 4 5" ]; then S+="_r${RATIOS// /-}"; fi
if [ -n "$BUDGETS" ]; then S+="_b${BUDGETS// /-}"; fi
if [ -n "$RATIOS$BUDGETS" ]; then S+="$PSUF"; fi
SUMMARY="results/${TAG}${S}_summary.txt"

FILES=()
if [ "$FULL" != "0" ]; then FILES+=("results/${TAG}_full.jsonl"); fi
for R in $RATIOS; do FILES+=("results/${TAG}_r${R}${PSUF}.jsonl"); done
for B in $BUDGETS; do FILES+=("results/${TAG}_b${B}${PSUF}.jsonl"); done
if [ ${#FILES[@]} -eq 0 ]; then echo "nothing to run: FULL=0 with no RATIOS or BUDGETS" >&2; exit 2; fi

PY="uv run --frozen python"
complete() { $PY summarize.py --expect "$EXPECT" "${FILES[@]}"; }

if [ "${1:-}" = "--check" ]; then
  complete
  exit $?
fi

mkdir -p results logs
rm -f "$SUMMARY"
if [ "$FULL" != "0" ]; then
  $PY eval_longbench_v2.py "${ARGS[@]}" --budget none --out "results/${TAG}_full.jsonl" 2>&1 | tee "logs/${TAG}_full.log"
fi

for R in $RATIOS; do
  $PY eval_longbench_v2.py "${ARGS[@]}" "${COMP_ARGS[@]}" --ratio "$R" --out "results/${TAG}_r${R}${PSUF}.jsonl" 2>&1 | tee "logs/${TAG}_r${R}${PSUF}.log"
done
for B in $BUDGETS; do
  $PY eval_longbench_v2.py "${ARGS[@]}" "${COMP_ARGS[@]}" --budget "$B" --out "results/${TAG}_b${B}${PSUF}.jsonl" 2>&1 | tee "logs/${TAG}_b${B}${PSUF}.log"
done

if ! complete; then
  echo "SWEEP NOT FINISHED: no summary written. Rerun to resume." >&2
  exit 1
fi
$PY summarize.py "${FILES[@]}" | tee "$SUMMARY"
