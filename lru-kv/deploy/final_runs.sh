#!/usr/bin/env bash
# The final-report runs, most important first, so a run cut short still has the
# headline numbers. On the VM: ./deploy/final_runs.sh   (about 7 h on a T4)
# Reruns resume where they stopped.
set -euo pipefail
cd "$(dirname "$0")/.."
export KEEP_FIRST=4
needle() { env NO_DONE=1 TASK=longbench DATA_FILE=data/planted_v1.jsonl RATIOS=20 POLICIES=lru \
             PROFILE_SIZES=1 "$@" ./deploy/run_sweep.sh; }

# 1. headline pair on one GPU: full cache without LRU tracking, best LRU at 1/20
needle FULL=1 POOL=7 QSHARE=0.5
# 2. which part helps: span pooling only, question scoring only
needle FULL=0 POOL=7
needle FULL=0 QSHARE=0.5
# 3. MATH-500: pooling, decoding from a CUDA graph (full cache too)
TASK=math PER_LEVEL=20 POLICIES=lru BUDGETS="512 256" POOL=7 CUDA_GRAPH=1 ./deploy/run_sweep.sh
