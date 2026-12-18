#!/usr/bin/env bash
# Cheaper LRU tracking (same eviction choices), most important first, so a run cut
# short still has the headline. On the VM: ./deploy/fast_tracking_runs.sh   (about 5 h on a T4)
# Reruns resume where they stopped.
set -euo pipefail
cd "$(dirname "$0")/.."
export KEEP_FIRST=4 POLICIES=lru
needle() { env NO_DONE=1 TASK=longbench DATA_FILE=data/planted_v1.jsonl PROFILE_SIZES=1 \
             POOL=7 QSHARE=0.5 "$@" ./deploy/run_sweep.sh; }

# 1. needle: LRU 1/20 with its full-cache reference, then 1/2 and 1/5
needle FULL=1 RATIOS=20
needle FULL=0 RATIOS="2 5"
# 2. MATH-500 with CUDA graphs but WITHOUT pooling: did pooling cost the accuracy?
TASK=math PER_LEVEL=20 FULL=1 BUDGETS="512 256" CUDA_GRAPH=1 ./deploy/run_sweep.sh
