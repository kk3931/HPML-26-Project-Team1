#!/usr/bin/env bash
# Runs ON the VM, in the tmux session "sweep" (gcp_watchdog.sh starts it). Runs orchestrate.py on every
# GPU of this VM, or on GPUS (a comma list) if set: a cloud VM's GPUs are one model on one host, so
# the config's gpus list (written for the lab box, which leaves out GPU 0) doesn't apply here.
#   CONFIG=configs/qwen3_0.6b.toml bash ~/hpml/deploy/vm_run_sweep.sh            # run / resume
#   CONFIG=configs/qwen3_0.6b.toml bash ~/hpml/deploy/vm_run_sweep.sh --check    # exit 0 if every job is done
# Extra arguments go to orchestrate.py (e.g. --n_examples 2 for a smoke pass; give the same to --check).
set -uo pipefail
CONFIG="${CONFIG:-configs/qwen3_0.6b.toml}"
HPML="${HPML:-$HOME/hpml}"
export PATH="$HOME/.local/bin:$PATH"
cd "$HPML" || exit 1
GPUS="${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ' | paste -sd, -)}"
if [ -z "$GPUS" ]; then echo "no GPUs found (nvidia-smi)"; exit 1; fi
ORCH=(uv run --frozen python orchestrate.py --config "$CONFIG" --gpus "$GPUS")

if [ "${1:-}" = "--check" ]; then
  shift
  # "N jobs (...); D done, T to run": done when nothing is left to run
  left=$("${ORCH[@]}" "$@" --dry_run | sed -n 's/.* done, \([0-9][0-9]*\) to run.*/\1/p' | tail -n 1)
  echo "jobs left: ${left:-unknown}"
  [ "${left:-1}" = 0 ]
  exit $?
fi

# After a Spot reclaim the VM reboots: the last orchestrator's lock is stale, and its pid may now belong
# to another process, which would make orchestrate.py refuse to start. No orchestrator runs now.
if ! pgrep -f "python orchestrate.py" >/dev/null; then
  for lock in "$HPML"/sweep_results/*/orchestrate.lock; do   # the configs' results_root
    if [ -e "$lock" ]; then rm -f "$lock"; echo "removed stale $lock"; fi
  done
fi
echo "$(date -u +%FT%TZ) orchestrate.py on GPUs $GPUS"
exec "${ORCH[@]}" "$@"
