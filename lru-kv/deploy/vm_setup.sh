#!/usr/bin/env bash
# Runs ON THE VM. Unpacks the repo, installs deps, checks the GPU and Zeus.
set -euo pipefail

echo "=== unpack ==="
# Keep finished results across a re-push, so an interrupted sweep resumes
# instead of starting over.
if [ -d ~/hpml/lru-kv/results ]; then
  rm -rf ~/results_keep && mv ~/hpml/lru-kv/results ~/results_keep
fi
rm -rf ~/hpml
tar -xzf ~/hpml.tgz -C ~
# A script saved with Windows line endings fails here ("bash\r: No such file"),
# so strip them from every shell script that came over.
find ~/hpml -name '*.sh' -exec sed -i 's/\r$//' {} +
cd ~/hpml/lru-kv
if [ -d ~/results_keep ]; then
  mv ~/results_keep results
  echo "kept $(ls results/*.jsonl 2>/dev/null | wc -l) result files from before"
fi

echo
echo "=== GPU ==="
nvidia-smi --query-gpu=name,driver_version,memory.total,power.draw --format=csv

# Zeus reads energy through NVML. No power reading means no measurement.
POWER=$(nvidia-smi --query-gpu=power.draw --format=csv,noheader || echo FAILED)
case "$POWER" in
  *N/A*|*FAILED*)
    echo "FATAL: no power telemetry on this instance. Energy cannot be measured."
    echo "Delete this VM and create another, possibly in a different zone."
    exit 1 ;;
esac
echo "power telemetry OK: $POWER"

echo
echo "=== uv ==="
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

echo
echo "=== dependencies (from the shared uv.lock) ==="
# --frozen fails if the lock is stale rather than quietly re-resolving,
# which would give this VM different versions from everyone else.
uv sync --frozen

echo
echo "=== tests ==="
# pyproject.toml lives in ~/hpml, and the paths below are relative to it
cd ~/hpml
uv run pytest lru-kv/tests -q

echo
echo "=== GPU and Zeus check ==="
uv run python lru-kv/deploy/check_gpu.py

echo
echo "Ready. Next:"
echo "  gcloud compute ssh <vm> --zone <zone>"
echo "  cd ~/hpml/lru-kv && tmux new -s sweep './deploy/run_sweep.sh'"
