#!/usr/bin/env bash
# Runs ON the VM (gcp_push_and_setup.sh starts it). Unpacks the repo into ~/hpml, installs the uv env
# (flash-attn built against the env's torch), downloads the sweep config's models and data
# (orchestrate.py --prepare), and checks the GPU, flash-attn, Zeus and the offline tests.
# Safe to rerun: the code is replaced; ~/hpml/sweep_results, the env and the HF cache are kept.
set -euo pipefail
CONFIG="${CONFIG:-configs/qwen3_0.6b.toml}"
cd ~
mkdir -p ~/hpml
# Keep results from an earlier setup: the tarball never contains sweep_results.
tar -xzf hpml.tgz
cd ~/hpml
# The tarball is the Windows working copy, where some files have CRLF endings; without this,
# git sees them as changed and every run's provenance says git_dirty.
git config core.autocrlf input 2>/dev/null || true
find deploy scissorhands-kv/deploy -name '*.sh' -exec sed -i 's/\r$//' {} + 2>/dev/null || true
chmod +x deploy/*.sh scissorhands-kv/deploy/*.sh 2>/dev/null || true

# The DLVM may still be finishing its first-boot driver install.
for i in $(seq 1 30); do nvidia-smi >/dev/null 2>&1 && break; echo "waiting for NVIDIA driver..."; sleep 10; done
nvidia-smi

# </dev/null: apt must not read this script's stdin.
if ! command -v tmux >/dev/null 2>&1; then
  sudo apt-get update -q </dev/null >/dev/null
  sudo apt-get -o DPkg::Lock::Timeout=300 install -y -q tmux </dev/null >/dev/null
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
# flash-attn is built from source against the env's torch (pyproject: no-build-isolation). That
# takes 30-60 min the first time and a lot of RAM per compile job, so the jobs are capped by RAM.
mem_gb=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo)
export MAX_JOBS="${MAX_JOBS:-$(( mem_gb / 8 > 0 ? mem_gb / 8 : 1 ))}"
uv sync --frozen --all-extras
PY="uv run --frozen python"
$PY - <<'PYEOF'
import torch
assert torch.cuda.is_available(), "CUDA not visible to torch"
names = {torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())}
print("torch", torch.__version__, "|", torch.cuda.device_count(), "GPU(s):", ", ".join(sorted(names)))
assert len(names) == 1, "mixed GPU models: energy numbers would not be comparable"
major, _ = torch.cuda.get_device_capability(0)
assert major >= 8, "VaSE needs Ampere or newer (flash-attn 2, bf16)"
import flash_attn
from flash_attn import flash_attn_with_kvcache  # noqa: F401  (VaSE's attention)
print("flash-attn", flash_attn.__version__)
PYEOF

# Models, datasets, planted set and the VaSE task exports for this config.
$PY orchestrate.py --config "$CONFIG" --prepare

# Offline tests of the orchestrator and both harnesses' new code (minutes, not the slow sweep tests).
uv run --frozen pytest -q tests src/hpml_26_project_team1/eval/reasoning_tasks/tests \
  scissorhands-kv/tests/test_correctness.py scissorhands-kv/tests/test_reasoning.py

# Zeus on the real GPU: idle power and the energy of a busy window.
(cd scissorhands-kv && $PY - <<'PYEOF'
import torch
from scissorhands.energy import EnergyMeter
m = EnergyMeter(idle_seconds=3)
assert m.enabled, "Zeus could not read the GPU energy counter"
x = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
m.begin("busy")
for _ in range(200): y = x @ x
e = m.end("busy")
print(f"Zeus OK: idle {m.idle_w:.1f} W, busy {e['gpu_j']/e['s']:.1f} W over {e['s']:.2f}s ({e['gpu_j']:.0f} J)")
PYEOF
)
$PY orchestrate.py --config "$CONFIG" --gpus "$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)" --dry_run | tail -n 2
echo "Setup complete. Start the sweep from your machine with ./deploy/gcp_watchdog.sh"
echo "(or here, by hand: tmux new -s sweep 'CONFIG=$CONFIG bash ~/hpml/deploy/vm_run_sweep.sh')"
