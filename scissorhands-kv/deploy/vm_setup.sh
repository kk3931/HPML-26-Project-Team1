#!/usr/bin/env bash
# Runs ON the VM. Unpacks the repo, checks the GPU, installs deps, pre-downloads model + data.
set -euo pipefail
cd ~
tar -xzf hpml.tgz
# The uv project is the outer repo (~/hpml); the code stays reachable at ~/scissorhands-kv,
# the path the other deploy scripts use. An older setup left a real folder there: keep its
# results, set the rest aside, and replace it with a link.
if [ -d ~/scissorhands-kv ] && [ ! -L ~/scissorhands-kv ]; then
  if [ -d ~/scissorhands-kv/results ] && [ ! -e ~/hpml/scissorhands-kv/results ]; then
    mv ~/scissorhands-kv/results ~/hpml/scissorhands-kv/results
  fi
  mv ~/scissorhands-kv ~/scissorhands-kv.pre-merge
  echo "Old ~/scissorhands-kv moved to ~/scissorhands-kv.pre-merge (results moved into ~/hpml)"
fi
ln -sfn ~/hpml/scissorhands-kv ~/scissorhands-kv
cd ~/hpml
# The tarball is the Windows working copy, where some files have CRLF endings; without this,
# git sees them as changed and every row's git_sha gets "-dirty".
git config core.autocrlf input 2>/dev/null || true

# The DLVM may still be finishing its first-boot driver install.
for i in $(seq 1 30); do nvidia-smi >/dev/null 2>&1 && break; echo "waiting for NVIDIA driver..."; sleep 10; done
nvidia-smi

# uv: installs Python 3.13 (from ~/hpml/.python-version) and the exact versions in ~/hpml/uv.lock
# into ~/hpml/.venv. uv finds that project from any folder below it, including ~/scissorhands-kv.
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv sync --frozen --all-extras
cd ~/scissorhands-kv
PY="uv run --frozen python"
$PY -c "import torch; assert torch.cuda.is_available(), 'CUDA not visible to torch'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

# </dev/null: this script arrives on stdin (bash -s), so apt must not read from it.
if ! command -v tmux >/dev/null 2>&1; then
  sudo apt-get update -q </dev/null >/dev/null
  sudo apt-get -o DPkg::Lock::Timeout=300 install -y -q tmux </dev/null >/dev/null
fi

# Warm the HF cache (model ~6 GB fp16, LongBench v2 ~450 MB).
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
$PY - <<EOF
from huggingface_hub import snapshot_download
from datasets import load_dataset
snapshot_download("$MODEL", allow_patterns=["*.json","*.safetensors","*.txt","*.model","tokenizer*"])
ds = load_dataset("THUDM/LongBench-v2", split="train"); print("LongBench v2:", len(ds), "examples")
# eval_reasoning.py's tasks (small)
print("MATH-500:", len(load_dataset("HuggingFaceH4/MATH-500", split="test")), "problems")
print("GSM8K:", len(load_dataset("openai/gsm8k", "main", split="test")), "problems")
EOF

uv run --frozen pytest -q
$PY tests/test_cache.py --model "$MODEL" --device cuda
# The real model in fp16 at 32k tokens against Hugging Face: the A/B/C/D logits behind every choice-mode answer.
$PY tests/check_real_model.py --model "$MODEL"
# Zeus sanity check on the real GPU: idle power and energy of a busy window.
$PY - <<'PYEOF'
import torch
from scissorhands.energy import EnergyMeter
m = EnergyMeter(idle_seconds=3)
assert m.enabled, "Zeus could not read the GPU energy counter"
x = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
m.begin("busy")
for _ in range(200): y = x @ x
e = m.end("busy")
print(f"Zeus OK: idle {m.idle_w:.1f} W, busy {e['gpu_j']/e['s']:.1f} W over {e['s']:.2f}s ({e['gpu_j']:.0f} J)")
PYEOF
echo "Setup complete. Next: ./deploy/run_sweep.sh (inside tmux; it uses 'uv run')"
