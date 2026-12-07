#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

command -v uv >/dev/null 2>&1 || {
    echo "H2O setup requires uv: https://docs.astral.sh/uv/" >&2
    exit 1
}

"$project_dir/bootstrap_tangram.sh"

export VLLM_TARGET_DEVICE=cuda
export VLLM_VERSION_OVERRIDE=0.1.dev0
export VLLM_USE_PRECOMPILED=1

uv python install 3.12
uv sync --locked --project "$project_dir" --python 3.12

echo "H2O environment ready at $project_dir/.venv"