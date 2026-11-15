#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

export VLLM_VERSION_OVERRIDE=0.1.dev0
export VLLM_USE_PRECOMPILED=1

uv sync --locked