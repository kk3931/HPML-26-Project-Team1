#!/usr/bin/env bash
set -euo pipefail

TANGRAM_REPOSITORY="https://github.com/aiha-lab/tangram.git"
TANGRAM_REVISION="f431521249bcdbe0c0d682744a932563ddd0b1db"
VLLM_BASE_REVISION="6fb0215eee44cf5e4b28f57e6739ef4a51945127"
PATCH_SHA256="8dc190d131bce8c44c6d8bf6bc7c02dfb6a16f46885cda3b0fef098ba40eec7e"

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
engine_dir="$project_dir/.engine/tangram"
patch_path="$project_dir/patches/tangram-h2o.patch"

fail() {
    echo "H2O bootstrap: $*" >&2
    exit 1
}

[[ -f "$patch_path" ]] || fail "missing $patch_path"
actual_patch_sha="$(python3 -c 'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$patch_path")"
[[ "$actual_patch_sha" == "$PATCH_SHA256" ]] || fail \
    "patch hash is $actual_patch_sha, expected $PATCH_SHA256"

mkdir -p "$project_dir/.engine"
fresh_checkout=false
if [[ ! -e "$engine_dir" ]]; then
    git clone --quiet --no-checkout "$TANGRAM_REPOSITORY" "$engine_dir" || fail \
        "failed to clone Tangram"
    fresh_checkout=true
fi
[[ -d "$engine_dir/.git" ]] || fail \
    "$engine_dir exists but is not a Git checkout; remove or move it explicitly"

if [[ "$fresh_checkout" == true ]]; then
    git -C "$engine_dir" cat-file -e "$TANGRAM_REVISION^{commit}" 2>/dev/null || \
        git -C "$engine_dir" fetch --quiet origin "$TANGRAM_REVISION"
    git -C "$engine_dir" cat-file -e "$TANGRAM_REVISION^{commit}" 2>/dev/null || fail \
        "pinned Tangram revision $TANGRAM_REVISION is unavailable"
    git -C "$engine_dir" checkout --quiet --detach "$TANGRAM_REVISION" || fail \
        "failed to check out pinned Tangram revision $TANGRAM_REVISION"
fi

head_revision="$(git -C "$engine_dir" rev-parse HEAD 2>/dev/null || true)"
[[ -n "$head_revision" ]] || fail \
    "$engine_dir has no HEAD; refusing to initialize an existing checkout"
[[ "$head_revision" == "$TANGRAM_REVISION" ]] || fail \
    "$engine_dir is at $head_revision, expected $TANGRAM_REVISION; refusing to overwrite local state"

git -C "$engine_dir" cat-file -e "$VLLM_BASE_REVISION^{commit}" 2>/dev/null || fail \
    "native vLLM base $VLLM_BASE_REVISION is unavailable in the Tangram history"
git -C "$engine_dir" merge-base --is-ancestor \
    "$VLLM_BASE_REVISION" "$TANGRAM_REVISION" || fail \
    "native vLLM base is not an ancestor of the pinned Tangram revision"
recorded_vllm_base="$(head -n 1 "$engine_dir/.vllm_base_commit")"
[[ "$recorded_vllm_base" == "$VLLM_BASE_REVISION" ]] || fail \
    "Tangram records native vLLM base $recorded_vllm_base, expected $VLLM_BASE_REVISION"

is_patch_path() {
    case "$1" in
        tests/config/test_compression_config.py \
        | tests/v1/attention/test_h2o_scorer.py \
        | vllm/config/cache.py \
        | vllm/config/compression.py \
        | vllm/engine/arg_utils.py \
        | vllm/entrypoints/llm.py \
        | vllm/v1/attention/compression/compressor.py \
        | vllm/v1/attention/compression/eviction_regime.py \
        | vllm/v1/attention/compression/executor.py \
        | vllm/v1/attention/compression/h2o.py \
        | vllm/v1/attention/compression/qk_scorer_base.py \
        | vllm/v1/attention/compression/scorer.py \
        | vllm/v1/attention/compression/slot_scores.py \
        | vllm/v1/core/sched/output.py \
        | vllm/v1/core/sched/scheduler.py \
        | vllm/v1/worker/compression_model_runner_mixin.py \
        | vllm/v1/worker/gpu_model_runner.py)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

verify_patch_paths() {
    local status_line path
    while IFS= read -r status_line; do
        [[ -n "$status_line" ]] || continue
        path="${status_line:3}"
        is_patch_path "$path" || fail \
            "$engine_dir has a local change outside the H2O patch: $path"
    done < <(git -C "$engine_dir" status --porcelain --untracked-files=all)
}

if git -C "$engine_dir" apply --reverse --check "$patch_path" 2>/dev/null; then
    verify_patch_paths
    echo "H2O Tangram checkout is already patched at $TANGRAM_REVISION"
    exit 0
fi

if [[ -n "$(git -C "$engine_dir" status --porcelain --untracked-files=all)" ]]; then
    fail "$engine_dir has local changes that are not the exact H2O patch; refusing to overwrite them"
fi

git -C "$engine_dir" apply --check "$patch_path" || fail \
    "H2O patch does not apply cleanly to $TANGRAM_REVISION"
git -C "$engine_dir" apply "$patch_path"
git -C "$engine_dir" apply --reverse --check "$patch_path" || fail \
    "applied checkout does not exactly match the pinned H2O patch"
verify_patch_paths
echo "Prepared H2O Tangram at $engine_dir"
