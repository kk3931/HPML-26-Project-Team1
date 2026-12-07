#!/usr/bin/env bash
set -euo pipefail

h2o_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/h2o-bootstrap-test.XXXXXX")"
trap 'rm -rf "$tmp_dir"' EXIT

fail() {
    echo "bootstrap test: $*" >&2
    exit 1
}

source_repo="$tmp_dir/tangram-source"
remote="$tmp_dir/tangram-remote.git"
mkdir -p "$source_repo/vllm/config"
git -C "$source_repo" init --quiet
git -C "$source_repo" config user.name "H2O Bootstrap Test"
git -C "$source_repo" config user.email "h2o-bootstrap@example.invalid"
printf 'wrong-default\n' > "$source_repo/vllm/config/cache.py"
git -C "$source_repo" add vllm/config/cache.py
git -C "$source_repo" commit --quiet -m wrong-default
wrong_revision="$(git -C "$source_repo" rev-parse HEAD)"

printf '%s\n' "$wrong_revision" > /dev/null
printf 'placeholder\n' > "$source_repo/.vllm_base_commit"
printf 'pinned-source\n' >> "$source_repo/vllm/config/cache.py"
git -C "$source_repo" add .vllm_base_commit vllm/config/cache.py
git -C "$source_repo" commit --quiet -m pinned-source
pinned_revision="$(git -C "$source_repo" rev-parse HEAD)"
printf '%s\n' "$pinned_revision" > "$source_repo/.vllm_base_commit"
git -C "$source_repo" commit --quiet -am pinned-base
pinned_revision="$(git -C "$source_repo" rev-parse HEAD)"
native_base_revision="$(head -n 1 "$source_repo/.vllm_base_commit")"
git -C "$source_repo" branch pinned "$pinned_revision"

printf 'h2o-patched\n' >> "$source_repo/vllm/config/cache.py"
git -C "$source_repo" diff --binary "$pinned_revision" -- vllm/config/cache.py \
    > "$tmp_dir/tangram-h2o.patch"
patch_sha="$(python3 -c 'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$tmp_dir/tangram-h2o.patch")"

git -C "$source_repo" reset --quiet --hard "$pinned_revision"
git clone --quiet --bare "$source_repo" "$remote"
git --git-dir="$remote" update-ref refs/heads/main "$wrong_revision"
git --git-dir="$remote" update-ref refs/heads/pinned "$pinned_revision"
git --git-dir="$remote" symbolic-ref HEAD refs/heads/main

make_fixture_project() {
    local project="$1"
    mkdir -p "$project/patches"
    cp "$tmp_dir/tangram-h2o.patch" "$project/patches/tangram-h2o.patch"
    sed \
        -e "s|^TANGRAM_REPOSITORY=.*|TANGRAM_REPOSITORY=\"$remote\"|" \
        -e "s|^TANGRAM_REVISION=.*|TANGRAM_REVISION=\"$pinned_revision\"|" \
        -e "s|^VLLM_BASE_REVISION=.*|VLLM_BASE_REVISION=\"$native_base_revision\"|" \
        -e "s|^PATCH_SHA256=.*|PATCH_SHA256=\"$patch_sha\"|" \
        "$h2o_dir/bootstrap_tangram.sh" > "$project/bootstrap_tangram.sh"
    chmod +x "$project/bootstrap_tangram.sh"
}

fresh_project="$tmp_dir/fresh-project"
make_fixture_project "$fresh_project"
"$fresh_project/bootstrap_tangram.sh"
fresh_engine="$fresh_project/.engine/tangram"
[[ "$(git -C "$fresh_engine" rev-parse HEAD)" == "$pinned_revision" ]] || fail \
    "fresh clone did not use the pinned revision"
if git -C "$fresh_engine" symbolic-ref -q HEAD >/dev/null; then
    fail "fresh clone is not detached"
fi
first_status="$(git -C "$fresh_engine" status --porcelain=v1 --untracked-files=all | sha256sum)"
"$fresh_project/bootstrap_tangram.sh"
second_status="$(git -C "$fresh_engine" status --porcelain=v1 --untracked-files=all | sha256sum)"
[[ "$first_status" == "$second_status" ]] || fail \
    "second bootstrap invocation changed the checkout"

wrong_project="$tmp_dir/wrong-project"
make_fixture_project "$wrong_project"
mkdir -p "$wrong_project/.engine"
git clone --quiet "$remote" "$wrong_project/.engine/tangram"
wrong_before="$(git -C "$wrong_project/.engine/tangram" rev-parse HEAD)"
if "$wrong_project/bootstrap_tangram.sh" >"$tmp_dir/wrong.out" 2>&1; then
    fail "existing wrong-revision checkout unexpectedly succeeded"
fi
[[ "$(git -C "$wrong_project/.engine/tangram" rev-parse HEAD)" == "$wrong_before" ]] || fail \
    "existing wrong-revision checkout was moved"
grep -q "refusing to overwrite local state" "$tmp_dir/wrong.out" || fail \
    "wrong-revision refusal was unclear"

marker="$fresh_engine/local-bootstrap-test.txt"
printf 'keep\n' > "$marker"
patched_before="$(git -C "$fresh_engine" rev-parse HEAD)"
if "$fresh_project/bootstrap_tangram.sh" >"$tmp_dir/modified.out" 2>&1; then
    fail "modified checkout unexpectedly succeeded"
fi
[[ -f "$marker" ]] || fail "modified checkout marker was removed"
[[ "$(git -C "$fresh_engine" rev-parse HEAD)" == "$patched_before" ]] || fail \
    "modified checkout HEAD was moved"
grep -q "outside the H2O patch" "$tmp_dir/modified.out" || fail \
    "modified-checkout refusal was unclear"

printf 'bootstrap clone/pin/idempotence/safety test: PASS\n'
