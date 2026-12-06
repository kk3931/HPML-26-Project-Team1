# H2O Tangram Patch Provenance

- Tangram source: `f431521249bcdbe0c0d682744a932563ddd0b1db`
- Native vLLM wheel base: `6fb0215eee44cf5e4b28f57e6739ef4a51945127`
- H2O branch commit: `bb24d6d7c9a7e1839f3d2c2e812e4a97e0a91358`
- Patch: `tangram-h2o.patch`
- Patch SHA-256: `8dc190d131bce8c44c6d8bf6bc7c02dfb6a16f46885cda3b0fef098ba40eec7e`
- Scope: 17 files, 1,327 insertions, 28 deletions.

The patch contains H2O configuration, scheduler/worker integration, query capture, persistent slot scores, physical KV compaction integration, Phase 1 query-coverage validation, and focused H2O tests. It excludes the separate Ray lazy-import change, deleted Tangram benchmark fixtures, and all unrelated upstream files.

The isolated `uv.lock` is adapted from the committed djd2196 Linux/CUDA 3.12 lock: the root package becomes the virtual `hpml-h2o` project and both editable-path references move to `.engine/tangram`. Resolved package versions and CUDA 13 hashes are otherwise unchanged.

`bootstrap_tangram.sh` refuses to replace a modified checkout and verifies the Tangram revision, native vLLM base ancestry, patch hash, exact reverse-apply state, and the 17-path allowlist.
