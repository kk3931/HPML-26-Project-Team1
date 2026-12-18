# Tangram H2O Patch

`tangram-h2o.patch` is the 17-file H2O diff based on Tangram `f431521249bcdbe0c0d682744a932563ddd0b1db`, H2O commit `bb24d6d7c9a7e1839f3d2c2e812e4a97e0a91358`, and native vLLM base `6fb0215eee44cf5e4b28f57e6739ef4a51945127`.

SHA-256: `8dc190d131bce8c44c6d8bf6bc7c02dfb6a16f46885cda3b0fef098ba40eec7e`.

`bootstrap_tangram.sh` verifies the revision, hash, allowed files, and reverse-apply state. It will not overwrite unrelated checkout changes.

From a clean checkout at the pinned revision, make the H2O changes, then regenerate:

```bash
git -C baselines/h2o/.engine/tangram add -N .
git -C baselines/h2o/.engine/tangram diff --binary \
  f431521249bcdbe0c0d682744a932563ddd0b1db -- \
  > baselines/h2o/patches/tangram-h2o.patch
sha256sum baselines/h2o/patches/tangram-h2o.patch
```

Update the allowlist and `PATCH_SHA256` in `bootstrap_tangram.sh`, then run setup twice and the bootstrap test. Setup applies the patch only after all checks pass.

```bash
bash baselines/h2o/setup.sh
bash baselines/h2o/setup.sh
bash baselines/h2o/tests/test_bootstrap_tangram.sh
```
