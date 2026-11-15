# Tangram H2O Runbook

## Why Tangram

The project needs KV-cache compression while retaining vLLM's optimized, batched inference path. Hugging Face eager attention does not provide Tangram's FlashAttention-based ragged KV paging and physical block reclamation. This implementation keeps FlashAttention for model inference and adds a secondary QK attention-scoring pass for H2O.

## What H2O Does

H2O accumulates normalized attention contributions per retained KV slot, selects heavy hitters at eviction boundaries, compacts the KV pages, and returns dropped physical blocks to vLLM's block pool. Decode queries update scores each token; decode eviction runs every 32 generated tokens. Prefill scoring observes a bounded trailing query window, currently 32 queries per compression boundary, rather than materializing full prompt attention.

## Supported Configuration

- One NVIDIA GPU, tensor/pipeline/data parallel sizes of 1.
- `page_group_size=4`, FlashAttention, and contiguous identity/adjacent KV-head grouping.
- `compression_budget_scope="uniform"`; custom head-cluster maps are rejected for H2O.
- H2O budget, chunk size, and `max_num_batched_tokens` are 2,048; `compression_evict_current_chunk=True`; decode eviction interval is 32.
- Identity grouping is the supported fallback; no custom cluster-map file is required. Other compression scorers are not restricted by the H2O-specific validation.

The scorer's secondary QK work adds latency and memory traffic. Prefill H2O is an approximation because it uses the trailing-query window. No custom head-cluster map is bundled for Qwen3-4B, so identity grouping may retain different positions than a clustered configuration.
git
## Install

Use CPython 3.12 and install `uv`, then run from the repository root:

```bash
uv python install 3.12
bash baselines/h2o/setup.sh
```

The script sets `VLLM_VERSION_OVERRIDE=0.1.dev0` and `VLLM_USE_PRECOMPILED=1`, then runs `uv sync --locked` against the root `pyproject.toml` and `uv.lock`. Torch 2.9.0 and torchvision 0.24.0 resolve from the CUDA 13.0 PyTorch index. Tangram's `.vllm_base_commit` selects precompiled native extensions; setup needs access to the pinned wheel and Python package indexes, but does not compile CUDA extensions locally. The wheel provides the native extensions for the supported source revision.

The NVIDIA driver must support the CUDA 13.0 runtime. Ragged paging requires an Ampere-or-newer GPU (SM80+); the verified NVIDIA L4 is SM89. The model weights must also be available to Hugging Face on first run.

## Commands

Run the focused scorer, config, and lazy-Ray checks:

```bash
uv run pytest -q \
  engines/tangram/tests/v1/attention/test_h2o_scorer.py \
  engines/tangram/tests/config/test_compression_config.py \
  engines/tangram/tests/test_ray_lazy_utils.py
```

Verify dense versus H2O output parity with a 16,384-token budget and no eviction:

```bash
uv run python baselines/h2o/parity.py
```

Run the L4 H2O eviction smoke:

```bash
uv run python baselines/h2o/smoke.py
```

Collect three warmed generation-latency samples per mode (the benchmark excludes model loading, initialization, compilation, and warmup):

```bash
uv run python baselines/h2o/benchmark.py --runs 3
```

## Verified Results

- The root environment resolved Torch `2.9.0+cu130`, torchvision `0.24.0+cu130`, and local editable vLLM. `bash baselines/h2o/setup.sh` completed with `uv sync --locked`.
- Focused scorer/config tests and the Ray lazy-import regression test: 24 passed.
- Dense and no-eviction H2O produced identical 96-token outputs; the H2O run reported no physical-block free calls.
- The H2O smoke generated 96 tokens on an NVIDIA L4 with `FLASH_ATTN`, an exact 8,192-token prompt, 95 decode score-update steps, 4 prefill eviction boundaries, 2 decode eviction boundaries, and a positive free-pool increase at each of 5 reclamation callbacks. Per-callback free-pool increases were `[9216, 9216, 9216, 144, 144]`. These are pool-state deltas for separate events, not additive unique GPU-memory savings.
- Two warmed generation measurements were collected for the initial timing check. Dense: `5.765s`, `5.753s` (mean `5.759s`, sample SD `0.009s`). H2O: `11.504s`, `11.487s` (mean `11.495s`, sample SD `0.013s`). This small diagnostic shows H2O overhead for this setup; it is not a statistical performance claim.
- Functional parity and eviction behavior were verified. LongBench accuracy and GPU energy consumption have not been measured; no energy improvement is claimed.