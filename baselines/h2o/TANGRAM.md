# Tangram H2O Architecture and Setup

## Isolation

H2O uses a dedicated environment under `baselines/h2o`; it does not replace the repository's root Python, PyTorch, vLLM, or `uv.lock` configuration. The bootstrap produces `baselines/h2o/.engine/tangram` from pinned Tangram source and applies the checked-in H2O patch without vendoring the upstream tree.

One L4 setup command from the repository root:

```bash
bash baselines/h2o/setup.sh
```

The command installs CPython 3.12, verifies and patches Tangram, and synchronizes the isolated lock with `VLLM_USE_PRECOMPILED=1`. It requires CUDA 13-compatible Linux/NVIDIA packages and network access to Git, PyPI, the CUDA 13 PyTorch index, Hugging Face, and the precompiled vLLM wheel. Re-running it is idempotent; it refuses to overwrite tracked local changes in the generated engine.

## Provenance

- Tangram source: `f431521249bcdbe0c0d682744a932563ddd0b1db`
- Native vLLM extension base: `6fb0215eee44cf5e4b28f57e6739ef4a51945127`
- H2O patch provenance and file scope: `baselines/h2o/patches/README.md`

The vLLM revision supplies compatible compiled extensions. The Tangram revision is the Python/Triton source baseline. They are intentionally different revisions.

## Engine Path

The patch changes 17 upstream files. The principal flow is:

1. `vllm/config/cache.py`, `compression.py`, and `engine/arg_utils.py` validate fixed-budget H2O, `page_group_size=4`, uniform grouping, the observation window, query batch size, and decode eviction interval.
2. `vllm/v1/core/sched/scheduler.py` closes prefill compression chunks and marks decode eviction boundaries every 32 generated tokens by default.
3. `ragged_forward.py` invokes the query-key scorer before FlashAttention writes the new K/V entries.
4. `compression/compressor.py` captures post-RoPE queries per request and compressed layer. `slot_scores.py` materializes live keys after the forward pass and updates persistent per-slot scores.
5. `compression/h2o.py` performs batched FP32 QK softmax with causal masking and Qwen-style GQA grouping. Each query head is normalized independently, then query-head probabilities are averaged within their KV-head group and summed across observed queries.
6. Budget geometry excludes the sink and protected recent tail from ranking. `executor.py` and `eviction_writeback.py` gather surviving K/V positions and move score entries using the same position matrix.
7. The worker compacts the ragged block table and returns released blocks to vLLM's pool.

## Observation Modes

`observation_window=32` is the default approximation: only the trailing prompt queries in a compression interval contribute to H2O scores. `observation_window=0` keeps and scores every prefill query. Query batching limits transient QK logits to the configured row batch; it does not enable query dropping.

The Phase 1 invariant tracks a per-request `[layer, group]` covered cache-slot endpoint. Pending queries must form a contiguous range from that endpoint to the live cache length. Earlier accumulated sub-chunks no longer remain pending because their endpoint is already advanced. After compaction, the endpoint is reset to the kept length. Full prefill and all decode observations require complete coverage; sampled prefill remains exempt. Missing, duplicated, overlapping, phase-mismatched, or overlong captures fail before score mutation.

## Supported Runtime

- One NVIDIA GPU; tensor, pipeline, and data parallel sizes of 1.
- FlashAttention and `page_group_size=4`.
- Uniform H2O budget scope with identity/adjacent-head grouping.
- Python 3.12, PyTorch 2.9, torchvision 0.24, CUDA 13.
- Ampere-or-newer GPU; the historical smoke result used an L4.

## CPU Validation

These commands require no GPU inference:

```bash
uv run --project baselines/h2o pytest -q \
  --confcutdir=baselines/h2o/.engine/tangram/tests/v1/attention \
  baselines/h2o/.engine/tangram/tests/v1/attention/test_h2o_scorer.py \
  baselines/h2o/.engine/tangram/tests/v1/attention/test_slot_scores.py

uv run --project baselines/h2o pytest -q \
  --confcutdir=baselines/h2o/.engine/tangram/tests/config \
  baselines/h2o/.engine/tangram/tests/config/test_compression_config.py -k h2o

PYTHONPATH=baselines/h2o/hf_reference \
uv run --project baselines/h2o python -m unittest discover \
  -s baselines/h2o/hf_reference/tests -v
```

CPU tests cover causal GQA scoring, full prefill, split sub-chunks, missing-layer failure, score/KV compaction, post-compaction prefill/decode continuation, query-batch equivalence, exact ties, and adjacent slot-score/config behavior.

## Preserved GPU and Benchmark Tools

The Phase 3 evaluation harness is preserved in `longbench.py`, `planted.py`, `parity.py`, `smoke.py`, `benchmark.py`, `wandb_import.py`, and the Hugging Face reference runner. Representative prior JSONL artifacts remain under `results/` and `hf_reference/results/`; they are historical inputs, not results from this packaging change.

```bash
uv run --project baselines/h2o python baselines/h2o/parity.py
uv run --project baselines/h2o python baselines/h2o/smoke.py
uv run --project baselines/h2o python baselines/h2o/benchmark.py --runs 3
uv run --project baselines/h2o python baselines/h2o/longbench.py --help
uv run --project baselines/h2o python baselines/h2o/planted.py --help
```

GPU-only verification still includes actual FlashAttention callback coverage, mixed scheduled slices, ragged block materialization, Triton KV/score compaction, physical reclamation, OOM/transient-memory behavior, and decode eviction after repeated compaction. Phase 2 does not run inference or make a GPU compatibility claim.