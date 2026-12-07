# H2O Tangram Setup

Tangram is the pinned vLLM/Triton source used for H2O. Public vLLM does not include the query capture, slot scoring, ragged compaction, and block reclamation paths, so the H2O code lives in a separate generated checkout.

From the repository root:

```bash
bash baselines/h2o/setup.sh
```

This creates `baselines/h2o/.venv`, checks out `baselines/h2o/.engine/tangram`, applies the checked-in patch, and syncs the isolated lock. It is safe to rerun. Modified generated checkouts are rejected rather than overwritten.

Pinned revisions:

- Tangram: `f431521249bcdbe0c0d682744a932563ddd0b1db`
- Native vLLM extension base: `6fb0215eee44cf5e4b28f57e6739ef4a51945127`

The first revision provides the Python/Triton source. The second provides compatible compiled extensions.

## H2O Changes

The patch changes 17 upstream files. The flow is configuration and scheduling, query capture, slot-score updates, keep selection, KV compaction, then release of unused ragged blocks. The scorer is in `vllm/v1/attention/compression/h2o.py` in the generated checkout.

H2O uses FP32 QK scoring with GQA grouping. `--h2o-observation-window 32` scores trailing prompt queries; `0` scores all prefill queries. Query batching limits temporary logits size, not query coverage. Full prefill and decode capture must cover every live cache slot. Missing or overlapping ranges fail before score mutation.

## Updating the Patch

Follow `baselines/h2o/patches/README.md` when editing the generated checkout. Regenerate the patch and checksum together, then run:

```bash
bash baselines/h2o/setup.sh
bash baselines/h2o/tests/test_bootstrap_tangram.sh
```

Do not leave hand-edited files in `.engine/tangram` outside the checked-in patch.

## Limits and Tests

Current H2O support is single-GPU, FlashAttention, ragged `page_group_size=4`, and uniform adjacent-head grouping. The environment expects Python 3.12, PyTorch 2.9, CUDA 13, and Ampere or newer NVIDIA GPUs.

CPU checks:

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

See `EVALUATION.md` for benchmark and profiling commands.