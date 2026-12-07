# Hugging Face H2O Reference

This small Transformers implementation checks H2O scoring and cache behavior independently of Tangram/vLLM. It keeps attention heavy hitters plus recent tokens and uses eager Qwen3 attention because it needs scores that FlashAttention does not expose.

The main files are `h2o_cache.py`, `run.py`, and `tests/test_h2o.py`.

## Setup and Run

From the repository root:

```bash
bash baselines/h2o/setup.sh

uv run --frozen --project baselines/h2o python baselines/h2o/hf_reference/run.py \
  --mode full \
  --sample-id 66fbab85bb02136c067c81dc \
  --max-input-tokens 12000 --max-new-tokens 256 \
  --out baselines/h2o/results/reference-full.jsonl
```

Use `--mode h2o` with `--hh-size` and `--recent-size` for H2O. Add `--zeus` for energy, or run `--profile` separately because profiling invalidates energy measurements.

## Tests

```bash
PYTHONPATH=baselines/h2o/hf_reference \
uv run --frozen --project baselines/h2o python -m unittest discover \
  -s baselines/h2o/hf_reference/tests -v
```