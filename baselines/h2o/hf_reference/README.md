# H2O Baseline

H2O (Heavy-Hitter Oracle) is a KV cache eviction method that keeps tokens with high accumulated attention scores along with the most recent tokens. This baseline tests how H2O affects memory, speed, energy consumption, and answer accuracy during LLM inference.

We use Qwen3-4B, Hugging Face Transformers, LongBench v2, and Zeus on an NVIDIA L4 GPU. The implementation is based on the [original H2O paper and code](https://github.com/FMInference/H2O), adapted for modern Qwen3 models.

## Project Structure

```text
baselines/h2o/hf_reference/
├── h2o_cache.py       # H2O eviction and inference
├── run.py             # Benchmark runner
├── tests/
│   └── test_h2o.py    # Correctness tests
├── results/            # JSONL results and profiler traces
└── README.md
```

`h2o_cache.py` tracks attention scores, selects heavy hitters and recent tokens, and removes the other KV entries. `run.py` loads the model and dataset, runs inference, and records measurements.

Both full-cache and H2O modes use the same Qwen3 attention implementation. We currently use eager attention because H2O needs attention scores that standard FlashAttention does not expose.

## Running

From the repository root, create the isolated H2O environment:

```bash
bash baselines/h2o/setup.sh
```

Run the full-cache baseline:

```bash
uv run --project baselines/h2o python baselines/h2o/hf_reference/run.py \
  --mode full \
  --sample-id 66fbab85bb02136c067c81dc \
  --max-input-tokens 12000 --max-new-tokens 256 \
  --zeus \
  --out baselines/h2o/results/full.jsonl
```

Run H2O on the same sample with a 5,120-token KV cache budget:

```bash
uv run --project baselines/h2o python baselines/h2o/hf_reference/run.py \
  --mode h2o \
  --sample-id 66fbab85bb02136c067c81dc \
  --max-input-tokens 12000 --max-new-tokens 256 \
  --hh-size 4096 --recent-size 1024 \
  --zeus \
  --out baselines/h2o/results/h2o.jsonl
```

Run the tests:

```bash
PYTHONPATH=baselines/h2o/hf_reference \
uv run --project baselines/h2o python -m unittest discover \
  -s baselines/h2o/hf_reference/tests -v
```

## Options

The runner supports these flags:

- `--mode`: `full` or `h2o`.
- `--model`: Hugging Face model name (default Qwen3-4B).
- `--sample-id`: Run a specific LongBench v2 question.
- `--limit`: Number of dataset examples to run.
- `--length`: Filter for short, medium, or long examples.
- `--max-input-tokens`: Maximum input context length.
- `--max-new-tokens`: Maximum generated tokens.
- `--hh-size`: Number of heavy-hitter tokens retained per KV head.
- `--recent-size`: Number of recent tokens retained per KV head.
- `--prefill-chunk-size`: Number of prompt tokens processed per chunk (default 64).
- `--zeus`: Enable GPU energy measurement.
- `--profile`: Save a PyTorch CPU/CUDA trace. Run separately from Zeus.
- `--out`: Path to the output JSONL file.

`--model-revision` and `--dataset-revision` can also select specific model and dataset versions.

## Results Format

Results are saved under `baselines/h2o/results/` as JSONL files, with one record per question and a final summary record.

Each question records the prediction, correct answer, input/output tokens, latency, prefill/decode timing, GPU energy, throughput, peak GPU memory, KV cache size, and eviction count.

The summary contains accuracy, total energy, and joules per correct answer. Energy fields are empty when Zeus is disabled. Truncated inputs and responses that hit the output limit are marked.

## Results So Far

We ran one untruncated LongBench v2 question with an 11,462-token input and a maximum of 256 output tokens on the L4.

| Metric | Full cache | H2O |
|---|---:|---:|
| Answer | C (correct) | B (incorrect) |
| Time | 55.20 s | 43.86 s |
| GPU energy | 3,957.56 J | 3,138.54 J |
| Peak GPU memory | 10.27 GB | 9.10 GB |
| Final KV cache | 1.73 GB | 0.75 GB |
| Output tokens | 256 | 256 |

H2O used about 21% less energy and 56% less KV cache memory, but changed the correct answer into an incorrect one. Both runs reached the 256-token output limit. We need more questions and different cache budgets before drawing conclusions.

Earlier, we tried the original H2O implementation with OpenLLaMA, but it required older dependencies and supported only short contexts. We replaced it with the current Qwen3 implementation in the shared project environment. The H2O eviction policy remains the same, with adjustments for Qwen3's grouped-query attention and chunked prefill.

The CPU correctness tests pass, Zeus measurements work, and a short PyTorch profiling test successfully produced a trace.

## Next Steps

Evaluate H2O across more LongBench v2 questions and KV cache budgets to understand the trade-off between energy savings and answer accuracy. These results will help identify where aggressive eviction stops being beneficial and whether recovering evicted context can improve overall energy efficiency.