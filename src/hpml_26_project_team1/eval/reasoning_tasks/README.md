# [VaSE: Value-aware Stochastic KV Cache Eviction](https://arxiv.org/abs/2606.03928)

## Installation

```bash
conda create -yn vase python=3.11
conda activate vase
pip install -r requirements.txt
pip install flash-attn==2.8.3.post2 --no-build-isolation  # we've tested on 2.7.3 and 2.8.3; don't use 2.7.4
```

Run everything below from this directory. Energy measurement (`--zeus`) needs an NVIDIA GPU with NVML access.

## Eval Different Methods

`vase.py` runs VaSE and the other eviction methods on one GPU, with GPU energy from Zeus:

```bash
CUDA_VISIBLE_DEVICES=1 python vase.py --model Qwen/Qwen3-0.6B --tasks math,gpqa \
    --methods range_sink_sample_attn,cur_resample_gauss --budgets 1024,8192 --max_tokens 8192 --zeus
```

- All questions of each task are run (500 math, 198 GPQA); `--n_examples N` runs the first N.
- A budget equal to `--max_tokens` is the no-eviction control. VASE-ATTNV is `range_sink_sample_attn`, VASE-DKV is `cur_resample_gauss`; `dense` and the other modes are listed in `vase.py`.
- `--impl {baseline,nosync,cudagraph}` selects the decode loop (`impls.py`). The default, `cudagraph`, is the fastest; `baseline` is VaSE's own loop.
- Our full sweep uses budgets 512, 1024, 2048, 4096 and 8192 (the control) for VASE-ATTNV and VASE-DKV.
- A config takes about 6 h (math) or 4 h (GPQA) on one A100 with Qwen3-0.6B and the default `cudagraph` (3.5x longer with `baseline`). To use several GPUs, start one `vase.py` per GPU with `CUDA_VISIBLE_DEVICES`, each with its own `--methods` / `--budgets`.
- Compare energy between configs only with the GPU in mind: GPUs of one machine differ by ~6% for the same work (up to +20% on our GPU 0), and `config.json` records the GPU index. Keep the GPUs of one comparison identical, or run the same workload on each GPU to calibrate (`profiling/energy_decode.py`; Findings 8).
- Results: `results/{task}/{model}/max_tokens_{N}/n_{questions}/{impl}/{method}/`.

VaSE's original scripts (no energy measurement):

```bash
bash myscripts/{task_name}/eval_{method_name}.sh
```

Note: in the `.sh` files, you can change `num_gpus` for data parallelism. We support `Qwen/Qwen3-14B` and `zai-org/GLM-Z1-9B-0414`.

## Download LiveCodeBench

The following script downloads per-problem test cases. We tested on medium examples of LiveCodeBench-v6 (383 in total).

```bash
pip install "datasets<4"
python data/livecodebench/download_tests.py  # test data lands in data/livecodebench/livecodebench_tests
```

## Show Results

```bash
python aggregate_results.py results/{task_name}/{model_name}/max_tokens_{N}/n_{questions}
```

Prints one row per impl and config: accuracy, length and, with `--zeus`, GPU energy (J per token, J per question, J per correct answer, average power). A question is one batch of 8 rollouts (`J/batch`). `python plot.py --results <results folder>` draws accuracy and energy per correct answer against the eviction ratio (figures in `<results folder>/figures/`).

See [results.md](tables/results.md) for VaSE's main results and [tables/](tables/) for full results.

## Benchmark Throughput & Memory

Measure decode-phase throughput (tokens/s) and peak GPU memory for each KV-cache method on a single gpu:

```bash
bash benchmark/run_thpt.sh
```

This sweeps token budgets (2048/4096/6144) and output lengths (16384/32768) across different methods.

## Understand the Repo

- [repo_walkthrough.md](repo_walkthrough.md)
- [profiling/README.md](profiling/README.md): decode-loop profiles, equivalence checks and the `run_impl.sh` driver
- [Findings.md](Findings.md): measurement methods and results
- This repo is modified from: https://github.com/microsoft/SeerAttention/tree/main/eval/reasoning_tasks

