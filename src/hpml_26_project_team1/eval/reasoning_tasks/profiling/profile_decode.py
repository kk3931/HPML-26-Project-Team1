#!/usr/bin/env python3
"""Profile VaSE's generation loop for one impl (impls.py) on one fixed question.

One question expanded to the task's rollouts (8 for math / gpqa), sampled with a fixed seed,
through `batch_exist_generate` with the eviction cache, ignoring EOS: all rows generate
--max_new_tokens, so every impl does identical work in every window (rollouts of a question
finish at different lengths; with real stopping, impls that drop finished rows at different
steps would profile different batches). Writes to
profiling/{impl}/{task}_{config}/:

    summary.json     timing (CUDA events, unprofiled, mean +- sd over --repeats), trace metrics
    start.json.gz    Perfetto trace: tokenize, prefill, first --start_steps decode steps
    steady.json.gz   Perfetto trace: --window_len decode steps from --window_start (cache past the
                     budget, so the window contains eviction steps)
    sync_sources.txt where host synchronizations come from (Python stacks), from a short extra
                     trace with stacks; stack recording slows the CPU, so it is not used for timing

Open traces at https://ui.perfetto.dev ("Open trace file"; processed locally in the browser).
Run from anywhere; one GPU (use CUDA_VISIBLE_DEVICES):

    python profiling/profile_decode.py --impl baseline --task math --mode range_sink_sample_attn --budget 1024
    python profiling/profile_decode.py --impl baseline --task math --mode cur_resample_gauss --budget control

--budget control is the no-eviction control: budget above the longest possible sequence.
"""
import argparse
import bisect
import gzip
import json
import math
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS_DIR = os.path.dirname(HERE)
sys.path.insert(0, HARNESS_DIR)

MODEL = "Qwen/Qwen3-0.6B"  # default; --model selects another
SEED = 0
RESIDUAL = 64
SYNC_RUNTIME = {"cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize"}
LAUNCH_RUNTIME = {"cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx",
                  "cudaGraphLaunch"}  # one graph launch replays a whole captured forward
GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--impl", required=True)
    p.add_argument("--model", default=MODEL, help="HF model id")
    p.add_argument("--task", required=True, choices=["math", "gpqa"])
    p.add_argument("--mode", required=True, help="eviction mode, e.g. range_sink_sample_attn, cur_resample_gauss")
    p.add_argument("--budget", required=True, help="token budget, or 'control' for no eviction")
    p.add_argument("--question", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=1536)
    p.add_argument("--rollouts", type=int, default=None, help="rollouts per question (default: the task's 8)")
    p.add_argument("--window_start", type=int, default=1100, help="first decode step of the steady trace")
    p.add_argument("--window_len", type=int, default=64, help="decode steps in the steady trace")
    p.add_argument("--start_steps", type=int, default=16, help="decode steps in the start trace")
    p.add_argument("--repeats", type=int, default=3, help="unprofiled timing runs")
    p.add_argument("--out_root", default=HERE)
    return p.parse_args(argv)


# ---------------------------------------------------------------- setup

def build_prompt(tokenizer, task, question_idx):
    """The prompt exactly as eval_hf.py builds it (qwen-instruct, surround_with_messages)."""
    from Utils.data_loader import load_data
    from Utils.parser import parse_question
    from eval_hf import get_conversation_prompt_by_messages, get_three_prompt
    example = load_data(task, "test", "./data")[question_idx]
    _, _, question_format = get_three_prompt("qwen-instruct", task)
    prompt = question_format.format(question=parse_question(example, task))
    if task in ["aime24", "aime25", "aime26", "hmmt", "math", "olympiadbench"]:
        prompt += "\nPlease reason step by step, and put your final answer within \\boxed{}."
    return get_conversation_prompt_by_messages(tokenizer=tokenizer, messages=[{"role": "user", "content": prompt}])


def cache_config(mode, budget):
    from vase import USES_N_LARGE, USES_SMOOTH
    return {
        "token_budget": budget, "residual_length": RESIDUAL, "eviction_mode": mode, "rkv_lambda": None,
        "smooth": mode in USES_SMOOTH, "n_large": budget // 4 if mode in USES_N_LARGE else -1,
        "temperature": 1.0, "verbose": False,
    }


class Setup:
    """Model, prompt, and generation call shared by profiling and the equivalence check."""

    def __init__(self, task, mode, budget, question=0, max_new_tokens=1536, model=MODEL, rollouts=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from modified.transformers.modify_forward import wrap_evict_attn_forward
        from parallel_run_hf import choose_task_config
        os.chdir(HARNESS_DIR)  # prompts/ and data/ are relative to the harness
        self.torch = torch
        self.task, self.mode, self.max_new_tokens = task, mode, max_new_tokens
        self.rollouts = rollouts or choose_task_config(model_size=None)[task]["bs"]
        self.model_name = model
        wrap_evict_attn_forward(model)
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="flash_attention_2").eval()
        enc = build_prompt(self.tokenizer, task, question)
        self.prompt_len = enc["input_ids"].shape[1]
        if budget == "control":  # above prompt + generation, multiple of the residual
            budget = math.ceil((self.prompt_len + max_new_tokens + 1) / RESIDUAL) * RESIDUAL
        self.budget = int(budget)
        self.question = question
        self.enc = enc

    def inputs(self):
        enc = self.enc.to("cuda:0")
        return enc["input_ids"].expand(self.rollouts, -1), enc["attention_mask"].expand(self.rollouts, -1)

    def generate(self, impl, new_tokens, hook=None, ignore_eos=True):
        from generation_utils import batch_exist_generate
        from impls import impl_options
        ids, mask = self.inputs()
        return batch_exist_generate(
            self.model, input_ids=ids, attention_mask=mask, max_length=self.prompt_len + new_tokens,
            do_sample=True, cache_implementation="evict", cache_config=cache_config(self.mode, self.budget),
            ignore_eos=ignore_eos, step_hook=hook, **impl_options(impl))


# ---------------------------------------------------------------- timing (unprofiled)

def timed_run(setup, impl, window_start, window_len):
    """One seeded generation; CUDA events at the start of every step (0 = prefill).
    Event elapsed times are GPU-timeline durations, so they stay correct when the CPU runs
    ahead of the GPU (no per-step synchronization)."""
    torch = setup.torch
    events, rows = [], []

    def hook(_step, n_rows):
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        events.append(ev)
        rows.append(n_rows)

    torch.manual_seed(SEED)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    setup.generate(impl, setup.max_new_tokens, hook)
    end = torch.cuda.Event(enable_timing=True)
    end.record()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    events.append(end)
    n_fwd = len(rows)
    if n_fwd < window_start + window_len + 1:
        raise SystemExit(f"generation ended after {n_fwd} steps; window needs {window_start + window_len + 1}")
    decode_rows = sum(rows[1:])
    return {
        "window_ms_per_step": events[window_start].elapsed_time(events[window_start + window_len]) / window_len,
        "decode_ms_per_step": events[1].elapsed_time(events[n_fwd]) / (n_fwd - 1),
        "prefill_ms": events[0].elapsed_time(events[1]),
        "decode_tokens_per_s": decode_rows / (events[1].elapsed_time(events[n_fwd]) / 1000),
        "wall_s": wall,
        "decode_steps": n_fwd - 1,
        "window_rows": [min(rows[window_start:window_start + window_len]), max(rows[window_start:window_start + window_len])],
    }


# ---------------------------------------------------------------- traces

def profiler(with_stack=False):
    from torch.profiler import ProfilerActivity, profile
    # no shapes / stacks for timing traces: both add CPU overhead, which is what we measure
    return profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                   record_shapes=False, with_stack=with_stack)


def save_trace(prof, path):
    tmp = path[:-3]
    prof.export_chrome_trace(tmp)
    with open(tmp, "rb") as f_in, gzip.open(path, "wb") as f_out:
        f_out.write(f_in.read())
    os.remove(tmp)


def trace_window(setup, impl, first, n, path=None, with_stack=False):
    """Profile decode steps [first, first + n): the profiler starts in the step hook of
    step first - 1 (so its start-up cost lands outside the measured steps) and stops at step
    first + n; generation stops right after."""
    from torch.profiler import record_function
    torch = setup.torch
    prof = profiler(with_stack)
    state = {"i": 0}

    def hook(_step, _rows):
        if state["i"] == first - 1:
            prof.start()
        elif state["i"] == first + n:
            prof.stop()
        # marker inside step i's span: steps cut by the profiler start / stop are recorded
        # too, so analyze() selects steps by this index, not by position
        with record_function(f"step_index_{state['i']}"):
            pass
        state["i"] += 1

    torch.manual_seed(SEED)
    setup.generate(impl, first + n + 1, hook)
    torch.cuda.synchronize()
    if path:
        save_trace(prof, path)
    return prof


def trace_start(setup, impl, n_steps, path):
    """Tokenization (chat template + tokenizer), prefill, and the first n_steps decode steps."""
    from torch.profiler import record_function
    torch = setup.torch
    torch.manual_seed(SEED)
    with profiler() as prof:
        with record_function("tokenize"):
            setup.enc = build_prompt(setup.tokenizer, setup.task, setup.question)
            setup.inputs()
        setup.generate(impl, n_steps + 1)
        torch.cuda.synchronize()
    save_trace(prof, path)


def analyze(trace_path, span_name="decode_step", expected=None, steps=None):
    """Per-step metrics from a trace: CPU spans named span_name, with every GPU activity
    attributed to the span whose CPU-side launch it belongs to (correlation ids).
    steps: (first, end) keeps only spans containing a step_index_{i} marker with first <= i < end."""
    with gzip.open(trace_path, "rt") as f:
        ev = json.load(f)["traceEvents"]
    spans = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev
                   if e.get("cat") == "user_annotation" and e.get("name") == span_name and e.get("ph") == "X")
    if steps is not None:
        marks = [e["ts"] for e in ev if e.get("cat") == "user_annotation"
                 and e.get("name", "").startswith("step_index_")
                 and steps[0] <= int(e["name"].rsplit("_", 1)[1]) < steps[1]]
        spans = [(s, e) for s, e in spans if any(s <= m <= e for m in marks)]
    if expected is not None and len(spans) != expected:
        raise RuntimeError(f"{trace_path}: {len(spans)} '{span_name}' spans, expected {expected}")
    starts = [s for s, _ in spans]

    def span_of(ts):
        i = bisect.bisect_right(starts, ts) - 1
        return i if i >= 0 and ts <= spans[i][1] else None

    runtime = [e for e in ev if e.get("cat") in ("cuda_runtime", "cuda_driver") and e.get("ph") == "X"]
    launch_ts = {e["args"]["correlation"]: e["ts"] for e in runtime if "correlation" in e.get("args", {})}
    launch_span = {c: span_of(ts) for c, ts in launch_ts.items()}
    gpu = [e for e in ev if e.get("cat") in GPU_CATS and e.get("ph") == "X"
           and launch_span.get(e.get("args", {}).get("correlation")) is not None]

    def union(intervals):
        total, cur_s, cur_e = 0.0, None, None
        for s, e in sorted(intervals):
            if cur_e is None or s > cur_e:
                total += (cur_e - cur_s) if cur_e is not None else 0.0
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        return total + ((cur_e - cur_s) if cur_e is not None else 0.0)

    n = len(spans)
    in_spans = [e for e in runtime if span_of(e["ts"]) is not None]
    by_kernel = {}
    for e in gpu:
        by_kernel[e["name"][:70]] = by_kernel.get(e["name"][:70], 0.0) + e["dur"]
    busy = union((e["ts"], e["ts"] + e["dur"]) for e in gpu)
    evict = [e for e in ev if e.get("cat") == "user_annotation" and e.get("name") == "evict" and span_of(e["ts"]) is not None]
    evict_spans = sorted((e["ts"], e["ts"] + e["dur"]) for e in evict)
    evict_starts = [s for s, _ in evict_spans]

    def in_evict(ts):
        i = bisect.bisect_right(evict_starts, ts) - 1
        return i >= 0 and ts <= evict_spans[i][1]

    evict_gpu = union((g["ts"], g["ts"] + g["dur"]) for g in gpu if in_evict(launch_ts[g["args"]["correlation"]]))
    sub = {}
    for name in ("forward", "sample", "batch_shrink"):
        d = [e["dur"] for e in ev if e.get("cat") == "user_annotation" and e.get("name") == name and span_of(e["ts"]) is not None]
        sub[f"{name}_cpu_ms_per_step"] = sum(d) / n / 1000 if n else None
    return {
        "steps": n,
        "gpu_busy_ms_per_step": busy / n / 1000,
        "cpu_ms_per_step_profiled": sum(e - s for s, e in spans) / n / 1000,
        "kernel_launches_per_step": sum(e["name"] in LAUNCH_RUNTIME for e in in_spans) / n,
        "syncs_per_step": sum(e["name"] in SYNC_RUNTIME for e in in_spans) / n,
        "item_calls_per_step": sum(1 for e in ev if e.get("name") == "aten::_local_scalar_dense"
                                   and e.get("cat") == "cpu_op" and span_of(e["ts"]) is not None) / n,
        "dtoh_copies_per_step": sum("DtoH" in e["name"] for e in gpu if e["cat"] == "gpu_memcpy") / n,
        "evictions": len(evict),
        "evict_gpu_ms_total": evict_gpu / 1000,
        "evict_cpu_ms_total": sum(e["dur"] for e in evict) / 1000,
        **sub,
        "top_kernels_gpu_share": {k: round(v / busy, 4) for k, v in sorted(by_kernel.items(), key=lambda x: -x[1])[:8]},
    }


def sync_sources(prof, path, steps):
    """Where synchronizing ops come from. With stacks on, the trace has a python_function event
    per frame; each sync op is attributed to the innermost enclosing frames from this harness or
    transformers (same thread, time containment). Counts are per decode step."""
    import collections
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tmp = os.path.join(d, "stack.json")
        prof.export_chrome_trace(tmp)
        ev = json.load(open(tmp))["traceEvents"]
    frames = collections.defaultdict(list)  # tid -> python frames from our code / transformers
    for e in ev:
        if e.get("cat") == "python_function" and e.get("ph") == "X" and (
                "reasoning_tasks" in e["name"] or "transformers/" in e["name"]):
            frames[e["tid"]].append((e["ts"], e["ts"] + e["dur"], e["name"]))
    targets = {"aten::_local_scalar_dense": ".item() / int() / bool() on a GPU tensor",
               "aten::is_nonzero": "truth value of a GPU tensor (if t: ...)",
               "aten::nonzero": "torch.nonzero (output size depends on data)"}
    counts = collections.Counter()
    for e in ev:
        if e.get("ph") == "X" and e.get("name") in targets and e.get("cat") == "cpu_op":
            enclosing = sorted((f for f in frames[e["tid"]] if f[0] <= e["ts"] <= f[1]), key=lambda f: f[1] - f[0])
            site = " <- ".join(f[2].split("reasoning_tasks/")[-1].split("site-packages/")[-1] for f in enclosing[:3])
            counts[(e["name"], site or "(no frame from harness / transformers)")] += 1
    syncs = sum(1 for e in ev if e.get("name") in SYNC_RUNTIME)
    lines = [f"Synchronizing ops per decode step ({steps} traced steps, {syncs / steps:.1f} "
             f"cudaStreamSynchronize-type calls per step). Python frames innermost first.", ""]
    for (name, site), n in counts.most_common():
        lines.append(f"{n / steps:6.2f}  {name}  [{targets[name]}]\n        {site}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- main

def main(argv=None):
    args = parse_args(argv)
    from impls import IMPLS
    if args.impl not in IMPLS:
        raise SystemExit(f"unknown impl {args.impl!r}; choose from {IMPLS}")
    setup = Setup(args.task, args.mode, args.budget, args.question, args.max_new_tokens, args.model, args.rollouts)
    torch = setup.torch
    label = f"{args.mode}_{'control' if args.budget == 'control' else setup.budget}"
    out = os.path.join(args.out_root, args.impl, f"{args.task}_{label}")
    os.makedirs(out, exist_ok=True)
    print(f"[{args.impl} {args.task} {label}] prompt {setup.prompt_len} tokens x {setup.rollouts} rollouts, budget {setup.budget}")

    timed_run(setup, args.impl, args.window_start, args.window_len)  # warmup: CUDA init, kernel selection
    torch.cuda.reset_peak_memory_stats()
    runs = [timed_run(setup, args.impl, args.window_start, args.window_len) for _ in range(args.repeats)]
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    trace_start(setup, args.impl, args.start_steps, os.path.join(out, "start.json.gz"))
    trace_window(setup, args.impl, args.window_start, args.window_len, os.path.join(out, "steady.json.gz"))
    stack_prof = trace_window(setup, args.impl, args.window_start, 8, with_stack=True)
    sync_sources(stack_prof, os.path.join(out, "sync_sources.txt"), steps=8)

    steady = analyze(os.path.join(out, "steady.json.gz"), expected=args.window_len,
                     steps=(args.window_start, args.window_start + args.window_len))
    start = analyze(os.path.join(out, "start.json.gz"), expected=args.start_steps)
    prefill = analyze(os.path.join(out, "start.json.gz"), span_name="prefill", expected=1)
    tokenize = analyze(os.path.join(out, "start.json.gz"), span_name="tokenize", expected=1)

    def agg(key):
        vals = [r[key] for r in runs]
        return {"mean": statistics.mean(vals), "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0}

    window_ms = agg("window_ms_per_step")["mean"]
    summary = {
        "impl": args.impl, "model": args.model, "task": args.task, "config": label, "mode": args.mode, "budget": setup.budget,
        "question": args.question, "prompt_tokens": setup.prompt_len, "rollouts": setup.rollouts,
        "max_new_tokens": args.max_new_tokens, "window": [args.window_start, args.window_start + args.window_len],
        "seed": SEED,
        "timing": {k: agg(k) for k in ("window_ms_per_step", "decode_ms_per_step", "prefill_ms",
                                       "decode_tokens_per_s", "wall_s")},
        "decode_steps": runs[0]["decode_steps"], "window_rows": runs[0]["window_rows"],
        "peak_memory_gb": peak_gb,
        "steady": {**steady, "gpu_busy_fraction": steady["gpu_busy_ms_per_step"] / window_ms},
        "start": {"tokenize_cpu_ms": tokenize["cpu_ms_per_step_profiled"],
                  "prefill_cpu_ms": prefill["cpu_ms_per_step_profiled"],
                  "prefill_gpu_ms": prefill["gpu_busy_ms_per_step"],
                  "first_steps_gpu_busy_ms_per_step": start["gpu_busy_ms_per_step"],
                  "first_steps_cpu_ms_per_step_profiled": start["cpu_ms_per_step_profiled"]},
        "gpu": torch.cuda.get_device_name(0),
        "versions": {"torch": torch.__version__, "transformers": __import__("transformers").__version__},
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    t = summary["timing"]["window_ms_per_step"]
    print(f"[{args.impl} {args.task} {label}] window {t['mean']:.2f} +- {t['sd']:.2f} ms/step, "
          f"GPU busy {steady['gpu_busy_ms_per_step']:.2f} ms ({summary['steady']['gpu_busy_fraction']:.0%}), "
          f"launches {steady['kernel_launches_per_step']:.0f}, syncs {steady['syncs_per_step']:.1f}, "
          f"evictions {steady['evictions']} -> {out}")


if __name__ == "__main__":
    main()
