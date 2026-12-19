#!/usr/bin/env python3
"""GPU energy per decode step for several impls (impls.py) on identical work.

Same setup as profile_decode.py (one fixed question, 8 rollouts, EOS ignored, fixed seed), so
every impl runs the same steps. The impls run interleaved in one process on one GPU, in a
rotated order each repeat, so GPU temperature and clocks drift equally across impls:

  1. idle power: --idle_s seconds with no work (before and after);
  2. warmup: one full untimed generation per impl (CUDA init, kernel selection, graph capture);
  3. --repeats rounds: each impl once per round; a Zeus window covers decode steps
     [window_start, window_start + window_len) (the window contains window_len / 64 evictions).

Writes {out_root}/energy/{task}_{config}.json. Run from anywhere; one GPU (CUDA_VISIBLE_DEVICES):

    python profiling/energy_decode.py --task math --mode range_sink_sample_attn --budget 1024
"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

SEED = 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--impls", default="baseline,nosync,cudagraph")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B", help="HF model id")
    p.add_argument("--task", required=True, choices=["math", "gpqa"])
    p.add_argument("--mode", required=True, help="eviction mode, e.g. range_sink_sample_attn")
    p.add_argument("--budget", required=True, help="token budget, or 'control' for no eviction")
    p.add_argument("--question", type=int, default=0)
    p.add_argument("--window_start", type=int, default=1100)
    p.add_argument("--window_len", type=int, default=256)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--idle_s", type=float, default=15)
    p.add_argument("--out_root", default=HERE)
    return p.parse_args(argv)


def rotations(impls, repeats):
    """Impl order for each repeat: the list rotated by one more position each time."""
    return [impls[r % len(impls):] + impls[:r % len(impls)] for r in range(repeats)]


def summarize(reps, window_len):
    """Per-impl summary of repeats [{time_s, gpu_energy_j}, ...] over window_len decode steps."""
    def agg(values):
        return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0}
    return {
        "j_per_step": agg([r["gpu_energy_j"] / window_len for r in reps]),
        "ms_per_step": agg([r["time_s"] * 1000 / window_len for r in reps]),
        "avg_power_w": agg([r["gpu_energy_j"] / r["time_s"] for r in reps]),
    }


def main(argv=None):
    args = parse_args(argv)
    impls = args.impls.split(",")
    from energy_utils import EnergyMonitor
    from profile_decode import Setup
    end_step = args.window_start + args.window_len
    setup = Setup(args.task, args.mode, args.budget, args.question, max_new_tokens=end_step + 1, model=args.model)
    torch = setup.torch
    label = f"{args.mode}_{'control' if args.budget == 'control' else setup.budget}"
    monitor = EnergyMonitor(gpu_index=0)  # CUDA device 0 after CUDA_VISIBLE_DEVICES
    print(f"[energy {args.task} {label}] impls {impls}, window [{args.window_start}, {end_step})", flush=True)

    def idle_power():
        torch.cuda.synchronize()
        monitor.begin("idle")
        time.sleep(args.idle_s)
        m = monitor.end("idle")
        return m["gpu_energy_j"] / m["time_s"]

    def run(impl, measure):
        result = {}

        def hook(step, _rows):
            if measure and step == args.window_start:
                monitor.begin("window")
            elif measure and step == end_step:
                result.update(monitor.end("window"))

        torch.manual_seed(SEED)
        setup.generate(impl, end_step + 1, hook)
        torch.cuda.synchronize()
        return result

    idle_before = idle_power()
    for impl in impls:
        run(impl, measure=False)
    reps = {impl: [] for impl in impls}
    for order in rotations(impls, args.repeats):
        for impl in order:
            reps[impl].append(run(impl, measure=True))
    idle_after = idle_power()

    out = {
        "task": args.task, "config": label, "mode": args.mode, "budget": setup.budget,
        "question": args.question, "rollouts": setup.rollouts, "window": [args.window_start, end_step],
        "repeats": args.repeats, "idle_w": {"before": idle_before, "after": idle_after},
        "impls": {impl: {"reps": reps[impl], **summarize(reps[impl], args.window_len)} for impl in impls},
        "gpu": torch.cuda.get_device_name(0),
    }
    os.makedirs(os.path.join(args.out_root, "energy"), exist_ok=True)
    path = os.path.join(args.out_root, "energy", f"{args.task}_{label}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[energy {args.task} {label}] idle {idle_before:.1f}/{idle_after:.1f} W; " + "; ".join(
        f"{i}: {out['impls'][i]['j_per_step']['mean']:.3f} J/step, {out['impls'][i]['ms_per_step']['mean']:.1f} ms, "
        f"{out['impls'][i]['avg_power_w']['mean']:.0f} W" for i in impls) + f" -> {path}", flush=True)


if __name__ == "__main__":
    main()
