#!/usr/bin/env python3
"""Sweep dense vs. KV-cache eviction methods over tasks and token budgets for one model.

Each (task, method, budget) runs VaSE's pipeline once: parallel_run_hf.py -> eval_hf.py per
GPU -> summary_results.py. Results land in

    {output_root}/{task}/{model_name}/max_tokens_{N}/n_{questions}/{impl}/{method}/{task}_bs{bs}_{config}/
        config.json            parameters + provenance (git commit, GPU, time)
        run_{k}/               per-rollout completions and other_info (lens, times, energy)
        overall_summary.txt    human-readable summary (parsed by aggregate_results.py)
        metrics.json           same metrics, machine-readable
        per_question.jsonl     per question: energy, and correctness/length per rollout
        total_is_correct_arr.npy

Summarize with: python aggregate_results.py {output_root}/{task}/{model_name}/max_tokens_{N}/n_{questions}
(one table with a row per impl and config; impls are defined in impls.py)

max_tokens and the number of questions are part of the path because the config dir name does not
encode them: sweeps that differ in either never share (or resume into) the same directories.

Example (small test):
    python vase.py --model Qwen/Qwen3-0.6B --tasks math --budgets 512,1024 --n_examples 4 --zeus

Energy is measured only with --zeus; without it, energy fields in the outputs are N/A / null.
"""
import argparse
import os
import shlex
import subprocess
import sys

HARNESS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HARNESS_DIR)
from parallel_run_hf import choose_task_config  # noqa: E402
from impls import IMPLS  # noqa: E402

# VaSE's per-task budgets (myscripts/{task}/eval_*.sh), used when --budgets is not given.
VASE_BUDGETS = {"math": 1024, "gpqa": 2048, "livecodebench": 2048, "aime25": 4096, "aime26": 4096, "hmmt": 4096,
                # tasks shared with scissorhands-kv (scripts/export_tasks.py); not in VaSE's scripts
                "gsm8k": 1024, "longbench_v2": 2048, "planted": 2048}

# Eviction modes (modified/transformers/cache_utils.py) and the VaSE settings each one uses.
# Paper names (repo_walkthrough.md, tables/results.md): range_sink_sample_attn = VASE-ATTNV,
# cur_resample_gauss = VASE-DKV (fixed/resampled order in the walkthrough; not stated
# explicitly), cur_fixed_gauss = CurDKV, attn_rkv = R-KV, attn = SnapKV.
EVICTION_MODES = ("range_sink_sample_attn", "attn", "attn_rkv", "cur_fixed_gauss", "cur_resample_gauss")
USES_N_LARGE = ("range_sink_sample_attn",)            # keeps the n_large largest-value tokens
USES_SMOOTH = ("range_sink_sample_attn", "attn", "attn_rkv")  # attention-score smoothing
USES_RKV_LAMBDA = ("attn_rkv",)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="HF model id, e.g. Qwen/Qwen3-0.6B")
    p.add_argument("--tasks", default="math", help=f"comma list from {sorted(VASE_BUDGETS)}")
    p.add_argument("--methods", default="dense,range_sink_sample_attn,cur_resample_gauss",
                   help=f"comma list: dense and/or {', '.join(EVICTION_MODES)}")
    p.add_argument("--budgets", default=None,
                   help="comma list of token budgets for eviction methods; default: VaSE's per-task budget")
    p.add_argument("--n_large", type=int, default=None, help="default: budget // 4 (VaSE)")
    p.add_argument("--rkv_lambda", type=float, default=0.5)
    p.add_argument("--residual_length", type=int, default=64)
    p.add_argument("--max_tokens", type=int, default=32768)
    p.add_argument("--n_examples", type=int, default=None, help="first n questions per task; default: all")
    p.add_argument("--rollouts", type=int, default=None,
                   help="answers per question, decoded as one batch (default: the task's, 8-16 on reasoning tasks)")
    p.add_argument("--greedy", action="store_true", help="greedy decoding instead of sampling")
    p.add_argument("--zeus", action="store_true", help="measure GPU energy per batch (needs Zeus + NVML)")
    p.add_argument("--impl", default="cudagraph", choices=IMPLS,
                   help="decode-loop optimization level (impls.py); baseline is VaSE's loop; part of the results path")
    p.add_argument("--output_root", default=os.path.join(HARNESS_DIR, "results"))
    p.add_argument("--dry_run", action="store_true", help="print commands without running them")
    return p.parse_args(argv)


def split(s):
    return [x.strip() for x in s.split(",") if x.strip()]


def eviction_params(mode, budget, args):
    """parallel_run_hf.py flags for one eviction config; raises ValueError if invalid."""
    if budget > args.max_tokens:
        raise ValueError(f"budget {budget} > max_tokens {args.max_tokens}; use budget = max_tokens "
                         f"for a no-eviction control on the same code path")
    if budget <= args.residual_length or budget % args.residual_length:
        raise ValueError(f"budget {budget} must be a multiple of residual_length {args.residual_length} and larger")
    flags = ["--sparsity_method", "eviction", "--eviction_mode", mode, "--token_budget", str(budget),
             "--residual_length", str(args.residual_length)]
    if mode in USES_N_LARGE:
        n_large = args.n_large if args.n_large is not None else budget // 4
        if not 0 < n_large < budget - args.residual_length:
            raise ValueError(f"n_large {n_large} must be in (0, budget - residual_length) for budget {budget}")
        flags += ["--n_large", str(n_large)]
    if mode in USES_SMOOTH:
        flags.append("--smooth")
    if mode in USES_RKV_LAMBDA:
        flags += ["--rkv_lambda", str(args.rkv_lambda)]
    return flags


def build_commands(args):
    """One parallel_run_hf.py command per (task, method, budget); dense has no budget."""
    model_name = os.path.basename(args.model.rstrip("/"))
    output_root = os.path.abspath(args.output_root)
    commands = []
    for task in split(args.tasks):
        if task not in VASE_BUDGETS:
            raise ValueError(f"unknown task {task!r}; choose from {sorted(VASE_BUDGETS)}")
        budgets = [int(b) for b in split(args.budgets)] if args.budgets else [VASE_BUDGETS[task]]
        # Questions actually used (parallel_run_hf.py caps n_examples at the task size); part
        # of the path so runs with different question counts never share or resume dirs.
        task_size = choose_task_config(model_size=None)[task]["n_examples"]
        n_questions = task_size if args.n_examples is None else min(args.n_examples, task_size)
        for method in split(args.methods):
            if method != "dense" and method not in EVICTION_MODES:
                raise ValueError(f"unknown method {method!r}")
            base = [sys.executable, "parallel_run_hf.py",
                    "--model_dir", args.model, "--tasks", task,
                    "--output_dir", os.path.join(output_root, task, model_name,
                                                 f"max_tokens_{args.max_tokens}", f"n_{n_questions}", args.impl, method),
                    "--attention_implementation", "flash_attention_2",
                    "--num_gpus", "1", "--max_tokens", str(args.max_tokens)]
            if args.n_examples is not None:
                base += ["--n_examples", str(args.n_examples)]
            if args.rollouts is not None:
                base += ["--rollouts", str(args.rollouts)]
            if args.greedy:
                base.append("--greedy")
            if args.zeus:
                base.append("--zeus")
            base += ["--impl", args.impl]
            if method == "dense":
                commands.append(base + ["--sparsity_method", "dense"])
            else:
                commands += [base + eviction_params(method, b, args) for b in budgets]
    return commands


def main(argv=None):
    args = parse_args(argv)
    commands = build_commands(args)  # validates everything before any run starts
    for i, cmd in enumerate(commands, 1):
        print(f"\n[{i}/{len(commands)}] {shlex.join(cmd)}", flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=HARNESS_DIR, check=True)


if __name__ == "__main__":
    main()
