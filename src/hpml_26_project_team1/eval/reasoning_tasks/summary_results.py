import json
import torch
import numpy as np
import re
import importlib.util
import os
import argparse
# import vllm.envs as envs
from tqdm import tqdm
from Utils.parser import *
from Utils.data_loader import load_data
from Utils.math_normalization import *
from Utils.grader import *
from Utils.livecodebench import compute_scores as livecodebench_compute_scores
from parallel_run_hf import choose_task_config
from energy_utils import summarize_energy, format_energy_summary
import pickle
import subprocess

def merge_shard_files(output_runnum_subdir):
    """Merge completions_shard*.jsonl and other_info_shard*.json into their canonical names."""
    import glob
    shard_files = sorted(
        glob.glob(os.path.join(output_runnum_subdir, "completions_shard*.jsonl")),
        key=lambda f: int(re.search(r'shard(\d+)', f).group(1))
    )
    if not shard_files:
        return
    completion_filepath = os.path.join(output_runnum_subdir, "completions.jsonl")
    with open(completion_filepath, 'w') as out_f:
        for shard_file in shard_files:
            with open(shard_file, 'r') as in_f:
                out_f.write(in_f.read())

    info_files = sorted(
        glob.glob(os.path.join(output_runnum_subdir, "other_info_shard*.json")),
        key=lambda f: int(re.search(r'shard(\d+)', f).group(1))
    )

    merged_lens, merged_batch_times, merged_batch_energy = [], [], []
    merged_cache, merged_batch_cache = [], []
    has_energy = True
    for info_file in info_files:
        with open(info_file, 'r') as f:
            info = json.load(f)
        merged_lens.extend(info['generate_lens'])
        merged_batch_times.extend(info.get('batch_times', []))
        # cache statistics: shards written before they were recorded count as unknown (None)
        n = len(info['generate_lens'])
        merged_cache.extend(info.get('cache_stats') or [None] * n)
        merged_batch_cache.extend(info.get('batch_cache') or [None] * n)
        if 'batch_energy' in info:
            merged_batch_energy.extend(info['batch_energy'])
        else:
            has_energy = False  # a shard without energy: don't write a partial list
    merged_info = {}
    merged_info['generate_lens'] = merged_lens
    merged_info['batch_times'] = merged_batch_times
    merged_info['cache_stats'] = merged_cache
    merged_info['batch_cache'] = merged_batch_cache
    if has_energy:
        merged_info['batch_energy'] = merged_batch_energy
    with open(os.path.join(output_runnum_subdir, "other_info.json"), 'w') as f:
        json.dump(merged_info, f)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name_or_path', type=str, default="./", help="model dir")
    parser.add_argument('--limit', type=int, default=-1, help="limit")
    parser.add_argument("--data_dir", default="./data", type=str)
    parser.add_argument('--data_name', type=str, default="math", help='identify how to extract answer')
    parser.add_argument("--split", default="test", type=str)
    parser.add_argument("--output_dir", default="./outputs", type=str)
    parser.add_argument("--rank", default=0, type=int)
    parser.add_argument("--total_run", default=1, type=int)
    parser.add_argument("--batch_size", default=None, type=int,
                        help="answers per batch (run_0 ... run_{bs-1} share one batch); default: the task's")
    parser.add_argument("--verbose", action="store_true", help="Whether to print verbose information or not.")
    args = parser.parse_args()
    
    return args


def infer(args):
    print(args)
    examples = load_data(args.data_name, args.split, args.data_dir)

    limit = args.limit
    if limit > 0:
        examples = examples[:limit]

    if args.data_name == "livecodebench":
        if not os.path.exists("./data/livecodebench/livecodebench_tests"):
            subprocess.run(["python", "./data/livecodebench/download_tests.py"])

        with open("./data/livecodebench/test.jsonl", "r") as f:
            jobs = [json.loads(line) for line in f]
            if limit > 0:
                jobs = jobs[:limit]


    for run_i in range(args.total_run):
        merge_shard_files(os.path.join(args.output_dir, f"run_{run_i}"))
    # HF writes per-batch `batch_times` (sec), identical across run_0 ... run_{bs-1};
    # vllm writes a single `total_time` (min) per independent run. Normalize to seconds.
    bs = args.batch_size or choose_task_config(model_size=None)[args.data_name]["bs"]
    total_time = 0.0
    for run_i in range(args.total_run):
        with open(os.path.join(args.output_dir, f"run_{run_i}", "other_info.json"), 'r') as f:
            info = json.load(f)
        if 'batch_times' in info:
            if run_i % bs == 0:  # batch_times shared within a bs-group; count once
                total_time += sum(info['batch_times'])
        else:
            total_time += info['total_time'] * 60  # min -> sec

    # Energy: like batch_times, batch_energy is shared within a bs-group, so read it once per
    # group (from its first run). Batch b of a group is question b, so [:limit] keeps energy
    # on the same questions that are scored below. None if any group lacks energy.
    energy_by_group = {}  # first run_id of the group -> per-question energy records
    for run_i in range(0, args.total_run, bs):
        with open(os.path.join(args.output_dir, f"run_{run_i}", "other_info.json"), 'r') as f:
            records = json.load(f).get('batch_energy')
        if records is None:
            energy_by_group = None
            break
        energy_by_group[run_i] = records[:limit] if limit > 0 else records
    group_batch_energy = None if energy_by_group is None else [r for rs in energy_by_group.values() for r in rs]
    # Cache statistics (eval_hf.py): per rollout and question, and per batch like batch_energy.
    cache_by_run, batch_cache_by_group = {}, {}
    for run_i in range(args.total_run):
        with open(os.path.join(args.output_dir, f"run_{run_i}", "other_info.json"), 'r') as f:
            info = json.load(f)
        n = len(info['generate_lens'])
        stats = info.get('cache_stats') or [None] * n
        cache_by_run[run_i] = stats[:limit] if limit > 0 else stats
        if run_i % bs == 0:
            records = info.get('batch_cache') or [None] * n
            batch_cache_by_group[run_i] = records[:limit] if limit > 0 else records
    energy_generated_tokens = 0  # generated tokens on the scored questions, all rollouts
    scored_generate_lens = {}    # run_id -> generate_lens of the scored questions

    generate_lens_list = []
    no_ans_list = []
    total_is_correct_arr = np.zeros((args.total_run, len(examples)), dtype=bool)

    for run_i in range(args.total_run):
        output_runnum_subdir = os.path.join(args.output_dir, f"run_{run_i}")

        completion_filepath = os.path.join(output_runnum_subdir, "completions.jsonl")

        completions = []
        is_correct_list = []
        with open(completion_filepath, 'r') as f:
            for line in f:
                item = json.loads(line.strip())
                completions.append(item["completion"])
        if limit > 0:
            completions = completions[:limit]

        other_info_filepath = os.path.join(output_runnum_subdir, "other_info.json")

        with open(other_info_filepath, 'r') as f:
            other_info = json.load(f)

        generate_lens = other_info['generate_lens']
        scored_generate_lens[run_i] = generate_lens[:limit] if limit > 0 else generate_lens
        energy_generated_tokens += sum(scored_generate_lens[run_i])

        print(f"Successfully loaded run{run_i}!")

        no_ans_cnt = 0
        if args.data_name == "livecodebench":
            cache_path = os.path.join(output_runnum_subdir, "cache.jsonl")
            if os.path.exists(cache_path):
                os.remove(cache_path)
            Acc, is_correct_list = livecodebench_compute_scores(jobs, completions, cache_path)
            total_is_correct_arr[run_i] = is_correct_list
            print("# Examples:", len(completions))
            print(f"# Acc: {Acc:.1%}")
            if os.path.exists(cache_path):
                os.remove(cache_path)

        else:
            # check all the correct
            assert len(examples) == len(completions), f"data: {len(examples)}, gen: {len(completions)}"
            for ex_i in range(len(completions)):
                d = examples[ex_i]
                gt_cot, gt_ans = parse_ground_truth(d, args.data_name)
                generated_responses = [completions[ex_i]]
                generated_answers = [extract_answer(generated_response, args.data_name) for generated_response in generated_responses]
                is_correct_list = [check_is_correct(generated_answer, gt_ans) for generated_answer in generated_answers]
                is_correct = any(is_correct_list)
                total_is_correct_arr[run_i, ex_i] = is_correct
                if not is_correct:
                    if args.verbose:
                        print('truth:', gt_ans)
                        print('model:', generated_answers)
                        breakpoint()
                    if len(generated_answers) == 1 and generated_answers[0] == '': no_ans_cnt += 1

            Acc = total_is_correct_arr[run_i].mean()
            print("# Examples:", len(completions))
            print(f"# Acc: {Acc:.1%}")
            print("-"*100)

        average_generate_len = sum(generate_lens) / len(generate_lens)
        max_generate_len = max(generate_lens)

        generate_lens_list.extend(generate_lens)
        no_ans_list.append(no_ans_cnt)

        summary_filepath = os.path.join(output_runnum_subdir, "summary.txt")

        with open(summary_filepath, "w") as f:
            #f.write(f"Model Path: {args.model_name_or_path}\n")
            f.write(f"Acc: {Acc:.4f}\n")
            f.write(f"Average generate length: {average_generate_len}\n")
            f.write(f"Max generate length: {max_generate_len}\n")
            f.write(f"Total time (min): {total_time/60:.1f}\n")
            f.write("\n")


    Acc_list = total_is_correct_arr.mean(-1)
    avg_no_ans_cnt = round(sum(no_ans_list) / len(no_ans_list))
    print(f"Acc range: [{Acc_list.min():.2%}, {Acc_list.max():.2%}]")
    print(f"Average Acc: {Acc_list.mean():.2%}")
    print(f"No ans count: {avg_no_ans_cnt}")

    # generate_len
    average_generate_len = sum(generate_lens_list) / len(generate_lens_list)
    max_generate_len = max(generate_lens_list)
    print(f"Max generate length: {max_generate_len}")
    print(f"Average generate length: {round(average_generate_len)}")

    average_token_per_sec = sum(generate_lens_list) / total_time
    print(f"Total time (min): {total_time/60:.1f}")
    print(f"Average token per sec: {round(average_token_per_sec)}")

    energy_lines = []
    energy_metrics = None
    if group_batch_energy:
        energy_metrics = summarize_energy(
            group_batch_energy,
            generated_tokens=energy_generated_tokens,
            n_correct=int(total_is_correct_arr.sum()),
        )
        energy_lines = format_energy_summary(energy_metrics)
    else:
        print("No batch_energy in other_info: energy metrics skipped")
    for line in energy_lines:
        print(line)

    overall_summary_filepath = os.path.join(args.output_dir, "overall_summary.txt")
    with open(overall_summary_filepath, "w") as f:
        f.write(f"# Examples: {len(examples)}\n")
        f.write(f"Total_run: {args.total_run}\n")
        f.write(f"Acc range: [{Acc_list.min():.2%}, {Acc_list.max():.2%}]\n")
        f.write(f"Average Acc: {Acc_list.mean():.2%}\n")
        f.write(f"No ans count: {avg_no_ans_cnt}\n")
        f.write(f"Average generate length: {round(average_generate_len)}\n")
        f.write(f"Max generate length: {max_generate_len}\n")
        f.write(f"Total time (min): {total_time/60:.1f}\n")
        f.write(f"Average token per sec: {round(average_token_per_sec)}\n")
        for line in energy_lines:
            f.write(line + "\n")
        f.write("\n")


    np.save(os.path.join(args.output_dir, "total_is_correct_arr.npy"), total_is_correct_arr)

    # Machine-readable outputs for plotting (overall_summary.txt is for humans/aggregate).
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump({
            "n_examples": len(examples),
            "total_run": args.total_run,
            "acc_mean": float(Acc_list.mean()),
            "acc_per_run": [float(a) for a in Acc_list],
            "no_ans_count": avg_no_ans_cnt,
            "avg_generate_len": average_generate_len,
            "max_generate_len": max_generate_len,
            "total_time_s": total_time,
            "energy": energy_metrics,
            "cache": summarize_cache(cache_by_run, batch_cache_by_group),
        }, f, indent=2)
    write_per_question(os.path.join(args.output_dir, "per_question.jsonl"),
                       total_is_correct_arr, scored_generate_lens, energy_by_group, bs,
                       cache_by_run, batch_cache_by_group)
    print("Results saved to ", overall_summary_filepath)


def summarize_cache(cache_by_run, batch_cache_by_group):
    """Cache statistics over all answers, defined as scissorhands-kv's (combine_results.py puts
    them side by side). cache_by_run: run_id -> per question {kept_by_position, needle_seen,
    evictions} or None; batch_cache_by_group: first run_id of a group -> per question
    {eviction_s, needle_seen_prefill} or None. Means skip unknowns; None if nothing is known.

      evictions_per_answer   eviction events an answer went through (each evicts in every layer)
      eviction_s_per_answer  time in eviction, all layers, per answer (a batch's time / its answers)
      needle_seen_prefill    share of (layer, KV head) pairs holding the planted fact after prefill
      needle_seen_end        the same when the answer's last token was produced
      kept_by_position       share of each tenth of the sequence still cached at the end, over the
                             answers that evicted
      peak_gpu_mb            the most GPU memory any batch allocated (weights, KV cache of all its
                             rollouts, activations): what the config needs
      n_answers_with_stats   answers these are computed from
    """
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if xs else None

    rows = [r for stats in cache_by_run.values() for r in stats if r is not None]
    kept = [r["kept_by_position"] for r in rows if r.get("kept_by_position")]
    batches = [(g, b) for g, recs in batch_cache_by_group.items() for b in recs if b is not None]
    # answers per batch: the group's rollouts (runs g .. next group)
    starts = sorted(batch_cache_by_group)
    size = {g: (starts[i + 1] if i + 1 < len(starts) else len(cache_by_run)) - g for i, g in enumerate(starts)}
    eviction_s = [b.get("eviction_s") for _, b in batches]
    answers = sum(size[g] for g, b in batches if b.get("eviction_s") is not None)
    return {
        "evictions_per_answer": mean([r.get("evictions") for r in rows]),
        "eviction_s_per_answer": (sum(x for x in eviction_s if x is not None) / answers) if answers else None,
        "needle_seen_prefill": mean([b.get("needle_seen_prefill") for _, b in batches]),
        "needle_seen_end": mean([r.get("needle_seen") for r in rows]),
        "kept_by_position": [float(x) for x in np.mean(kept, axis=0)] if kept else None,
        "peak_gpu_mb": max((b["peak_gpu_mb"] for _, b in batches if b.get("peak_gpu_mb") is not None), default=None),
        "n_answers_with_stats": len(rows),
    }


def write_per_question(path, total_is_correct_arr, scored_generate_lens, energy_by_group, bs,
                       cache_by_run=None, batch_cache_by_group=None):
    """One row per (run group, question): its energy record (shared by the group's rollouts)
    plus correctness and generated length of each rollout, and the cache statistics (per rollout,
    and the batch's). energy_by_group may be None."""
    total_run, n_questions = total_is_correct_arr.shape
    with open(path, "w") as f:
        for group_start in range(0, total_run, bs):
            for q in range(n_questions):
                runs = range(group_start, min(group_start + bs, total_run))
                row = {
                    "question": q,
                    "run_group": group_start,
                    "correct": [bool(total_is_correct_arr[r, q]) for r in runs],
                    "generate_len": [scored_generate_lens[r][q] for r in runs],
                    "energy": energy_by_group[group_start][q] if energy_by_group else None,
                    "cache": [cache_by_run[r][q] if cache_by_run and q < len(cache_by_run[r]) else None
                              for r in runs],
                    "batch_cache": (batch_cache_by_group[group_start][q]
                                    if batch_cache_by_group and q < len(batch_cache_by_group.get(group_start, []))
                                    else None),
                }
                f.write(json.dumps(row) + "\n")




if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args = parse_args()
    infer(args)
