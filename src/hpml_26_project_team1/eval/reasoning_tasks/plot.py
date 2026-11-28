#!/usr/bin/env python3
"""Plot vase.py sweep results: accuracy and energy across budgets, tasks, and methods.

Reads every finished config under --results (dirs with config.json + metrics.json, as
written by vase.py) and writes, per (model, max_tokens):

    {model}__max_tokens_{N}__n_{Q}__{impl}__budget_sweep.png    accuracy, J/correct, J/token vs. budget (per task)
    {model}__max_tokens_{N}__n_{Q}__{impl}__acc_vs_energy.png   accuracy vs. energy per question (per task)
    {model}__max_tokens_{N}__n_{Q}__{impl}__decode_cost.png     decode J/token vs. sequence length per question

Q is the number of questions per config and impl the decode-loop optimization (impls.py), so
pilot and full runs, and different impls, never share a figure.

The eviction point at budget = max_tokens is the no-eviction control; dense (HF DynamicCache)
is a dashed line. Accuracy error bars are standard errors over questions. Energy panels need
runs made with --zeus. Configs still running (no metrics.json) are skipped.

    python plot.py                        # all of results/, figures to results/figures/
    python plot.py --results results/math/Qwen3-0.6B/max_tokens_8192/n_10
"""
import argparse
import json
import math
import os
from collections import defaultdict

HARNESS_DIR = os.path.dirname(os.path.abspath(__file__))

METHOD_LABELS = {  # paper names, see vase.py
    "dense": "Dense (HF)",
    "range_sink_sample_attn": "VASE-ATTNV",
    "cur_resample_gauss": "VASE-DKV",
    "cur_fixed_gauss": "CurDKV",
    "attn_rkv": "R-KV",
    "attn": "SnapKV",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=os.path.join(HARNESS_DIR, "results"), help="directory to search for configs")
    p.add_argument("--out", default=None, help="output directory; default: {results}/figures")
    return p.parse_args(argv)


def cli_value(cli_params, name):
    return cli_params[cli_params.index(name) + 1] if name in cli_params else None


def accuracy_se(per_question_path):
    """Standard error of accuracy over questions (rollouts of one question are correlated,
    so questions, not rollouts, are the independent samples)."""
    per_q = defaultdict(list)
    with open(per_question_path) as f:
        for line in f:
            row = json.loads(line)
            per_q[row["question"]].extend(row["correct"])
    means = [sum(c) / len(c) for c in per_q.values()]
    if len(means) < 2:
        return None
    mu = sum(means) / len(means)
    return math.sqrt(sum((m - mu) ** 2 for m in means) / (len(means) - 1) / len(means))


def load_results(root):
    """One record per finished config under root."""
    records, skipped = [], 0
    for dirpath, _, files in os.walk(root):
        if "config.json" not in files:
            continue
        if "metrics.json" not in files:
            skipped += 1
            continue
        with open(os.path.join(dirpath, "config.json")) as f:
            config = json.load(f)
        params, provenance = config["params"], config.get("provenance", {})
        with open(os.path.join(dirpath, "metrics.json")) as f:
            metrics = json.load(f)
        cli = params["cli_params"]
        method = cli_value(cli, "--eviction_mode") or params["sparsity_method"]
        budget = cli_value(cli, "--token_budget")
        budget = int(budget) if budget is not None else None
        pq = os.path.join(dirpath, "per_question.jsonl")
        records.append({
            "dir": dirpath,
            "task": params["task"],
            "model": os.path.basename(params["model"].rstrip("/")),
            "max_tokens": params["max_tokens"],
            "method": method,
            "budget": budget,
            "is_control": budget is not None and budget >= params["max_tokens"],
            "acc": metrics["acc_mean"],
            "acc_se": accuracy_se(pq) if os.path.exists(pq) else None,
            "n_examples": metrics["n_examples"],
            "impl": params.get("impl", "baseline"),
            "total_run": metrics["total_run"],
            "gpu": provenance.get("gpu"),
            "energy": metrics["energy"],
        })
    if skipped:
        print(f"skipped {skipped} config(s) without metrics.json (still running or failed)")
    return records


def energy(record, key):
    return record["energy"][key] if record["energy"] else None


def group_key(record):
    """Configs that share figures (and a W&B group): same model, max_tokens, question count, impl."""
    return record["model"], record["max_tokens"], record["n_examples"], record["impl"]


def group_name(key, sep):
    model, max_tokens, n_examples, impl = key
    return sep.join((model, f"max_tokens_{max_tokens}", f"n_{n_examples}", impl))


def method_order(methods):
    known = [m for m in METHOD_LABELS if m in methods]
    return known + sorted(m for m in methods if m not in METHOD_LABELS)


def joined(values):
    return "/".join(str(v) for v in sorted({v for v in values if v is not None})) or "?"


def task_title(records, task):
    """'math: 10 questions x 8 rollouts'; warns when configs of a task differ in either."""
    rs = [r for r in records if r["task"] == task]
    for key in ("n_examples", "total_run"):
        if len({r[key] for r in rs}) > 1:
            print(f"warning: {task} mixes configs with {key} {joined(r[key] for r in rs)}; "
                  f"comparisons are not like for like")
    return f"{task}: {joined(r['n_examples'] for r in rs)} questions x {joined(r['total_run'] for r in rs)} rollouts"


# Label offsets (points) tried in order: right, then left of the point, then further out.
LABEL_OFFSETS = ((4, 4), (4, -10), (-4, 4), (-4, -10), (4, 14), (4, -20), (-4, 14), (-4, -20))


def place_labels(fig, ax, labels):
    """Annotate points so labels do not overlap each other: each label takes the first offset
    in LABEL_OFFSETS that clears every label already placed (else the first offset)."""
    fig.canvas.draw()  # positions are only known after a draw
    renderer = fig.canvas.get_renderer()
    placed = []
    for text, x, y, color in labels:
        for dx, dy in LABEL_OFFSETS:
            ann = ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=7,
                              color=color, ha="left" if dx > 0 else "right")
            ann.set_in_layout(False)  # labels must not resize the axes, or the placement goes stale
            box = ann.get_window_extent(renderer)
            if not any(box.overlaps(b) for b in placed):
                break
            ann.remove()
        else:  # nothing clear: keep the first position
            ann = ax.annotate(text, (x, y), textcoords="offset points", xytext=LABEL_OFFSETS[0],
                              fontsize=7, color=color)
            ann.set_in_layout(False)
            box = ann.get_window_extent(renderer)
        placed.append(box)


def finish(fig, records, max_tokens, note, path, plt):
    """Figure title with the settings shared by all panels, a reading note, then save."""
    import textwrap
    model = records[0]["model"]
    energy = f"GPU energy on {joined(r['gpu'] for r in records)}" if any(r["energy"] for r in records) else "no energy (run without --zeus)"
    width = int(fig.get_figwidth() * 12)  # ~characters per line at fontsize 9
    lines = textwrap.wrap(f"{model} | max_tokens {max_tokens} | {energy}", width) + textwrap.wrap(note, width)
    fig.suptitle("\n".join(lines), fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_budget_sweep(records, tasks, max_tokens, path, plt):
    metrics = [("Accuracy", lambda r: r["acc"]),
               ("Energy per correct (J)", lambda r: energy(r, "j_per_correct")),
               ("Energy per token (J)", lambda r: energy(r, "j_per_token"))]
    fig, axes = plt.subplots(len(metrics), len(tasks), figsize=(4.2 * len(tasks), 3.2 * len(metrics)),
                             squeeze=False, layout="constrained", sharex="col")
    methods = method_order({r["method"] for r in records if r["method"] != "dense"})
    colors = {m: f"C{i}" for i, m in enumerate(methods)}
    for col, task in enumerate(tasks):
        rs = [r for r in records if r["task"] == task]
        dense = next((r for r in rs if r["method"] == "dense"), None)
        budgets = sorted({r["budget"] for r in rs if r["budget"] is not None})
        for row, (name, get) in enumerate(metrics):
            ax = axes[row][col]
            if dense and get(dense) is not None:
                ax.axhline(get(dense), color="k", ls="--", lw=1, label=METHOD_LABELS["dense"])
                if row == 0 and dense["acc_se"]:
                    ax.axhspan(dense["acc"] - dense["acc_se"], dense["acc"] + dense["acc_se"], color="k", alpha=0.08)
            for m in methods:
                pts = sorted((r for r in rs if r["method"] == m and get(r) is not None), key=lambda r: r["budget"])
                if not pts:
                    continue
                xs, ys = [r["budget"] for r in pts], [get(r) for r in pts]
                err = [r["acc_se"] or 0 for r in pts] if row == 0 else None
                ax.errorbar(xs, ys, yerr=err, marker="o", color=colors[m], capsize=3, label=METHOD_LABELS.get(m, m))
                for r in pts:  # hollow marker = no-eviction control
                    if r["is_control"]:
                        ax.plot(r["budget"], get(r), marker="o", ms=11, mfc="none", mec=colors[m])
            ax.set_xscale("log", base=2)
            if budgets:
                ax.set_xticks(budgets)
                ax.set_xticklabels([f"{b}\n(no evict)" if b >= max_tokens else str(b) for b in budgets])
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(task_title(records, task), fontsize=9)
            if col == 0:
                ax.set_ylabel(name)
            if row == len(metrics) - 1:
                ax.set_xlabel("token budget")
    axes[0][0].legend(fontsize=8)
    finish(fig, records, max_tokens,
           "accuracy error bars: standard error over questions; circled = no-eviction control "
           "(budget = max_tokens)", path, plt)


def plot_acc_vs_energy(records, tasks, max_tokens, path, plt):
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.5 * len(tasks), 3.8), squeeze=False, layout="constrained")
    methods = method_order({r["method"] for r in records})
    colors = {m: ("k" if m == "dense" else f"C{i}") for i, m in enumerate(m for m in methods if m != "dense")}
    colors["dense"] = "k"
    for col, task in enumerate(tasks):
        ax = axes[0][col]
        labels = []  # (text, x, y, color), placed after all points are drawn
        for m in methods:
            pts = [r for r in records if r["task"] == task and r["method"] == m and r["energy"]]
            if not pts:
                continue
            ax.errorbar([energy(r, "energy_per_batch_j") / 1e3 for r in pts], [r["acc"] for r in pts],
                        yerr=[r["acc_se"] or 0 for r in pts], fmt="*" if m == "dense" else "o",
                        ms=12 if m == "dense" else 6, color=colors[m], capsize=3, ls="none",
                        label=METHOD_LABELS.get(m, m))
            for r in pts:
                if r["budget"] is not None:
                    labels.append(("no evict" if r["is_control"] else str(r["budget"]),
                                   energy(r, "energy_per_batch_j") / 1e3, r["acc"], colors[m]))
        place_labels(fig, ax, labels)
        ax.set_title(task_title(records, task), fontsize=9)
        ax.set_xlabel("energy per question, all rollouts (kJ)")
        ax.grid(alpha=0.3)
        if col == 0:
            ax.set_ylabel("accuracy")
    axes[0][0].legend(fontsize=8)
    finish(fig, records, max_tokens,
           "points labeled by token budget; error bars: standard error over questions", path, plt)


def plot_decode_cost(records, tasks, max_tokens, path, plt):
    """Per question: decode J/token vs. the longest cache length its batch reached."""
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.5 * len(tasks), 3.8), squeeze=False, layout="constrained")
    for col, task in enumerate(tasks):
        ax = axes[0][col]
        rs = sorted((r for r in records if r["task"] == task and r["energy"]),
                    key=lambda r: (method_order({r["method"], "dense"}).index(r["method"]), r["budget"] or 0))
        for i, r in enumerate(rs):
            xs, ys = [], []
            with open(os.path.join(r["dir"], "per_question.jsonl")) as f:
                for line in f:
                    row = json.loads(line)
                    e = row["energy"]
                    if not e or not e.get("decode_tokens"):
                        continue
                    n_rollouts = len(row["correct"])
                    xs.append(e["prefill_tokens"] // n_rollouts + max(row["generate_len"]))
                    ys.append(e["decode"]["gpu_energy_j"] / e["decode_tokens"])
            label = METHOD_LABELS.get(r["method"], r["method"])
            if r["budget"] is not None:
                label += " no evict" if r["is_control"] else f" {r['budget']}"
            ax.scatter(xs, ys, s=14, color="k" if r["method"] == "dense" else f"C{i}",
                       marker="*" if r["method"] == "dense" else "o", label=label, alpha=0.8)
        ax.set_title(task_title(records, task), fontsize=9)
        ax.set_xlabel("longest sequence in batch (tokens)")
        ax.grid(alpha=0.3)
        if col == 0:
            ax.set_ylabel("decode energy per token (J)")
        ax.legend(fontsize=7)
    finish(fig, records, max_tokens,
           "one point per question (its batch of all rollouts)", path, plt)


def main(argv=None):
    args = parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = load_results(args.results)
    if not records:
        raise SystemExit(f"no finished configs under {args.results}")
    out = args.out or os.path.join(args.results, "figures")
    os.makedirs(out, exist_ok=True)

    groups = defaultdict(list)
    for r in records:
        groups[group_key(r)].append(r)
    for key, rs in sorted(groups.items()):
        max_tokens = key[1]
        tasks = sorted({r["task"] for r in rs})
        prefix = os.path.join(out, group_name(key, "__"))
        plot_budget_sweep(rs, tasks, max_tokens, prefix + "__budget_sweep.png", plt)
        if any(r["energy"] for r in rs):
            plot_acc_vs_energy(rs, tasks, max_tokens, prefix + "__acc_vs_energy.png", plt)
            plot_decode_cost(rs, tasks, max_tokens, prefix + "__decode_cost.png", plt)
        print(f"{group_name(key, ' ')}: {len(rs)} configs, tasks {tasks} -> {prefix}__*.png")


if __name__ == "__main__":
    main()
