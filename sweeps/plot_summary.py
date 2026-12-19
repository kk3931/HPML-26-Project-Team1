"""One 2 x 3 figure per task from a sweep's combined.csv: accuracy, seconds per answer, GPU J per correct answer
(total energy), generated tokens, answers cut off at the token limit and KV entries evicted, against the KV budget.

    python sweeps/plot_summary.py sweeps/results/qwen3_0.6b     # -> figures/summary_<task>.png
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "qwen3_0.6b")
TASKS = {"math500": ("MATH-500", 500), "gpqa": ("GPQA-Diamond", 198), "aime26": ("AIME 2026", 30),
         "planted": ("Planted needles", 120)}
# (harness, method, label, color, line style, marker); line style = harness
METHODS = [("vase", "cur_resample_gauss", "VASE-DKV", "#0F62FE", "-", "o"),
           ("vase", "range_sink_sample_attn", "VASE-ATTNV", "#DA1E28", "-", "^"),
           ("vase", "attn", "SnapKV", "#198038", "-", "s"),
           ("vase", "attn_rkv", "R-KV", "#FF832B", "-", "v"),
           ("vase", "cur_fixed_gauss", "CurDKV", "#8A3FFC", "-", "D"),
           ("h2o", "h2o", "H2O", "#161616", "-", "x"),
           ("scissorhands", "scissorhands", "Scissorhands", "#009D9A", "--", "P"),
           ("scissorhands", "random", "Random", "#B28600", "--", "*"),
           ("scissorhands", "recent", "Recent window", "#8A3800", "--", "<"),
           ("lru", "lru", "LRU", "#EE538B", ":", "h"),
           ("lru", "lru_pq", "LRU + span pooling", "#1192E8", ":", "8")]
REFERENCE = {"h2o": ("dense", "dense"), "scissorhands": ("full", "full"), "lru": ("full", "full")}
METRICS = [("accuracy", "accuracy (%)", False), ("s_per_answer", "seconds per answer", True),
           ("j_per_correct", "GPU J per correct answer", True), ("avg_generated_tokens", "generated tokens per answer", False),
           ("truncated_pct", "answers cut off at the limit (%)", False), ("evicted_pct", "KV entries evicted (%)", False)]
BUDGETS = ("512", "1024", "2048", "4096")
NO_EVICT = 8192

rows = list(csv.DictReader(open(os.path.join(ROOT, "combined.csv"))))


def value(row, key):
    if key == "j_per_correct":
        acc = float(row["accuracy"])
        return float(row["j_per_answer"]) / acc if acc else None
    try:
        v = float(row[key])
    except (TypeError, ValueError):
        return None
    return v * 100 if key == "accuracy" else v


def find(task, harness, method, budget):
    n = TASKS[task][1]
    hits = [r for r in rows if r["task"] == task and r["harness"] == harness and r["method"] == method
            and r["budget"] == budget and int(r["n_questions"]) == n]
    return hits[0] if hits else None


def log_ticks(lo, hi):
    for mantissas in ((1, 2, 5), (1, 2, 3, 5), (1, 2, 3, 5, 7)):
        ticks = [m * 10 ** k for k in range(-1, 7) for m in mantissas if lo <= m * 10 ** k <= hi]
        if len(ticks) >= 3:
            return ticks
    return ticks


def figure(task):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.subplots_adjust(left=0.05, right=0.83, top=0.9, bottom=0.08, wspace=0.25, hspace=0.32)
    for ax, (key, label, log) in zip(axes.flat, METRICS):
        vals = []
        for harness, method, name, color, ls, mk in METHODS:
            ref = find(task, harness, method, "control") if harness == "vase" else find(task, harness, *REFERENCE[harness])
            pts = [(int(b), find(task, harness, method, b)) for b in BUDGETS] + [(NO_EVICT, ref)]
            pts = [(b, value(r, key)) for b, r in pts if r is not None]
            pts = [(b, v) for b, v in pts if v is not None and not (log and v <= 0)]
            if pts:
                vals += [v for _, v in pts]
                ax.plot(*zip(*pts), color=color, ls=ls, marker=mk, ms=4.5, lw=1.5, label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks([512, 1024, 2048, 4096, NO_EVICT])
        ax.set_xticklabels(["512", "1k", "2k", "4k", "no\nevict"])
        if log and vals:
            ax.set_yscale("log")
            ax.set_ylim(min(vals) / 1.15, max(vals) * 1.15)
            ax.yaxis.set_major_locator(FixedLocator(log_ticks(min(vals) / 1.15, max(vals) * 1.15)))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_title(label, fontsize=12, loc="left")
        ax.set_xlabel("KV budget (tokens per head)", fontsize=9, color="#6F6F6F")
        ax.grid(alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.84, 0.5), fontsize=10, frameon=False)
    fig.suptitle(f"{TASKS[task][0]} ({TASKS[task][1]} questions): Qwen3-0.6B, greedy, one answer per question, "
                 "CUDA graph in every harness", fontsize=13, x=0.05, ha="left")
    out = os.path.join(ROOT, "figures", f"summary_{task}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for task in TASKS:
        print(figure(task))
