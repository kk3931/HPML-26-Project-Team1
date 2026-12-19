#!/usr/bin/env python3
"""Plot vase.py sweep results against the eviction ratio.

Reads every finished config under --results (dirs with config.json + metrics.json, as
written by vase.py) and writes, per (model, max_tokens, questions, impl):

    {group}__acc_vs_ratio.png        accuracy vs. eviction ratio
    {group}__jcorrect_vs_ratio.png   GPU energy per correct answer vs. eviction ratio
    {group}__acc_vs_jcorrect.png     accuracy vs. energy per correct answer, one point per trial
    {group}__key_metrics.png         peak KV cache, energy per question, generated tokens,
                                     time per question, energy per token vs. eviction ratio
    {group}__dense_vs_control.png    dense (HF cache) against each method's no-eviction control
    {group}__opt_comparison.png      the impls (baseline, nosync, cudagraph) side by side on the
                                     configs they share, to show what each optimization changes

The eviction figures are drawn for one impl (--impl, default cudagraph: the default decode loop
of vase.py), since eviction is swept on it only; the comparison figure is attached to that
impl's group.

Eviction ratio: share of the KV entries created during generation that eviction removed
(token-weighted over rollouts), computed from per_question.jsonl (needs runs with --zeus: the
prompt length comes from the energy record). The control (budget = max_tokens) is 0% and is the
baseline of every curve; dense is only compared with the control. Several --results folders are
trials of the same sweep: curves show their mean, error bars the standard deviation over trials,
and the trials' raw points are drawn faintly; with one trial, accuracy error bars are standard
errors over questions. Energy panels need --zeus. Configs still running are skipped.

    python plot.py                        # all of results/, figures to results/figures/
    python plot.py --results run1 run2 run3 --out figures
"""
import argparse
import json
import math
import os
import statistics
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
    p.add_argument("--results", nargs="+", default=[os.path.join(HARNESS_DIR, "results")],
                   help="directories to search for configs; each is one trial of the same sweep")
    p.add_argument("--out", default=None, help="output directory; default: {first results dir}/figures")
    p.add_argument("--impl", default="cudagraph", help="impl whose eviction figures are drawn (impls.py)")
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


RESIDUAL = 64  # entries removed by each eviction (vase.py --residual_length default)
# bytes of KV cache per token: K and V x layers x KV heads x head dim x 2 (bf16); add models here
KV_BYTES_PER_TOKEN = {"Qwen3-0.6B": 2 * 28 * 8 * 128 * 2,
                      "Qwen3-4B": 2 * 36 * 8 * 128 * 2,
                      "Qwen3-8B": 2 * 36 * 8 * 128 * 2,
                      "Qwen3-14B": 2 * 40 * 8 * 128 * 2}


def kv_stats(per_question_path, budget, residual=RESIDUAL):
    """(eviction ratio in %, mean peak cache entries per rollout) from per_question.jsonl, or
    (None, None) without energy records (the prompt length is prefill_tokens / rollouts).

    A rollout of n cache entries evicts `residual` of them each time the cache passes
    budget + residual, so it has removed residual * ((n - budget) // residual) at its end; its
    cache never holds more than budget + residual. Dense (budget None) removes nothing."""
    created = removed = peak = rollouts = 0
    with open(per_question_path) as f:
        for line in f:
            row = json.loads(line)
            e = row.get("energy")
            if not e:
                return None, None
            prompt = e["prefill_tokens"] // len(row["generate_len"])
            for gen in row["generate_len"]:
                n = prompt + gen - 1  # the last sampled token is never written to the cache
                created += n
                rollouts += 1
                if budget is None:
                    peak += n
                else:
                    removed += residual * ((n - budget) // residual) if n >= budget + residual else 0
                    peak += min(n, budget + residual)
    return 100 * removed / created, peak / rollouts


def rollout_stats(per_question_path, max_tokens):
    """How the rollouts of a batch (the rollouts of one question) use the batch, or None
    without energy records (the prompt length is prefill_tokens / rollouts).

    A batch runs until its longest rollout ends. Finished rollouts leave the batch within a few
    steps, so row-steps after a rollout's end are empty (not computed), and the tail of a batch
    runs few rows. A rollout is capped when it generated max_tokens minus its prompt length, so
    it was cut off without a final answer."""
    slot_steps = tokens = capped = capped_tokens = finished = finished_correct = rollouts = 0
    batches = 0
    with open(per_question_path) as f:
        for line in f:
            row = json.loads(line)
            e = row.get("energy")
            if not e:
                return None
            lens, correct = row["generate_len"], row["correct"]
            cap = max_tokens - e["prefill_tokens"] // len(lens)
            batches += 1
            slot_steps += len(lens) * max(lens)
            tokens += sum(lens)
            for n, ok in zip(lens, correct):
                rollouts += 1
                if n >= cap:
                    capped += 1
                    capped_tokens += n
                else:
                    finished += 1
                    finished_correct += ok
    return {
        "row_step_utilization_pct": 100 * tokens / slot_steps,
        "empty_row_steps_per_batch": (slot_steps - tokens) / batches,
        "useful_tokens_per_step": tokens / (slot_steps / (rollouts / batches)),
        "capped_rollouts_pct": 100 * capped / rollouts,
        "capped_token_share_pct": 100 * capped_tokens / tokens,
        "finished_rollout_acc_pct": 100 * finished_correct / finished if finished else None,
    }


def load_results(roots):
    """One record per finished config under each root (a str or a list of trial folders)."""
    records, skipped = [], 0
    roots = [roots] if isinstance(roots, str) else roots
    for trial, root in enumerate(roots):
        skipped += _load_root(root, trial, records)
    if skipped:
        print(f"skipped {skipped} config(s) without metrics.json (still running or failed)")
    return records


def _load_root(root, trial, records):
    skipped = 0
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
        residual = int(cli_value(cli, "--residual_length") or RESIDUAL)
        ratio, peak_entries = kv_stats(pq, budget, residual) if os.path.exists(pq) else (None, None)
        model = os.path.basename(params["model"].rstrip("/"))
        bytes_per_token = KV_BYTES_PER_TOKEN.get(model)
        records.append({
            "trial": trial,
            "eviction_ratio": ratio,
            "rollouts": rollout_stats(pq, params["max_tokens"]) if os.path.exists(pq) else None,
            "cache_mb": peak_entries * bytes_per_token / 1e6 if peak_entries and bytes_per_token else None,
            "tokens": metrics.get("avg_generate_len"),
            "time_per_question_s": metrics["total_time_s"] / metrics["n_examples"] if "total_time_s" in metrics else None,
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
    return skipped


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


def curve(records, task, method, xget, yget, use_se=False):
    """Points of one curve: the (task, method) configs, one point per budget. Each point holds
    the mean over trials; err is the sd over trials, or with a single trial (use_se) the
    standard error over questions."""
    by_budget = defaultdict(list)
    for r in records:
        if r["task"] == task and r["method"] == method and xget(r) is not None and yget(r) is not None:
            by_budget[r["budget"]].append(r)
    points = []
    for budget, rs in by_budget.items():
        xs, ys = [xget(r) for r in rs], [yget(r) for r in rs]
        err = statistics.stdev(ys) if len(rs) > 1 else (rs[0]["acc_se"] if use_se else None)
        points.append({"budget": budget, "x": statistics.mean(xs), "y": statistics.mean(ys), "err": err,
                       "xs": xs, "ys": ys, "control": rs[0]["is_control"]})
    return sorted(points, key=lambda pt: pt["x"])


def method_colors(records):
    return {m: f"C{i}" for i, m in enumerate(method_order({r["method"] for r in records if r["method"] != "dense"}))}


def ratio(r):
    return r["eviction_ratio"]


def plot_vs_ratio(records, tasks, max_tokens, path, plt, metrics, note):
    """metrics: [(label, getter, is_accuracy)]; one row per metric, one column per task."""
    fig, axes = plt.subplots(len(metrics), len(tasks), figsize=(4.4 * len(tasks), 2.9 * len(metrics)),
                             squeeze=False, layout="constrained", sharex="col")
    colors = method_colors(records)
    for col, task in enumerate(tasks):
        for row, (name, get, is_acc) in enumerate(metrics):
            ax = axes[row][col]
            for m, color in colors.items():
                pts = curve(records, task, m, ratio, get, use_se=is_acc)
                if not pts:
                    continue
                ax.errorbar([pt["x"] for pt in pts], [pt["y"] for pt in pts], yerr=[pt["err"] or 0 for pt in pts],
                            marker="o", color=color, capsize=3, label=METHOD_LABELS.get(m, m))
                for pt in pts:
                    if len(pt["xs"]) > 1:  # raw trials
                        ax.scatter(pt["xs"], pt["ys"], s=9, color=color, alpha=0.3)
                    if pt["control"]:  # hollow ring = no-eviction control (0%)
                        ax.plot(pt["x"], pt["y"], marker="o", ms=11, mfc="none", mec=color)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(task_title(records, task), fontsize=9)
            if col == 0:
                ax.set_ylabel(name)
            if row == len(metrics) - 1:
                ax.set_xlabel("eviction ratio (% of KV entries removed)")
    axes[0][0].legend(fontsize=8)
    finish(fig, records, max_tokens, note, path, plt)


ACCURACY = ("Accuracy", lambda r: r["acc"], True)
J_PER_CORRECT = ("Energy per correct answer (J)", lambda r: energy(r, "j_per_correct"), False)
KEY_METRICS = [
    ("Peak KV cache per rollout (MB)", lambda r: r["cache_mb"], False),
    ("Energy per question (kJ)", lambda r: energy(r, "energy_per_batch_j") / 1e3 if energy(r, "energy_per_batch_j") else None, False),
    ("Generated tokens per rollout", lambda r: r["tokens"], False),
    ("Time per question (s)", lambda r: r["time_per_question_s"], False),
    ("Energy per token (J)", lambda r: energy(r, "j_per_token"), False),
]
def rollout_getter(key):
    return lambda r: r["rollouts"][key] if r["rollouts"] else None


ROLLOUT_USE = [
    ("Row-steps used by tokens (%)", rollout_getter("row_step_utilization_pct"), False),
    ("Rollouts cut off at max_tokens (%)", rollout_getter("capped_rollouts_pct"), False),
    ("Tokens in cut-off rollouts (%)", rollout_getter("capped_token_share_pct"), False),
    ("Accuracy of rollouts that finished (%)", rollout_getter("finished_rollout_acc_pct"), False),
]
NOTE_RATIO = ("hollow ring = no-eviction control (0%), the baseline of each method; error bars: standard "
              "error over questions (one trial) or standard deviation over trials")


def plot_acc_vs_jcorrect(records, tasks, max_tokens, path, plt):
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 3.9), squeeze=False, layout="constrained")
    colors = method_colors(records)
    for col, task in enumerate(tasks):
        ax = axes[0][col]
        labels = []  # (text, x, y, color), placed after all points are drawn
        for m, color in colors.items():
            pts = curve(records, task, m, lambda r: energy(r, "j_per_correct"), lambda r: r["acc"], use_se=True)
            if not pts:
                continue
            ax.errorbar([pt["x"] for pt in pts], [pt["y"] for pt in pts], yerr=[pt["err"] or 0 for pt in pts],
                        fmt="o", color=color, capsize=3, ls="none", label=METHOD_LABELS.get(m, m))
            for pt in pts:
                if len(pt["xs"]) > 1:  # one faint point per trial
                    ax.scatter(pt["xs"], pt["ys"], s=9, color=color, alpha=0.3)
                labels.append(("no evict" if pt["control"] else str(pt["budget"]), pt["x"], pt["y"], color))
        place_labels(fig, ax, labels)
        ax.set_title(task_title(records, task), fontsize=9)
        ax.set_xlabel("energy per correct answer (J)")
        ax.grid(alpha=0.3)
        if col == 0:
            ax.set_ylabel("accuracy")
    axes[0][0].legend(fontsize=8)
    finish(fig, records, max_tokens, "points labeled by token budget; faint points: individual trials; error bars: "
           "standard error over questions (one trial) or standard deviation over trials", path, plt)


def plot_dense_vs_control(records, tasks, max_tokens, path, plt):
    metrics = [("Accuracy", lambda r: r["acc"]), ("Energy per correct answer (J)", lambda r: energy(r, "j_per_correct")),
               ("Generated tokens per rollout", lambda r: r["tokens"]), ("Time per question (s)", lambda r: r["time_per_question_s"])]
    fig, axes = plt.subplots(len(metrics), len(tasks), figsize=(4.2 * len(tasks), 2.6 * len(metrics)),
                             squeeze=False, layout="constrained")
    for col, task in enumerate(tasks):
        bars = [("dense", "Dense (HF)")] + [(m, f"{METHOD_LABELS.get(m, m)}\ncontrol") for m in method_colors(records)]
        for row, (name, get) in enumerate(metrics):
            ax = axes[row][col]
            for i, (m, label) in enumerate(bars):
                rs = [r for r in records if r["task"] == task and r["method"] == m and (m == "dense" or r["is_control"])
                      and get(r) is not None]
                if rs:
                    ax.bar(i, statistics.mean(get(r) for r in rs), color="k" if m == "dense" else f"C{i - 1}", alpha=0.8)
            ax.set_xticks(range(len(bars)))
            ax.set_xticklabels([b[1] for b in bars] if row == len(metrics) - 1 else [], fontsize=8)
            ax.grid(alpha=0.3, axis="y")
            if row == 0:
                ax.set_title(task_title(records, task), fontsize=9)
            if col == 0:
                ax.set_ylabel(name)
    finish(fig, records, max_tokens, "dense (HF DynamicCache) is a different implementation: it is only compared "
           "with the controls (budget = max_tokens, never evicts), which are the baselines elsewhere", path, plt)


IMPL_ORDER = ("baseline", "nosync", "cudagraph")
IMPL_SHADES = {"baseline": "#bdbdbd", "nosync": "#757575", "cudagraph": "#212121"}


def plot_opt_comparison(records, tasks, max_tokens, path, plt):
    """Bars per eviction config (method and budget), one bar per impl, for the configs that at
    least two impls share. Dense is left out (a different implementation)."""
    metrics = [("Accuracy", lambda r: r["acc"]),
               ("Energy per correct answer (J)", lambda r: energy(r, "j_per_correct")),
               ("Energy per token (J)", lambda r: energy(r, "j_per_token")),
               ("Time per question (s)", lambda r: r["time_per_question_s"]),
               ("Generated tokens per rollout", lambda r: r["tokens"]),
               ("Average GPU power (W)", lambda r: energy(r, "avg_power_w"))]
    impls = sorted({r["impl"] for r in records}, key=lambda i: IMPL_ORDER.index(i) if i in IMPL_ORDER else len(IMPL_ORDER))
    fig, axes = plt.subplots(len(metrics), len(tasks), figsize=(4.6 * len(tasks), 2.5 * len(metrics)),
                             squeeze=False, layout="constrained")
    for col, task in enumerate(tasks):
        rs = [r for r in records if r["task"] == task and r["method"] != "dense"]
        configs = sorted({(r["method"], r["budget"]) for r in rs if len({x["impl"] for x in rs
                          if (x["method"], x["budget"]) == (r["method"], r["budget"])}) > 1},
                         key=lambda c: (list(METHOD_LABELS).index(c[0]) if c[0] in METHOD_LABELS else len(METHOD_LABELS), c[1]))
        labels = [f"{METHOD_LABELS.get(m, m)}\n{'no evict' if b >= max_tokens else b}" for m, b in configs]
        width = 0.8 / max(len(impls), 1)
        for row, (name, get) in enumerate(metrics):
            ax = axes[row][col]
            for k, impl in enumerate(impls):
                for i, (m, b) in enumerate(configs):
                    vals = [r for r in rs if r["impl"] == impl and (r["method"], r["budget"]) == (m, b) and get(r) is not None]
                    if vals:
                        ax.bar(i + (k - (len(impls) - 1) / 2) * width, statistics.mean(get(r) for r in vals), width,
                               color=IMPL_SHADES.get(impl, f"C{k}"), label=impl if i == 0 else None)
            ax.set_xticks(range(len(configs)))
            ax.set_xticklabels(labels if row == len(metrics) - 1 else [], fontsize=7)
            ax.grid(alpha=0.3, axis="y")
            if row == 0:
                ax.set_title(task_title(records, task), fontsize=9)
            if col == 0:
                ax.set_ylabel(name, fontsize=8)
    axes[0][0].legend(fontsize=8)
    finish(fig, records, max_tokens, "same configs, three decode loops: baseline is VaSE's, nosync removes "
           "per-step synchronizations, cudagraph also replays the step from a CUDA graph", path, plt)


def main(argv=None):
    args = parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = load_results(args.results)
    if not records:
        raise SystemExit(f"no finished configs under {', '.join(args.results)}")
    if not any(r["impl"] == args.impl for r in records):
        raise SystemExit(f"no configs of impl {args.impl!r} (found {sorted({r['impl'] for r in records})}); use --impl")
    out = args.out or os.path.join(args.results[0], "figures")
    os.makedirs(out, exist_ok=True)

    groups = defaultdict(list)
    for r in records:
        groups[group_key(r)].append(r)
    for key, rs in sorted(groups.items()):
        if key[3] != args.impl:
            continue
        max_tokens = key[1]
        tasks = sorted({r["task"] for r in rs})
        prefix = os.path.join(out, group_name(key, "__"))
        siblings = [r for r in records if group_key(r)[:3] == key[:3]]  # the same sweep under every impl
        have_ratio = any(r["eviction_ratio"] is not None for r in rs)
        if have_ratio:
            plot_vs_ratio(rs, tasks, max_tokens, prefix + "__acc_vs_ratio.png", plt, [ACCURACY], NOTE_RATIO)
        if have_ratio and any(r["energy"] for r in rs):
            plot_vs_ratio(rs, tasks, max_tokens, prefix + "__jcorrect_vs_ratio.png", plt, [J_PER_CORRECT], NOTE_RATIO)
            plot_acc_vs_jcorrect(rs, tasks, max_tokens, prefix + "__acc_vs_jcorrect.png", plt)
            plot_vs_ratio(rs, tasks, max_tokens, prefix + "__key_metrics.png", plt, KEY_METRICS, NOTE_RATIO)
            plot_vs_ratio(rs, tasks, max_tokens, prefix + "__rollout_use.png", plt, ROLLOUT_USE, NOTE_RATIO)
            if any(r["method"] == "dense" for r in rs) and any(r["is_control"] for r in rs):
                plot_dense_vs_control(rs, tasks, max_tokens, prefix + "__dense_vs_control.png", plt)
        if not have_ratio:
            print(f"{group_name(key, ' ')}: no figures; the eviction ratio needs runs made with --zeus")
            continue
        if len({r["impl"] for r in siblings}) > 1 and any(r["energy"] for r in siblings):
            plot_opt_comparison(siblings, tasks, max_tokens, prefix + "__opt_comparison.png", plt)
        print(f"{group_name(key, ' ')}: {len(rs)} configs, tasks {tasks} -> {prefix}__*.png")


if __name__ == "__main__":
    main()
