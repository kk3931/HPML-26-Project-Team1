"""Plot the LRU sweep.

    python plot_results.py results/*_lim20.jsonl

Writes energy.png, memory.png and accuracy.png next to the results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path: Path):
    """One summary dict per results file."""
    rows = [json.loads(l) for l in path.read_text().splitlines()
            if l.strip() and "error" not in l]
    if not rows:
        return None
    run = rows[0]["run"]
    n = len(rows)

    def mean(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    return {
        "policy": run["policy"],
        "closed_book": run.get("closed_book", False),
        # full cache has no budget, so plot it at the prompt length
        "budget": mean("budget") or mean("prompt_tokens"),
        "is_full": run["budget"] == "none" and run["ratio"] is None,
        "acc": sum(r["correct"] for r in rows) / n,
        "n": n,
        "energy": mean("energy_total_j"),
        "dynamic": mean("energy_dynamic_j"),
        "kv_mb": mean("final_kv_mb"),
        "stale": mean("mean_staleness"),
    }


def line(ax, runs, key, label):
    """One line per policy, sorted by budget."""
    for policy in sorted({r["policy"] for r in runs}):
        pts = sorted([(r["budget"], r[key]) for r in runs
                      if r["policy"] == policy and r[key] is not None])
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker="o", label=policy)
    ax.set_xlabel("KV cache budget (tokens per head)")
    ax.set_ylabel(label)
    if len({r["policy"] for r in runs}) > 1:
        ax.legend()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--outdir", default="results")
    args = p.parse_args()

    all_runs = [r for r in (load(Path(f)) for f in args.files) if r]
    runs = [r for r in all_runs if not r["closed_book"]]
    closed = next((r for r in all_runs if r["closed_book"]), None)
    out = Path(args.outdir)

    # --- energy
    fig, ax = plt.subplots(figsize=(5, 3.5))
    line(ax, runs, "dynamic", "dynamic energy per answer (J)")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out / "energy.png", dpi=150)

    # --- memory
    fig, ax = plt.subplots(figsize=(5, 3.5))
    line(ax, runs, "kv_mb", "KV cache (MB)")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out / "memory.png", dpi=150)

    # --- accuracy, with the two reference lines that make it readable
    fig, ax = plt.subplots(figsize=(5, 3.5))
    line(ax, runs, "acc", "accuracy")
    if closed:
        ax.axhline(closed["acc"], linestyle="--", color="gray")
        ax.text(ax.get_xlim()[1], closed["acc"], " closed book",
                va="center", fontsize=8, color="gray")
    ax.axhline(0.25, linestyle=":", color="gray")
    ax.text(ax.get_xlim()[1], 0.25, " chance", va="center",
            fontsize=8, color="gray")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out / "accuracy.png", dpi=150)

    print(f"wrote {out}/energy.png, {out}/memory.png, {out}/accuracy.png")

    # --- numbers for the writeup
    full = next((r for r in runs if r["is_full"]), None)
    if full:
        tightest = min(runs, key=lambda r: r["budget"])
        print(f"\nfull cache:  {full['dynamic']:.0f} J, {full['kv_mb']:.0f} MB, "
              f"acc {full['acc']:.3f}")
        print(f"tightest:    {tightest['dynamic']:.0f} J, {tightest['kv_mb']:.0f} MB, "
              f"acc {tightest['acc']:.3f}")
        print(f"energy saved: {100 * (1 - tightest['dynamic'] / full['dynamic']):.0f}%")
        print(f"memory saved: {100 * (1 - tightest['kv_mb'] / full['kv_mb']):.0f}%")
    if closed:
        print(f"closed book: acc {closed['acc']:.3f} on n={closed['n']}")


if __name__ == "__main__":
    main()