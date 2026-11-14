"""Turn result files into one table.

    python summarize.py results/*.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path):
    rows, errs = [], 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "error" in r:
            errs += 1
        else:
            rows.append(r)
    return rows, errs


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def summarize(path: Path):
    rows, errs = load(path)
    if not rows:
        return None
    n = len(rows)
    right = sum(r["correct"] for r in rows)
    energy = [r.get("energy_total_j") for r in rows]
    dynamic = [r.get("energy_dynamic_j") for r in rows]

    # energy per correct answer: the project's headline metric
    total_j = sum(e for e in energy if e is not None)
    j_per_correct = total_j / right if right and total_j else None

    return {
        "file": path.name,
        "policy": rows[0]["run"]["policy"],
        "budget": rows[0]["run"]["budget"] if rows[0]["run"]["ratio"] is None
                  else f"ratio {rows[0]['run']['ratio']}",
        "n": n,
        "errs": errs,
        "acc": right / n,
        "J/ans": mean(energy),
        "dynJ/ans": mean(dynamic),
        "J/correct": j_per_correct,
        "peakKV": mean([r.get("peak_kv_tokens") for r in rows]),
        "KV MB": mean([r.get("final_kv_mb") for r in rows]),
        "evicted": mean([r.get("evicted") for r in rows]),
        "stale": mean([r.get("mean_staleness") for r in rows]),
        "unused%": mean([r.get("never_used_share") for r in rows]),
        "prefill_s": mean([r.get("prefill_s") for r in rows]),
        "evict_s": mean([r.get("evict_s") for r in rows]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    args = p.parse_args()

    out = [s for s in (summarize(Path(f)) for f in args.files) if s]
    if not out:
        print("no usable rows")
        return

    head = (f"{'file':28s} {'policy':8s} {'budget':10s} {'n':>4s} {'err':>4s} "
            f"{'acc':>6s} {'J/ans':>8s} {'dynJ':>8s} {'J/corr':>8s} "
            f"{'peakKV':>7s} {'KV MB':>7s} {'evict':>8s} {'stale':>7s} {'unused':>7s}")
    print(head)
    print("-" * len(head))
    for s in out:
        print(f"{s['file'][:28]:28s} {s['policy']:8s} {str(s['budget'])[:10]:10s} "
              f"{s['n']:4d} {s['errs']:4d} {s['acc']:6.3f} "
              f"{fmt(s['J/ans']):>8s} {fmt(s['dynJ/ans']):>8s} {fmt(s['J/correct']):>8s} "
              f"{fmt(s['peakKV'], 0):>7s} {fmt(s['KV MB']):>7s} "
              f"{fmt(s['evicted'], 0):>8s} {fmt(s['stale'], 0):>7s} "
              f"{fmt(s['unused%'], 3):>7s}")

    print("\nJ/corr is energy per correct answer: total joules / number correct.")
    print("stale is mean steps since last use at eviction; unused is the share of")
    print("evicted tokens never attended to after they arrived.")


if __name__ == "__main__":
    main()
