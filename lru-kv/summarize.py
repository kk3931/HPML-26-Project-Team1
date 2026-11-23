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
    # only trust it when every row was metered, else missing rows would deflate it
    metered = all(e is not None for e in energy)
    total_j = sum(e for e in energy if e is not None)
    j_per_correct = total_j / right if (right and total_j and metered) else None

    # generation-side metrics: eviction can make the model talk longer, which is
    # why J/correct, not J/token, is the headline. Only meaningful in generate mode.
    gen = rows[0]["run"].get("mode") == "generate"
    new_tok = [r.get("new_tokens") or 0 for r in rows]
    total_tok = sum((r.get("prompt_tokens") or 0) + (r.get("new_tokens") or 0) for r in rows)
    dec_s = sum(r.get("decode_s") or 0 for r in rows)

    # planted facts: depth 100% needles sit in the last prefill chunk, which is
    # always attended to whole, so they survive any budget. Early needles are the
    # real test, so report them apart.
    planted = [r for r in rows if r.get("depth") is not None]
    early = [r for r in planted if r["depth"] < 100]
    end = [r for r in planted if r["depth"] == 100]

    return {
        "file": path.name,
        "policy": rows[0]["run"]["policy"],
        "n_early": len(early),
        "acc_early": (sum(r["correct"] for r in early) / len(early)) if early else None,
        "acc_end": (sum(r["correct"] for r in end) / len(end)) if end else None,
        "by_len": {L: (sum(r["correct"] for r in planted if r["target_len"] == L),
                       sum(1 for r in planted if r["target_len"] == L))
                   for L in sorted({r["target_len"] for r in planted})} if planted else {},
        "budget": rows[0]["run"]["budget"] if rows[0]["run"]["ratio"] is None
                  else f"ratio {rows[0]['run']['ratio']}",
        "mode": rows[0]["run"].get("mode", "?"),
        "n": n,
        "errs": errs,
        "acc": right / n,
        "J/ans": mean(energy),
        "dynJ/ans": mean(dynamic),
        "J/correct": j_per_correct,
        "J/tok": (total_j / total_tok) if (metered and total_tok) else None,
        "out_len": mean(new_tok) if gen else None,
        "tok/s": (sum(new_tok) / dec_s) if (gen and dec_s) else None,
        "cap%": (sum(1 for r in rows if r.get("hit_cap")) / n) if gen else None,
        "unparsed": sum(1 for r in rows if r.get("pred") == "") if gen else None,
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

    planted = [s for s in out if s["n_early"]]
    if planted:
        lens = sorted({L for s in planted for L in s["by_len"]})
        head = (f"\n{'file':28s} {'policy':8s} {'budget':10s} "
                f"{'early':>7s} {'end':>7s} " + " ".join(f"{L//1000:>5d}k" for L in lens))
        print(head)
        print("-" * len(head))
        for s in planted:
            cells = " ".join(f"{s['by_len'].get(L, (0, 0))[0]:>6d}" for L in lens)
            print(f"{s['file'][:28]:28s} {s['policy']:8s} {str(s['budget'])[:10]:10s} "
                  f"{s['acc_early']:7.3f} "
                  f"{(s['acc_end'] if s['acc_end'] is not None else float('nan')):7.3f} {cells}")
        print("\nearly = needles at 0-80% depth, the real test. end = 100% depth, which")
        print("sits in the last prefill chunk and survives any budget. Length columns")
        print("are correct answers out of the prompts of that haystack size.")

    head = (f"\n{'file':28s} {'mode':8s} {'J/tok':>8s} {'tok/s':>7s} "
            f"{'out_len':>8s} {'cap%':>6s} {'unparsed':>8s}")
    print(head)
    print("-" * len(head))
    for s in out:
        cap = None if s["cap%"] is None else 100 * s["cap%"]
        unparsed = "-" if s["unparsed"] is None else str(s["unparsed"])
        print(f"{s['file'][:28]:28s} {s['mode']:8s} {fmt(s['J/tok'], 3):>8s} "
              f"{fmt(s['tok/s']):>7s} {fmt(s['out_len']):>8s} {fmt(cap):>6s} {unparsed:>8s}")
    if any(s["mode"] != "generate" for s in out):
        print("choice mode does not decode, so tok/s, out_len and cap% are '-'.")
        print("Use --mode generate to see eviction lengthening outputs.")

    print("\nJ/corr is energy per correct answer: total joules / number correct.")
    print("stale is mean steps since last use at eviction; unused is the share of")
    print("evicted tokens never attended to after they arrived.")
    print("J/tok is total joules / (prompt + output tokens). tok/s is output tokens")
    print("per decode second. cap% is the share of answers cut off at --max_new_tokens.")


if __name__ == "__main__":
    main()
