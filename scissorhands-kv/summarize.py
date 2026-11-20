#!/usr/bin/env python3
"""Summarise one or more result .jsonl files in the official LongBench v2 breakdown.

usage: uv run python summarize.py results/*.jsonl
       uv run python summarize.py --expect 503 results/*.jsonl   # exit 1 unless every file has 503 usable rows
"""
import argparse
import json
import sys


def load_rows(path):
    """All parseable rows; a line cut off by a kill is skipped."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def peak_cache_mb(r):
    """Most memory the cache held. Older rows only recorded tokens, so their stored queries aren't counted."""
    if r.get("peak_cache_mb") is not None:
        return r["peak_cache_mb"]
    return r["full_kv_mb"] * r["peak_kv_tokens_per_head"] / (r["prompt_tokens"] + r["new_tokens"])


def summarize(path):
    all_rows = load_rows(path)
    if not all_rows:
        return None
    # Failed rows (e.g. OOM) have no answer: report them, don't score them as wrong.
    rows = [r for r in all_rows if not r.get("error")]

    def acc(f):
        sel = [r for r in rows if f(r)]
        return (100 * sum(r["judge"] for r in sel) / len(sel), len(sel)) if sel else (float("nan"), 0)

    ok = [r for r in rows if r.get("full_kv_mb")]
    mean = lambda k: sum(r[k] for r in ok) / max(1, len(ok))
    if all(r.get("peak_cache_mb") is not None for r in ok):
        # Bytes a full cache would hold / most bytes this cache held, including stored queries
        # and however the budget is split across layers.
        kv_ratio = sum(r["full_kv_mb"] for r in ok) / max(1e-9, sum(r["peak_cache_mb"] for r in ok))
    else:
        kv_ratio = (sum(r["prompt_tokens"] + r["new_tokens"] for r in ok)
                    / max(1, sum(r["peak_kv_tokens_per_head"] for r in ok)))
    out = {
        "file": path,
        "n": len(rows),
        "errors": len(all_rows) - len(rows),
        "overall": acc(lambda r: True),
        "easy": acc(lambda r: r.get("difficulty") == "easy"),
        "hard": acc(lambda r: r.get("difficulty") == "hard"),
        "short": acc(lambda r: r.get("length") == "short"),
        "medium": acc(lambda r: r.get("length") == "medium"),
        "long": acc(lambda r: r.get("length") == "long"),
        "no_answer": sum(r["pred"] is None for r in rows),
        "kv_ratio": kv_ratio,
        "kv_mb": sum(peak_cache_mb(r) for r in ok) / max(1, len(ok)),
        "peak_gpu_mb": max((r.get("peak_gpu_mb", 0) for r in ok), default=0),
        "sec_per_ex": mean("prefill_s") + mean("decode_s"),
    }
    en = [r for r in ok if r.get("energy_total_j") is not None]
    if en:
        out["j_per_ans"] = sum(r["energy_total_j"] for r in en) / len(en)
        dyn = [r["energy_dynamic_j"] for r in en if r.get("energy_dynamic_j") is not None]
        out["dyn_j_per_ans"] = sum(dyn) / len(dyn) if dyn else float("nan")
        out["mj_per_tok"] = 1000 * sum(r["energy_per_token_j"] for r in en) / len(en)
        out["wh_total"] = sum(r["energy_total_j"] for r in en) / 3600
    return out


def incomplete(paths, expect):
    """[(path, usable rows)] for the files with fewer than `expect` different usable questions."""
    short = []
    for p in paths:
        try:
            have = len({r["_id"] for r in load_rows(p) if not r.get("error")})
        except FileNotFoundError:
            have = 0
        if have < expect:
            short.append((p, have))
    return short


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--expect", type=int, default=None,
                    help="don't summarise: exit 1 unless every file has this many usable rows")
    a = ap.parse_args()
    if a.expect is not None:
        short = incomplete(a.paths, a.expect)
        for p, have in short:
            print(f"incomplete: {p} has {have} of {a.expect} usable rows")
        return 1 if short else 0

    cols = ["overall", "easy", "hard", "short", "medium", "long"]
    print(f"{'file':40s} {'n':>4s} " + " ".join(f"{c:>8s}" for c in cols) +
          f" {'errs':>5s} {'noans':>6s} {'KVx':>6s} {'KV MB':>7s} {'peakGPU':>8s} {'s/ex':>6s}"
          f" {'J/ans':>7s} {'dynJ/ans':>8s} {'mJ/tok':>7s} {'Wh':>6s}")
    for p in a.paths:
        s = summarize(p)
        if not s:
            continue
        print(f"{p[-40:]:40s} {s['n']:4d} " + " ".join(f"{s[c][0]:8.1f}" for c in cols) +
              f" {s['errors']:5d} {s['no_answer']:6d} {s['kv_ratio']:6.2f} {s['kv_mb']:7.0f} {s['peak_gpu_mb']:8.0f} {s['sec_per_ex']:6.1f}"
              + (f" {s['j_per_ans']:7.0f} {s['dyn_j_per_ans']:8.0f} {s['mj_per_tok']:7.2f} {s['wh_total']:6.1f}"
                 if "j_per_ans" in s else f" {'-':>7s} {'-':>8s} {'-':>7s} {'-':>6s}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
