"""Turn result files into tables.

    python summarize.py results/*.jsonl

Tables: (1) accuracy and energy, (2) accuracy by group (haystack size for
planted facts, difficulty level for MATH-500), (3) generation and lengths,
(4) GPU resources per phase, (5) profiler breakdown, read from the
<file>.profile.json written next to each result file.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load(path: Path):
    rows, errs = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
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


def pct(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return values[min(len(values) - 1, int(q * len(values)))]


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def _read_profile(p: Path):
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    return None if "error" in d else d


def load_profile(path: Path):
    p = Path(str(path.with_suffix("")) + ".profile.json")
    return _read_profile(p) if p.exists() else None


def load_size_profiles(path: Path) -> dict:
    """Per-haystack-size profiles (<stem>.4k.profile.json ...), keyed '4k', '8k', ..."""
    out = {}
    stem = path.with_suffix("").name
    for p in path.parent.glob(f"{stem}.*k.profile.json"):
        label = p.name[len(stem) + 1:].split(".")[0]
        d = _read_profile(p)
        if d:
            out[label] = d
    return dict(sorted(out.items(), key=lambda kv: int(kv[0][:-1])))


def summarize(path: Path):
    rows, errs = load(path)
    if not rows:
        return None
    run = rows[0]["run"]
    n = len(rows)
    right = sum(r["correct"] for r in rows)
    acc = right / n
    energy = [r.get("energy_total_j") for r in rows]

    # energy per correct answer: the project's headline metric
    # only trust it when every row was metered, else missing rows would deflate it
    metered = all(e is not None for e in energy)
    total_j = sum(e for e in energy if e is not None)
    j_per_correct = total_j / right if (right and total_j and metered) else None

    gen = run.get("mode") == "generate"
    new_tok = [r.get("new_tokens") or 0 for r in rows]
    prompt_tok = [r.get("prompt_tokens") or 0 for r in rows]
    total_tok = sum(prompt_tok) + sum(new_tok)
    dec_s = sum(r.get("decode_s") or 0 for r in rows)
    secs = sum((r.get("prefill_s") or 0) + (r.get("decode_s") or 0) for r in rows)

    # groups: haystack size for planted facts, difficulty level for MATH-500
    if rows[0].get("target_len") is not None:
        gkey, glabel = "target_len", lambda g: f"{g // 1000}k"
    elif rows[0].get("level") is not None:
        gkey, glabel = "level", lambda g: f"L{g}"
    else:
        gkey, glabel = None, str
    groups = {}
    if gkey:
        for g in sorted({r[gkey] for r in rows}):
            sub = [r for r in rows if r[gkey] == g]
            groups[glabel(g)] = (sum(r["correct"] for r in sub), len(sub))

    # planted facts: depth 100% needles sit in the last prefill chunk, which is
    # always attended to whole, so they survive any budget. Report early apart.
    planted = [r for r in rows if r.get("depth") is not None]
    early = [r for r in planted if r["depth"] < 100]
    end = [r for r in planted if r["depth"] == 100]

    # repeats: coefficient of variation of energy per prompt
    cvs = [r["energy_total_j_std"] / r["energy_total_j"] for r in rows
           if r.get("energy_total_j_std") is not None and r.get("energy_total_j")]

    budget = run["budget"] if run.get("ratio") is None else f"ratio {run['ratio']}"
    return {
        "file": path.name,
        "setting": path.name.split("_gen")[0].split("_math")[0],
        "task": run.get("task", "?"),
        "policy": run["policy"],
        "budget": budget,
        "mode": run.get("mode", "?"),
        "n": n,
        "errs": errs,
        "acc": acc,
        # 95% interval half-width on accuracy (normal approximation)
        "acc_ci95": 1.96 * math.sqrt(acc * (1 - acc) / n),
        "n_early": len(early),
        "acc_early": (sum(r["correct"] for r in early) / len(early)) if early else None,
        "acc_end": (sum(r["correct"] for r in end) / len(end)) if end else None,
        "groups": groups,
        "group_name": gkey,
        "J/ans": mean(energy),
        "dynJ/ans": mean([r.get("energy_dynamic_j") for r in rows]),
        "prefillJ/ans": mean([r.get("energy_prefill_j") for r in rows]),
        "decodeJ/ans": mean([r.get("energy_decode_j") for r in rows]),
        "J/correct": j_per_correct,
        "J/tok": (total_j / total_tok) if (metered and total_tok) else None,
        "avg_W": (total_j / secs) if (metered and secs) else None,
        "energy_cv": mean(cvs),
        "reps": rows[0].get("reps", 1),
        "batch": run.get("batch_size", 1),
        "out_len": mean(new_tok) if gen else None,
        "out_p90": pct(new_tok, 0.9) if gen else None,
        "out_max": max(new_tok) if gen else None,
        "prompt_mean": mean(prompt_tok),
        "prompt_max": max(prompt_tok),
        "truncated": sum(1 for r in rows if r.get("truncated")),
        "tok/s": (sum(new_tok) / dec_s) if (gen and dec_s) else None,
        "cap%": (sum(1 for r in rows if r.get("hit_cap")) / n) if gen else None,
        "unparsed": sum(1 for r in rows if not r.get("pred")) if gen else None,
        "peakKV": mean([r.get("peak_kv_tokens") for r in rows]),
        "KV MB": mean([r.get("final_kv_mb") for r in rows]),
        "peak_gpu_mb": max([r.get("peak_gpu_mb") or 0 for r in rows]) or None,
        "weights_mb": run.get("weights_mb"),
        "util_prefill": mean([r.get("gpu_util_prefill") for r in rows]),
        "util_decode": mean([r.get("gpu_util_decode") for r in rows]),
        "memutil_prefill": mean([r.get("mem_util_prefill") for r in rows]),
        "memutil_decode": mean([r.get("mem_util_decode") for r in rows]),
        "W_prefill": mean([r.get("power_prefill_w") for r in rows]),
        "W_decode": mean([r.get("power_decode_w") for r in rows]),
        "W_max": max([r.get("power_max_w") or 0 for r in rows]) or None,
        "clock_decode": mean([r.get("sm_clock_decode_mhz") for r in rows]),
        "evicted": mean([r.get("evicted") for r in rows]),
        "stale": mean([r.get("mean_staleness") for r in rows]),
        "unused%": mean([r.get("never_used_share") for r in rows]),
        "prefill_s": mean([r.get("prefill_s") for r in rows]),
        "decode_s": mean([r.get("decode_s") for r in rows]),
        "evict_s": mean([r.get("evict_s") for r in rows]),
        "profile": load_profile(path),
        "size_profiles": load_size_profiles(path),
    }


def table(title, cols, out, note=None):
    """cols: list of (header, width, fn(s) -> str)."""
    head = f"{'setting':22s} " + " ".join(f"{h:>{w}s}" for h, w, _ in cols)
    print(f"\n{title}\n{head}\n{'-' * len(head)}")
    for s in out:
        print(f"{s['setting'][:22]:22s} " + " ".join(f"{fn(s):>{w}s}" for _, w, fn in cols))
    if note:
        print(note)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    args = p.parse_args()

    out = [s for s in (summarize(Path(f)) for f in args.files) if s]
    if not out:
        print("no usable rows")
        return

    table("ACCURACY AND ENERGY", [
        ("budget", 10, lambda s: str(s["budget"])[:10]),
        ("n", 4, lambda s: str(s["n"])),
        ("err", 3, lambda s: str(s["errs"])),
        ("acc", 6, lambda s: f"{s['acc']:.3f}"),
        ("±95%", 6, lambda s: f"{s['acc_ci95']:.3f}"),
        ("J/ans", 8, lambda s: fmt(s["J/ans"])),
        ("prefJ", 8, lambda s: fmt(s["prefillJ/ans"])),
        ("decJ", 8, lambda s: fmt(s["decodeJ/ans"])),
        ("dynJ", 8, lambda s: fmt(s["dynJ/ans"])),
        ("J/corr", 8, lambda s: fmt(s["J/correct"])),
        ("J/tok", 7, lambda s: fmt(s["J/tok"], 3)),
        ("avg W", 6, lambda s: fmt(s["avg_W"])),
        ("reps", 4, lambda s: str(s["reps"])),
        ("bs", 3, lambda s: str(s["batch"])),
        ("E cv", 6, lambda s: fmt(None if s["energy_cv"] is None else 100 * s["energy_cv"]) + ("%" if s["energy_cv"] is not None else "")),
    ], out, "J/corr = total joules / number correct. prefJ/decJ split J/ans into prefill and\n"
            "decode. ±95% is the accuracy interval half-width. E cv is the run-to-run spread\n"
            "of energy per prompt (std/mean) when --repeat > 1.")

    grouped = [s for s in out if s["groups"]]
    if grouped:
        labels = sorted({g for s in grouped for g in s["groups"]},
                        key=lambda x: (len(x), x))
        cols = [(g, 7, (lambda g: lambda s: (lambda c: f"{c[0]}/{c[1]}" if c[1] else "-")(
            s["groups"].get(g, (0, 0))))(g)) for g in labels]
        if any(s["n_early"] for s in grouped):
            cols = [("early", 6, lambda s: fmt(s["acc_early"], 3)),
                    ("end", 6, lambda s: fmt(s["acc_end"], 3))] + cols
        table("ACCURACY BY GROUP (correct/total)", cols, grouped,
              "Planted facts: haystack size; early = needles at 0-80% depth, the real test.\n"
              "MATH-500: difficulty level 1 (easy) to 5 (hard).")

    table("GENERATION AND LENGTHS", [
        ("tok/s", 6, lambda s: fmt(s["tok/s"])),
        ("out", 6, lambda s: fmt(s["out_len"], 0)),
        ("p90", 5, lambda s: fmt(s["out_p90"], 0)),
        ("max", 5, lambda s: fmt(s["out_max"], 0)),
        ("cap%", 5, lambda s: fmt(None if s["cap%"] is None else 100 * s["cap%"])),
        ("unpars", 6, lambda s: "-" if s["unparsed"] is None else str(s["unparsed"])),
        ("prompt", 7, lambda s: fmt(s["prompt_mean"], 0)),
        ("p.max", 6, lambda s: str(s["prompt_max"])),
        ("trunc", 5, lambda s: str(s["truncated"])),
        ("peakKV", 7, lambda s: fmt(s["peakKV"], 0)),
        ("KV MB", 7, lambda s: fmt(s["KV MB"])),
        ("evict", 8, lambda s: fmt(s["evicted"], 0)),
        ("unused", 6, lambda s: fmt(s["unused%"], 3)),
    ], out, "out/p90/max: output tokens. cap% hit --max_new_tokens. prompt/p.max: prompt tokens;\n"
            "trunc: prompts cut to --max_len. KV MB: cache held at the end.")

    table("GPU RESOURCES (NVML, mean over prompts)", [
        ("util pf", 7, lambda s: fmt(s["util_prefill"], 0)),
        ("util dec", 8, lambda s: fmt(s["util_decode"], 0)),
        ("mem% pf", 7, lambda s: fmt(s["memutil_prefill"], 0)),
        ("mem% dec", 8, lambda s: fmt(s["memutil_decode"], 0)),
        ("W pf", 6, lambda s: fmt(s["W_prefill"], 0)),
        ("W dec", 6, lambda s: fmt(s["W_decode"], 0)),
        ("W max", 6, lambda s: fmt(s["W_max"], 0)),
        ("MHz dec", 7, lambda s: fmt(s["clock_decode"], 0)),
        ("peak MB", 8, lambda s: fmt(s["peak_gpu_mb"], 0)),
        ("weights", 8, lambda s: fmt(s["weights_mb"], 0)),
    ], out, "util = % of time a kernel ran; mem% = % of time the memory controller was busy.\n"
            "High util + low mem% = compute/launch-bound; high mem% = memory-bound.\n"
            "peak MB = most GPU memory allocated (weights + KV + temporaries).")

    prof = [s for s in out if s["profile"]]
    if prof:
        def share(s, phase, part):
            r = s["profile"]["regions"].get(f"{phase}/{part}")
            return "-" if not r or r.get("share") is None else f"{100 * r['share']:.0f}%"
        table("PROFILE (one untimed prompt per setting; decode time shares)", [
            ("busy", 5, lambda s: fmt(None if s["profile"].get("gpu_busy") is None else 100 * s["profile"]["gpu_busy"], 0)),
            ("ms/tok", 7, lambda s: fmt(s["profile"].get("decode_ms_per_token"))),
            ("sync/tok", 8, lambda s: fmt(s["profile"].get("syncs_per_decode_token"))),
            ("launch", 8, lambda s: str(s["profile"].get("kernel_launches"))),
            ("attn", 5, lambda s: share(s, "decode", "attention")),
            ("track", 5, lambda s: share(s, "decode", "lru_track")),
            ("evict", 5, lambda s: share(s, "decode", "evict")),
            ("mlp", 5, lambda s: share(s, "decode", "out_mlp")),
            ("qkv", 5, lambda s: share(s, "decode", "qkv")),
            ("append", 6, lambda s: share(s, "decode", "kv_append")),
        ], prof, "busy = % of wall time the GPU ran kernels. Shares split decode GPU time across\n"
                 "parts of each layer: attention, LRU tracking, eviction, MLP, projections, cache append.\n"
                 "Full tables: <file>.profile.txt.")

    sized = [s for s in out if s["size_profiles"]]
    if sized:
        def pshare(d, part):
            r = d["regions"].get(f"prefill/{part}")
            return "-" if not r or r.get("share") is None else f"{100 * r['share']:.0f}%"
        head = (f"\n{'PROFILE BY HAYSTACK SIZE (prefill time shares, one untimed prompt each)'}\n"
                f"{'setting':22s} {'size':>5s} {'busy':>5s} {'syncs':>6s} {'launch':>8s} "
                f"{'attn':>5s} {'track':>5s} {'evict':>5s} {'mlp':>5s} {'qkv':>5s} {'prefill s':>9s}")
        print(head)
        print("-" * len(head.splitlines()[-1]))
        for s in sized:
            for label, d in s["size_profiles"].items():
                busy = d.get("gpu_busy")
                print(f"{s['setting'][:22]:22s} {label:>5s} "
                      f"{fmt(None if busy is None else 100 * busy, 0):>5s} "
                      f"{str(d.get('syncs')):>6s} {str(d.get('kernel_launches')):>8s} "
                      f"{pshare(d, 'attention'):>5s} {pshare(d, 'lru_track'):>5s} "
                      f"{pshare(d, 'evict'):>5s} {pshare(d, 'out_mlp'):>5s} {pshare(d, 'qkv'):>5s} "
                      f"{fmt(d.get('prefill_s')):>9s}")
        print("syncs and launch are totals for the whole prompt. Shares split prefill GPU time\n"
              "across the parts of each layer. Full tables: <file>.<size>.profile.txt.")


if __name__ == "__main__":
    main()
