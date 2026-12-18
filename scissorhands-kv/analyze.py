#!/usr/bin/env python3
"""Turn result files into decisions: each configuration against the full-cache baseline, on the same questions.

usage: uv run python analyze.py results/X_full.jsonl results/X_r2.jsonl results/X_r3.jsonl
The first file is the baseline unless --baseline says otherwise. Standard library only.

Verdict, for the change in accuracy against the --margin chosen up front:
  safe          the whole 95% CI is above -margin
  harmful       the whole 95% CI is below -margin
  inconclusive  anything else: these rows can't tell
"""
import argparse
import math
import os
import random
import re
import statistics as st
import sys
from collections import defaultdict

from summarize import load_rows

# depth and target_len exist only for make_planted.py questions; a breakdown no row has is skipped.
BREAKDOWNS = ("domain", "sub_domain", "difficulty", "length", "document", "depth", "target_len", "subject", "level")


# ---------------------------------------------------------------- statistics
def binom_two_sided(k, n, p=0.5):
    """Exact two-sided binomial test: total probability of outcomes no likelier than k."""
    if n == 0:
        return 1.0
    pmf = [math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(n + 1)]
    return min(1.0, sum(q for q in pmf if q <= pmf[k] * (1 + 1e-9)))


def mcnemar(lost, gained):
    """Exact McNemar test: only the questions whose right/wrong status changed carry information."""
    return binom_two_sided(lost, lost + gained)


def holm(pvalues):
    """Holm-adjusted p-values, in the input order."""
    m = len(pvalues)
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda j: pvalues[j])):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def bootstrap_ci(diffs, n_boot=10000, seed=0):
    """95% percentile CI for the mean of paired differences."""
    if not diffs:
        return float("nan"), float("nan")
    rng, n = random.Random(seed), len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))]


def verdict(ci_low, ci_high, margin):
    if ci_low > -margin:
        return "safe"
    if ci_high < -margin:
        return "harmful"
    return "inconclusive"


def softmax(logits):
    top = max(logits)
    exps = [math.exp(x - top) for x in logits]
    total = sum(exps)
    return [x / total for x in exps]


def kl_divergence(p, q):
    return sum(a * math.log(a / b) for a, b in zip(p, q) if a > 0)


# ---------------------------------------------------------------- comparisons
def usable(path):
    return {r["_id"]: r for r in load_rows(path) if not r.get("error")}


def is_truncated(row, max_len):
    """Older rows didn't record this; a truncated prompt has at least max_len tokens."""
    return row["truncated"] if "truncated" in row else row["prompt_tokens"] >= max_len


def original_pred(row):
    """The predicted option in its original LongBench letter: a --shuffle_choices row shows the options in
    `choice_order`, so 'B' there may be another file's 'D'."""
    order, pred = row.get("choice_order"), row.get("pred")
    return order["ABCD".index(pred)] if order and pred else pred


def original_logits(row):
    """A/B/C/D logits in the original option order (see original_pred)."""
    order, logits = row.get("choice_order"), row["choice_logits"]
    if not order:
        return logits
    out = [0.0] * 4
    for shown, original in enumerate(order):
        out["ABCD".index(original)] = logits[shown]
    return out


def compare(base, cfg, n_boot=10000, seed=0):
    """Paired accuracy and answer stability on the questions present in both {id: row} dicts."""
    ids = sorted(base.keys() & cfg.keys())
    lost = sum(base[i]["judge"] and not cfg[i]["judge"] for i in ids)
    gained = sum(cfg[i]["judge"] and not base[i]["judge"] for i in ids)
    n = len(ids)
    low, high = bootstrap_ci([100.0 * (cfg[i]["judge"] - base[i]["judge"]) for i in ids], n_boot, seed)

    def change_rate(judge):
        sel = [i for i in ids if bool(base[i]["judge"]) == judge]
        return 100 * sum(original_pred(base[i]) != original_pred(cfg[i]) for i in sel) / len(sel) if sel else float("nan")

    return {"n": n,
            "base_acc": 100 * sum(base[i]["judge"] for i in ids) / n if n else float("nan"),
            "acc": 100 * sum(cfg[i]["judge"] for i in ids) / n if n else float("nan"),
            "delta": 100 * (gained - lost) / n if n else float("nan"),
            "ci": (low, high), "lost": lost, "gained": gained, "p": mcnemar(lost, gained),
            "changed": sum(original_pred(base[i]) != original_pred(cfg[i]) for i in ids),
            "changed_when_right": change_rate(True), "changed_when_wrong": change_rate(False)}


def seconds(r):
    return r["prefill_s"] + r["decode_s"]


def savings(base, cfg):
    """Percent saved on the shared questions. One idle power for every row, because each process
    restart measures its own and the differences would otherwise show up as energy changes."""
    ids = base.keys() & cfg.keys()
    if not ids:
        return {}
    out = {"time": 100 * (1 - sum(seconds(cfg[i]) for i in ids) / sum(seconds(base[i]) for i in ids)),
           "peak_gpu": 100 * (1 - max(cfg[i].get("peak_gpu_mb", 0) for i in ids)
                              / max(max(base[i].get("peak_gpu_mb", 0) for i in ids), 1e-9))}
    if not all(base[i].get("energy_total_j") is not None and cfg[i].get("energy_total_j") is not None for i in ids):
        return out
    out["energy"] = 100 * (1 - sum(cfg[i]["energy_total_j"] for i in ids) / sum(base[i]["energy_total_j"] for i in ids))
    idle = [r["gpu_idle_w"] for rows in (base, cfg) for r in rows.values() if r.get("gpu_idle_w") is not None]
    if idle:
        idle_w = st.median(idle)
        dynamic = lambda rows: sum(rows[i]["energy_total_j"] - idle_w * seconds(rows[i]) for i in ids)
        out["dynamic_energy"], out["idle_w"] = 100 * (1 - dynamic(cfg) / dynamic(base)), idle_w
    return out


def p_correct(row):
    """Probability on the right letter, from the A/B/C/D logits: a score out of 1 instead of right or wrong."""
    return softmax(row["choice_logits"])["ABCD".index(row["answer"])]


def soft_compare(base, cfg, n_boot=10000, seed=0):
    """Paired mean p(correct), in points out of 100. None if either side has no logits."""
    ids = sorted(i for i in base.keys() & cfg.keys() if base[i].get("choice_logits") and cfg[i].get("choice_logits"))
    if not ids:
        return None
    b = [100 * p_correct(base[i]) for i in ids]
    c = [100 * p_correct(cfg[i]) for i in ids]
    return {"n": len(ids), "base": sum(b) / len(b), "score": sum(c) / len(c),
            "delta": (sum(c) - sum(b)) / len(ids), "ci": bootstrap_ci([y - x for x, y in zip(b, c)], n_boot, seed)}


def logit_shift(base, cfg):
    """How far the answer distribution moved. Far more sensitive than right or wrong, because it
    also sees changes that don't flip the answer. None if the rows have no logits."""
    ids = [i for i in base.keys() & cfg.keys() if base[i].get("choice_logits") and cfg[i].get("choice_logits")]
    if not ids:
        return None

    def margin(logits):
        a, b = sorted(logits)[-2:]
        return b - a

    kl = [kl_divergence(softmax(original_logits(base[i])), softmax(original_logits(cfg[i]))) for i in ids]
    return {"n": len(ids), "mean_kl": sum(kl) / len(kl), "median_kl": st.median(kl),
            "base_margin": st.median(margin(base[i]["choice_logits"]) for i in ids),
            "margin": st.median(margin(cfg[i]["choice_logits"]) for i in ids)}


def reference_lines(rows):
    """Baseline accuracy against chance and against always answering the most common letter."""
    n = len(rows)
    correct = sum(r["judge"] for r in rows.values())
    counts = defaultdict(int)
    for r in rows.values():
        counts[r["answer"]] += 1
    letter = max(sorted(counts), key=counts.get)
    only_model = sum(r["judge"] and r["answer"] != letter for r in rows.values())
    only_letter = sum(not r["judge"] and r["answer"] == letter for r in rows.values())
    return {"n": n, "acc": 100 * correct / n, "p_chance": binom_two_sided(correct, n, 0.25), "letter": letter,
            "letter_acc": 100 * counts[letter] / n, "p_letter": mcnemar(only_letter, only_model)}


def group_value(row, field, max_len):
    if field == "document":
        return "truncated" if is_truncated(row, max_len) else "whole document"
    return row.get(field)


def breakdown(base, configs, field, max_len, n_boot=2000, seed=0):
    """[(group, config name, compare result, Holm p)]. One Holm family per breakdown, across every
    group and configuration, because that's how many chances there were to find something."""
    groups = defaultdict(set)
    for i, r in base.items():
        groups[group_value(r, field, max_len)].add(i)
    rows = []
    for g, ids in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        sub_base = {i: base[i] for i in ids}
        for name, cfg in configs.items():
            rows.append((g, name, compare(sub_base, cfg, n_boot, seed)))
    adjusted = holm([c["p"] for _, _, c in rows])
    return [(g, name, c, h) for (g, name, c), h in zip(rows, adjusted)]


# ---------------------------------------------------------------- report
def config_name(path, parts=1):
    """The last `parts` underscore-separated pieces of the file name: 'r5', or 'r5_random' with parts=2."""
    stem = re.sub(r"\.jsonl$", "", os.path.basename(path))
    return "_".join(stem.split("_")[-parts:])


def config_names(paths):
    """{path: name}, with names lengthened until they differ. 'X_r5_random.jsonl' and 'X_r20_random.jsonl'
    both end in 'random'; as dict keys one would silently replace the other."""
    paths = list(dict.fromkeys(paths))
    parts = {p: 1 for p in paths}
    while True:
        names = {p: config_name(p, parts[p]) for p in paths}
        clash = [p for p in paths if list(names.values()).count(names[p]) > 1
                 and parts[p] < len(os.path.basename(p).split("_"))]
        if not clash:
            return names
        for p in clash:
            parts[p] += 1


def report(base_name, base, configs, a):
    ref = reference_lines(base)
    print(f"Baseline {base_name}: {ref['acc']:.1f}% of {ref['n']} questions")
    # Chance and most-common-letter lines only mean something for A/B/C/D questions, not free-form
    # answers (eval_reasoning.py's MATH-500 / GSM8K rows).
    multiple_choice = all(r["answer"] in ("A", "B", "C", "D") for r in base.values())
    if multiple_choice:
        print(f"  vs 25% chance: p = {ref['p_chance']:.3f}")
        print(f"  vs always answering {ref['letter']} ({ref['letter_acc']:.1f}%): paired p = {ref['p_letter']:.3f}")
    if multiple_choice and (ref["p_chance"] >= 0.05 or ref["p_letter"] >= 0.05):
        print("  WARNING: the baseline isn't clearly above these reference lines, so accuracy has little "
              "room to show harm.")

    print(f"\nAccuracy (paired, margin {a.margin:g} points)")
    print(f"{'config':10s} {'n':>4s} {'acc':>6s} {'change':>7s} {'95% CI':>16s} {'lost':>5s} {'gained':>6s} "
          f"{'McNemar':>8s}  verdict")
    results = {}
    for name, cfg in configs.items():
        c = results[name] = compare(base, cfg, a.bootstraps, a.seed)
        ci = "{:+.1f} to {:+.1f}".format(*c["ci"])
        print(f"{name:10s} {c['n']:4d} {c['acc']:6.1f} {c['delta']:+7.1f} {ci:>16s} "
              f"{c['lost']:5d} {c['gained']:6d} {c['p']:8.3f}  {verdict(*c['ci'], a.margin)}")

    soft = {name: soft_compare(base, cfg, a.bootstraps, a.seed) for name, cfg in configs.items()}
    if any(soft.values()):
        print("\nMean p(correct), out of 100 (probability on the right letter; paired)")
        print(f"{'config':10s} {'n':>4s} {'base':>6s} {'score':>6s} {'change':>7s} {'95% CI':>16s}")
        for name, s in soft.items():
            if s:
                ci = "{:+.1f} to {:+.1f}".format(*s["ci"])
                print(f"{name:10s} {s['n']:4d} {s['base']:6.1f} {s['score']:6.1f} {s['delta']:+7.1f} {ci:>16s}")

    print("\nStability: answers changed compared with the baseline")
    print(f"{'config':10s} {'changed':>8s} {'share':>7s} {'if right':>9s} {'if wrong':>9s}")
    for name, c in results.items():
        share = 100 * c["changed"] / c["n"] if c["n"] else float("nan")
        print(f"{name:10s} {c['changed']:8d} {share:6.1f}% {c['changed_when_right']:8.1f}% {c['changed_when_wrong']:8.1f}%")

    shifts = {name: logit_shift(base, cfg) for name, cfg in configs.items()}
    if any(shifts.values()):
        print("\nAnswer distribution (from the A/B/C/D logits)")
        print(f"{'config':10s} {'n':>4s} {'mean KL':>8s} {'median KL':>10s} {'margin':>7s} {'baseline margin':>16s}")
        for name, s in shifts.items():
            if s:
                print(f"{name:10s} {s['n']:4d} {s['mean_kl']:8.4f} {s['median_kl']:10.4f} {s['margin']:7.2f} "
                      f"{s['base_margin']:16.2f}")

    print("\nSavings compared with the baseline")
    print(f"{'config':10s} {'time':>7s} {'energy':>7s} {'dynamic':>8s} {'peak GPU':>9s}")
    pct = lambda s, k, w: f"{s[k]:{w - 1}.1f}%" if k in s else f"{'-':>{w}s}"
    for name, cfg in configs.items():
        s = savings(base, cfg)
        print(f"{name:10s} {pct(s, 'time', 7)} {pct(s, 'energy', 7)} {pct(s, 'dynamic_energy', 8)} {pct(s, 'peak_gpu', 9)}")

    for field in BREAKDOWNS:
        if field != "document" and all(r.get(field) is None for r in base.values()):
            continue
        if field == "document" and all(r.get("task") for r in base.values()):
            continue  # reasoning rows have no document
        lines = breakdown(base, configs, field, a.max_len, seed=a.seed)
        print(f"\nBy {field}: change in points (lost/gained), {len(lines)} tests, Holm-corrected p")
        print(f"{'group':36s} {'n':>4s} {'base':>6s} {'config':>7s} {'change':>7s} {'lost':>5s} {'gained':>6s} "
              f"{'p':>6s} {'Holm p':>7s}")
        for g, name, c, h in lines:
            flag = "  <-- significant" if h < 0.05 else ""
            print(f"{str(g)[:36]:36s} {c['n']:4d} {c['base_acc']:6.1f} {name:>7s} {c['delta']:+7.1f} {c['lost']:5d} "
                  f"{c['gained']:6d} {c['p']:6.3f} {h:7.3f}{flag}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="result .jsonl files")
    ap.add_argument("--baseline", default=None, help="baseline file (default: the first path)")
    ap.add_argument("--margin", type=float, default=3.0, help="largest accuracy loss, in points, you'd accept")
    ap.add_argument("--max_len", type=int, default=32000, help="the runs' --max_len (only for older rows)")
    ap.add_argument("--bootstraps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    baseline = a.baseline or a.paths[0]
    base = usable(baseline)
    if not base:
        print(f"no usable rows in {baseline}", file=sys.stderr)
        return 1
    others = [p for p in a.paths if os.path.abspath(p) != os.path.abspath(baseline)]
    names = config_names(others)
    configs = {names[p]: usable(p) for p in names}
    if len(configs) != len(names):
        print("two result files share a name, so one would be dropped: rename one", file=sys.stderr)
        return 1
    report(config_name(baseline), base, configs, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
