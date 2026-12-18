"""Figures from a sweep's combined.csv: one folder per metric, one plot per task.

    python sweeps/plot_results.py sweeps/results/qwen3_0.6b
"""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "qwen3_0.6b")
rows = list(csv.DictReader(open(os.path.join(ROOT, "combined.csv"))))
# Total (raw) GPU energy per correct answer: one answer per question, so J per answer / accuracy.
for r in rows:
    try:
        r["j_per_correct"] = str(float(r["j_per_answer"]) / float(r["accuracy"])) if float(r["accuracy"]) > 0 else ""
    except ValueError:
        r["j_per_correct"] = ""
NAMES = {"range_sink_sample_attn": "VASE-ATTNV (range_sink_sample_attn)", "cur_resample_gauss": "VASE-DKV (cur_resample_gauss)",
         "attn": "SnapKV (attn)", "scissorhands": "Scissorhands (scissorhands-kv)", "random": "random (scissorhands-kv)", "recent": "recent window (scissorhands-kv)", "lru": "LRU (lru-kv)", "lru_pq": "LRU + pooling (lru-kv)", "attn_rkv": "R-KV (attn_rkv)", "cur_fixed_gauss": "CurDKV (cur_fixed_gauss)", "h2o": "H2O (vLLM)"}
STYLE = {"range_sink_sample_attn": ("tab:red", "o", "-"), "cur_resample_gauss": ("tab:orange", "s", "-"),
         "attn": ("tab:blue", "^", "--"), "attn_rkv": ("tab:green", "v", "--"), "cur_fixed_gauss": ("tab:purple", "D", "--"),
         "h2o": ("black", "x", ":"),
         "scissorhands": ("tab:brown", "P", "-."), "random": ("tab:pink", "*", "-."), "recent": ("tab:cyan", "<", "-."),
         "lru": ("tab:olive", "h", (0, (3, 1, 1, 1))), "lru_pq": ("tab:gray", "8", (0, (3, 1, 1, 1)))}
METRICS = [("accuracy", "accuracy (%)", 1 * 100, False), ("s_per_answer", "seconds per answer", 1, True),
           ("j_per_correct", "GPU J per correct answer (total)", 1, True),
           ("avg_generated_tokens", "avg generated tokens per answer", 1, False),
           ("truncated_pct", "answers that hit the token cap (%)", 1, False),
           ("evicted_pct", "KV entries evicted (%)", 1, False)]
TITLE = {"math500": "MATH-500 (500 questions)", "gpqa": "GPQA (198 questions)", "aime26": "AIME 2026 (30 questions)",
         "planted": "Needle in a haystack (planted, 120 questions)"}
SIZE = {"math500": 500, "gpqa": 198, "aime26": 30, "planted": 120}
SH = ("scissorhands", "random", "recent", "lru", "lru_pq")  # harnesses whose no-eviction run is method "full"
CTRL = {"math500": 8192, "gpqa": 8192, "aime26": 8192, "planted": 40960}

def num(r, k):
    try:
        return float(r[k])
    except (ValueError, KeyError):
        return None

FOLDER = {"accuracy": "accuracy", "s_per_answer": "seconds_per_answer", "j_per_correct": "j_per_correct",
          "avg_generated_tokens": "avg_generated_tokens", "truncated_pct": "hit_cap", "evicted_pct": "evicted"}

for key, label, scale, log in METRICS:
    os.makedirs(os.path.join(ROOT, "figures", FOLDER[key]), exist_ok=True)
    for task in ["math500", "gpqa", "aime26", "planted"]:
        T = [r for r in rows if r["task"] == task and int(r["n_questions"]) == SIZE[task]]  # finished configs only
        cb = CTRL[task]
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        for m, (c, mk, ls) in STYLE.items():
            pts = sorted((float(r["budget"]), num(r, key) * scale) for r in T
                         if r["method"] == m and r["budget"].isdigit() and num(r, key) is not None)
            ctrl_budget, ctrl_method = ("full", "full") if m in SH else ("control", m)
            harness = "lru" if m.startswith("lru") else ("scissorhands" if m in SH else "vase")
            cr = [r for r in T if r["harness"] == harness and r["method"] == ctrl_method
                  and r["budget"] == ctrl_budget and num(r, key) is not None]
            if cr:
                pts.append((float(cb), num(cr[0], key) * scale))
            if pts:
                ax.plot(*zip(*pts), color=c, marker=mk, ls=ls, label=NAMES[m])
        for h, meth, c, lsr, lab in (("h2o", "dense", "black", ":", "H2O dense (no eviction)"),
                                     ("scissorhands", "full", "tab:brown", ":", "scissorhands-kv full cache (no eviction)"),
                                     ("lru", "full", "tab:olive", ":", "LRU full cache (no eviction)"),
                                     ("vase", "dense", "gray", "-.", "VaSE dense (eager, no eviction)")):
            fr = [r for r in T if r["harness"] == h and r["method"] == meth and num(r, key) is not None]
            if fr:
                ax.axhline(num(fr[0], key) * scale, color=c, ls=lsr, lw=1.2, alpha=.7, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_xticks([512, 1024, 2048, 4096, cb]); ax.set_xticklabels([512, 1024, 2048, 4096, f"no eviction\n({cb})"])
        if log:
            ax.set_yscale("log")
        ax.set_xlabel("KV budget (tokens per head)"); ax.set_ylabel(label); ax.grid(alpha=.3)
        ax.set_title(f"{TITLE[task]}: {label}\nQwen3-0.6B, greedy, 1 answer per question", fontsize=10)
        ax.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "figures", FOLDER[key], f"{task}.png"), dpi=140)
        plt.close(fig)
    print(FOLDER[key], "done")
