"""Collect accuracy and energy per correct answer from every finished run into
one JSON file, results_vm/runs_summary.json, for the comparison dashboard.

    uv run python lru-kv/make_runs_summary.py
"""

from __future__ import annotations

import json
from pathlib import Path

from summarize import summarize

HERE = Path(__file__).parent
RUNS = [
    ("needle_nov", "Needle, Nov (question last)", "needle",
     "results_vm/needle_t4_full-sweep/results", "_gen128_planted_v1_sink4.jsonl"),
    ("needle_syncfix", "Needle, sync fix (question last)", "needle",
     "results_vm/needle_t4_baseline-syncfix/results", "_gen128_planted_v1_sink4.jsonl"),
    ("needle_qfirst", "Needle, question first (batched)", "needle",
     "results_vm/needle_t4_qfirst-batched/results", "_gen128_planted_v1_sink4_qfirst_bs32.jsonl"),
    ("needle_fp16attn", "Needle, fp16 attention (question last)", "needle",
     "results_vm/needle_t4_fp16attn/results", "_gen128_planted_v1_sink4.jsonl"),
    ("needle_poolq", "Needle, span pooling + question scoring", "needle",
     "results_vm/needle_t4_pool7-q0.5/results", "_gen128_planted_v1_sink4_pool7_q0.5.jsonl"),
    ("needle_fixed", "Needle, fixed baseline, pooling + question scoring", "needle",
     "results_vm/needle_t4_fixed-baseline/results", "_gen128_planted_v1_sink4_pool7_q0.5.jsonl"),
    ("needle_fixed_pool", "Needle, pooling only", "needle",
     "results_vm/needle_t4_fixed-baseline/results", "_gen128_planted_v1_sink4_pool7.jsonl"),
    ("needle_fixed_question", "Needle, question scoring only", "needle",
     "results_vm/needle_t4_fixed-baseline/results", "_gen128_planted_v1_sink4_q0.5.jsonl"),
    ("math500", "MATH-500, Dec 5 (before sync fix)", "math",
     "results_vm/math500_t4_lru-vs-recent/results", "_math500_pl20_gen2048_sink4.jsonl"),
    ("math500_syncfix", "MATH-500, sync fix", "math",
     "results_vm/math500_t4_syncfix/results", "_math500_pl20_gen2048_sink4.jsonl"),
    ("math500_graph", "MATH-500, CUDA graph + pooling, fixed baseline", "math",
     "results_vm/math500_t4_pool7-cudagraph/results",
     "_math500_pl20_gen2048_sink4_pool7_graph.jsonl"),
]
ORDER = ["full", "closedbook", "lru_r2", "lru_r5", "lru_r20", "recent_r2", "recent_r5",
         "recent_r20", "lru_b512", "lru_b256", "recent_b512", "recent_b256"]
LABEL = {"full": "Full cache", "closedbook": "Closed book",
         "lru_r2": "LRU 1/2", "lru_r5": "LRU 1/5", "lru_r20": "LRU 1/20",
         "recent_r2": "Recent 1/2", "recent_r5": "Recent 1/5", "recent_r20": "Recent 1/20",
         "lru_b512": "LRU 512", "lru_b256": "LRU 256",
         "recent_b512": "Recent 512", "recent_b256": "Recent 256"}

rows = []
for run, run_label, task, folder, suffix in RUNS:
    for f in (HERE / folder).glob("*" + suffix):
        s = summarize(f)
        setting = s["setting"]
        policy = setting.split("_")[0]
        rows.append({
            "run": run, "run_label": run_label, "task": task,
            "setting": setting, "setting_label": LABEL.get(setting, setting),
            "policy": {"full": "full", "closedbook": "closed book"}.get(policy, policy),
            "order": ORDER.index(setting) if setting in ORDER else 99,
            "accuracy": round(s["acc"], 4),
            "accuracy_ci95": round(s["acc_ci95"], 4),
            "j_per_correct": round(s["J/correct"], 1) if s["J/correct"] else None,
            "j_per_answer": round(s["J/ans"], 1),
            "prompts": s["n"],
            "decode_tok_s": round(s["tok/s"], 2) if s["tok/s"] else None,
        })
rows.sort(key=lambda r: ([x[0] for x in RUNS].index(r["run"]), r["order"]))

# energy per correct answer relative to the same run's full cache: cancels the
# few-percent power differences between the T4 machines different runs got
full = {r["run"]: r["j_per_correct"] for r in rows if r["setting"] == "full"}
# the one-option runs share the full-cache run of the same sweep
for run in ("needle_fixed_pool", "needle_fixed_question"):
    full[run] = full["needle_fixed"]
for r in rows:
    base = full.get(r["run"])
    r["j_per_correct_vs_full"] = (round(r["j_per_correct"] / base, 4)
                                  if base and r["j_per_correct"] else None)

code = Path(__file__).read_text(encoding="utf-8")
out = {"rows": rows, "meta": [
    {"label": "make_runs_summary.py", "value": code, "type": "code", "lang": "python"},
    {"label": "Input", "value": ", ".join(r[3] for r in RUNS)},
]}
path = HERE / "results_vm" / "runs_summary.json"
path.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(f"{len(rows)} rows -> {path}")
