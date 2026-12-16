"""Upload a finished sweep to Weights & Biases.

One W&B run per setting (full, closedbook, lru_r2, ...), each with its summary
metrics and a per-prompt table, plus one artifact holding the raw result files
and the planted dataset.

    uv run --with wandb python lru-kv/upload_wandb.py lru-kv/results_vm/needle_t4_full-sweep/results
    uv run --with wandb python lru-kv/upload_wandb.py lru-kv/results_vm/math500_t4_lru-vs-recent/results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import wandb

from summarize import load, summarize

ENTITY = "HPML-26-Project-Team1"
PROJECT = "LRU"
COLUMNS = ["_id", "target_len", "depth", "level", "subject", "correct", "pred", "gold",
           "output", "prompt_tokens", "new_tokens", "budget", "evicted", "hit_cap",
           "prefill_s", "decode_s", "energy_total_j", "energy_dynamic_j",
           "energy_prefill_j", "energy_decode_j", "avg_power_w", "peak_gpu_mb",
           "gpu_util_prefill", "gpu_util_decode", "mem_util_prefill", "mem_util_decode"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results_dir")
    p.add_argument("--group", default=None, help="W&B group, default: the sweep folder name")
    p.add_argument("--tags", nargs="*", default=[], help="extra W&B tags for every run")
    args = p.parse_args()

    rdir = Path(args.results_dir)
    files = sorted(rdir.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no .jsonl files in {rdir}")
    group = args.group or rdir.parent.name
    settings = [s["setting"] for s in map(summarize, files) if s]

    for f in files:
        s = summarize(f)
        if s is None:
            continue
        rows, _ = load(f)
        setting = s["setting"]                     # full, lru_r2, lru_b256, ...
        run_info = rows[0]["run"]
        name = setting
        if settings.count(setting) > 1:            # same setting run with different options
            opts = [o for o, on in (("pool", run_info.get("pool")),
                                    ("question", run_info.get("question_share"))) if on]
            name += "_" + ("+".join(opts) or "plain")
        policy = setting.split("_")[0]
        tags = {"full": ["baseline"], "lru": ["lru"]}.get(policy, ["reference", policy])
        if run_info.get("pool") or run_info.get("question_share"):
            tags += ["optimized"] if policy == "lru" else []
        if policy != "lru" and "tracks_use" not in run_info:
            # older code ran LRU bookkeeping here too, so these energy numbers are too high
            tags.append("baseline-with-lru-tracking")
        with wandb.init(entity=ENTITY, project=PROJECT, group=group,
                        name=name, job_type="eval", config=run_info,
                        tags=[*tags, *args.tags],
                        reinit="finish_previous") as run:
            # summary metrics: these are what the dashboard compares across runs
            run.summary.update({k: v for k, v in s.items()
                                if isinstance(v, (int, float)) and v is not None})
            run.summary["file"] = f.name
            for label, (right, n) in s["groups"].items():
                run.summary[f"acc_{label}"] = right / n if n else None
            prof = s.get("profile") or {}
            for k in ("gpu_busy", "decode_ms_per_token", "syncs_per_decode_token",
                      "kernel_launches"):
                if prof.get(k) is not None:
                    run.summary[f"profile_{k}"] = prof[k]
            for region, r in (prof.get("regions") or {}).items():
                if r.get("share") is not None:
                    run.summary[f"profile_share_{region}"] = r["share"]
            table = wandb.Table(columns=COLUMNS,
                                data=[[r.get(c) for c in COLUMNS] for r in rows])
            run.log({"prompts": table})
        print(f"uploaded {name}: acc={s['acc']:.3f} J/correct={s['J/correct']}")

    # raw files and the dataset, versioned as one artifact
    with wandb.init(entity=ENTITY, project=PROJECT, group=group,
                    name=f"{group}-files", job_type="data-upload") as run:
        art = wandb.Artifact(f"planted-sweep-{group}", type="results",
                             description="Raw per-prompt results, one jsonl per setting")
        art.add_dir(str(rdir))
        run.log_artifact(art)
        data = Path(__file__).parent / "data" / "planted_v1.jsonl"
        if data.exists():
            ds = wandb.Artifact("planted_v1", type="dataset",
                                description="120 needle-in-a-haystack prompts")
            ds.add_file(str(data))
            run.log_artifact(ds)
    print("done")


if __name__ == "__main__":
    main()
