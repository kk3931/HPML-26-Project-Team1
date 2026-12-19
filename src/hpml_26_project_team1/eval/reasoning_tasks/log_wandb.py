#!/usr/bin/env python3
"""Upload vase.py results to Weights & Biases: one run per config, plus the plot.py figures.

    wandb login     # once; the API key is stored in ~/.netrc, never in this repo
    uv run --no-project --with wandb --with matplotlib python log_wandb.py --entity TEAM --project PROJECT
    uv run --no-project --with wandb --with matplotlib python log_wandb.py --entity TEAM --project PROJECT --dry_run

Each finished config dir (config.json + metrics.json) becomes a run:

    name     "{task} {method} budget={budget|no evict} max_tokens={N}"
    group    "{session}/{model}/max_tokens_{N}/n_{Q}/{impl}"; tags: task, method, model, max_tokens,
             n_questions, impl, budget, session
    config   config.json params and provenance (commit, git_dirty, GPU, time) + method/budget
    summary  metrics.json (energy metrics as energy/<name>) and accuracy standard error
    history  one step per question: energy (total, prefill, decode), decode J/token, time,
             generated tokens, accuracy over its rollouts
    table    per_question rows

The plot.py figures are uploaded as one extra run per group, job type "figures";
each upload replaces your previous figures run for that group (others' are left alone).
Config runs already in the project (matched by results path) are skipped; --overwrite replaces them.

Session: results of different sessions (another driver, another machine state) are not comparable
and can hold the same configs, so each upload belongs to a session, named after the folder it
comes from (`--results results/postreboot` -> "postreboot"; plain `results` -> none). The session
prefixes the group and the results path (so a session never skips or mixes with another's runs)
and is a tag and config entry: filter or group by it in the W&B UI.
Only results are uploaded: no code, git remote, hostname, command line, or system stats.
Who can see the project is set on its W&B page, not here (see Worklog.md).
"""
import argparse
import json
import os
import tempfile
from collections import defaultdict

import plot

HARNESS_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entity", required=True, help="W&B team (or user) that owns the project")
    p.add_argument("--project", required=True)
    p.add_argument("--results", default=os.path.join(HARNESS_DIR, "results"), help="directory to search for configs")
    p.add_argument("--overwrite", action="store_true", help="replace runs already uploaded for the same results")
    p.add_argument("--offline", metavar="DIR", default=None,
                   help="write the runs to DIR instead of uploading, to inspect exactly what would be uploaded")
    p.add_argument("--session", default=None, help="default: name of the --results folder (none for `results`)")
    p.add_argument("--figures_impl", default="cudagraph", help="impl whose plot.py figures are uploaded")
    p.add_argument("--dry_run", action="store_true", help="print what would be uploaded, upload nothing")
    return p.parse_args(argv)


def run_label(record):
    method = plot.METHOD_LABELS.get(record["method"], record["method"])
    if record["budget"] is None:
        budget = ""
    elif record["is_control"]:
        budget = " budget=no evict"
    else:
        budget = f" budget={record['budget']}"
    return f"{record['task']} {method}{budget} max_tokens={record['max_tokens']}"


def session_name(args):
    """The session of an upload: --session, else the --results folder's name (none for `results`)."""
    if args.session is not None:
        return args.session or None
    name = os.path.basename(os.path.abspath(args.results))
    return None if name == "results" else name


def with_session(session, text, sep="/"):
    return f"{session}{sep}{text}" if session else text


def run_spec(record, results_root, session=None):
    """Everything uploaded for one config, built from its files (no W&B calls)."""
    with open(os.path.join(record["dir"], "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(record["dir"], "metrics.json")) as f:
        metrics = json.load(f)
    rel = os.path.relpath(record["dir"], results_root)

    summary = {k: v for k, v in metrics.items() if k != "energy"}
    summary["acc_se"] = record["acc_se"]
    summary["eviction_ratio"] = record["eviction_ratio"]  # % of KV entries removed (plot.py)
    summary["peak_kv_cache_mb_per_rollout"] = record["cache_mb"]
    for k, v in (metrics.get("energy") or {}).items():
        summary[f"energy/{k}"] = v
    for k, v in (record["rollouts"] or {}).items():
        summary[f"rollouts/{k}"] = v

    history, table = [], []
    pq_path = os.path.join(record["dir"], "per_question.jsonl")
    if os.path.exists(pq_path):
        with open(pq_path) as f:
            for line in f:
                row = json.loads(line)
                e = row["energy"]
                step = {
                    "question": row["question"],
                    "run_group": row["run_group"],
                    "accuracy": sum(row["correct"]) / len(row["correct"]),
                    "generated_tokens": sum(row["generate_len"]),
                    "max_generate_len": max(row["generate_len"]),
                    "empty_row_steps": len(row["generate_len"]) * max(row["generate_len"]) - sum(row["generate_len"]),
                }
                if e:
                    step.update({
                        "energy_j": e["gpu_energy_j"],
                        "time_s": e["time_s"],
                        "prefill_energy_j": e["prefill"]["gpu_energy_j"],
                        "decode_energy_j": e["decode"]["gpu_energy_j"],
                        "decode_j_per_token": e["decode"]["gpu_energy_j"] / e["decode_tokens"] if e["decode_tokens"] else None,
                    })
                history.append(step)
                table.append(step)

    budget_tag = "dense" if record["budget"] is None else ("no_evict" if record["is_control"] else f"budget_{record['budget']}")
    return {
        "name": run_label(record),
        "group": with_session(session, plot.group_name(plot.group_key(record), "/")),
        "tags": [record["task"], record["method"], record["model"], f"max_tokens_{record['max_tokens']}",
                 f"n_{record['n_examples']}", record["impl"], budget_tag] + ([f"session:{session}"] if session else []),
        "config": {
            **config["params"],
            **{f"provenance/{k}": v for k, v in config.get("provenance", {}).items()},
            "method": record["method"],
            "method_label": plot.METHOD_LABELS.get(record["method"], record["method"]),
            "budget": record["budget"],
            "no_eviction_control": record["is_control"],
            "impl": record["impl"],
            "session": session,
            "results_path": with_session(session, rel),
        },
        "summary": summary,
        "history": history,
        "table": table,
    }


def wandb_settings(wandb):
    """Upload results only: these runs are created after the fact, so the uploading machine's
    code, git state, hostname, and system stats are both irrelevant and not ours to share."""
    return wandb.Settings(
        disable_git=True, disable_code=True, save_code=False,
        x_disable_meta=True, x_disable_stats=True, x_disable_machine_info=True,
        x_save_requirements=False, console="off", host="not recorded",
    )


def use_neutral_dirs(scratch, run_dir):
    """W&B records local run and staging paths, which contain the user's home directory;
    point them at scratch dirs. Must run before wandb is imported."""
    os.environ["WANDB_DIR"] = run_dir
    for var, sub in (("WANDB_DATA_DIR", "data"), ("WANDB_CACHE_DIR", "cache"), ("WANDB_ARTIFACT_DIR", "artifacts")):
        os.environ[var] = os.path.join(scratch, sub)
        os.makedirs(os.environ[var], exist_ok=True)


def existing_runs(api, entity, project, key, value):
    try:
        return list(api.runs(f"{entity}/{project}", filters={f"config.{key}": value}))
    except Exception as e:  # project does not exist yet
        if "not found" in str(e).lower() or "could not find" in str(e).lower():
            return []
        raise


def upload_run(wandb, args, spec, job_type="eval", images=None):
    run = wandb.init(entity=args.entity, project=args.project, name=spec["name"], group=spec["group"],
                     tags=spec["tags"], job_type=job_type, config=spec["config"],
                     mode="offline" if args.offline else "online",
                     settings=wandb_settings(wandb), reinit="create_new")
    for i, step in enumerate(spec.get("history", [])):
        run.log({k: v for k, v in step.items() if v is not None}, step=i)
    if spec.get("table"):
        columns = list(dict.fromkeys(k for row in spec["table"] for k in row))
        run.log({"per_question": wandb.Table(columns=columns, data=[[row.get(c) for c in columns] for row in spec["table"]])})
    if images:
        run.log({name: wandb.Image(path) for name, path in images.items()})
    for k, v in spec.get("summary", {}).items():
        run.summary[k] = v
    run.finish()
    return run


def main(argv=None):
    args = parse_args(argv)
    records = plot.load_results(args.results)
    if not records:
        raise SystemExit(f"no finished configs under {args.results}")
    session = session_name(args)
    specs = [run_spec(r, args.results, session) for r in records]

    groups = defaultdict(list)
    for r in records:
        groups[plot.group_key(r)].append(r)

    if args.dry_run:
        for s in specs:
            print(f"run      {s['name']}  [{s['group']}]  {len(s['history'])} questions")
        for key in sorted(groups):
            if key[3] == args.figures_impl:
                print(f"figures  {with_session(session, plot.group_name(key, '/'))}")
        return

    with tempfile.TemporaryDirectory() as scratch:
        run_dir = os.path.abspath(args.offline) if args.offline else os.path.join(scratch, "runs")
        os.makedirs(run_dir, exist_ok=True)
        use_neutral_dirs(scratch, run_dir)
        upload_all(args, specs, groups, scratch, session)
    if args.offline:
        print(f"\nruns written to {run_dir}/wandb (nothing uploaded)")


def upload_all(args, specs, groups, scratch, session):
    import wandb
    api = None if args.offline else wandb.Api()

    def skip_or_replace(key, value, label):
        """True if the run should be skipped; with --overwrite, delete the old run first."""
        if api is None:
            return False
        found = existing_runs(api, args.entity, args.project, key, value)
        if found and not args.overwrite:
            print(f"skip     {label} (already uploaded; --overwrite to replace)")
            return True
        for old in found:
            old.delete()
        return False

    for s in specs:
        if skip_or_replace("results_path", s["config"]["results_path"], s["name"]):
            continue
        upload_run(wandb, args, s)
        print(f"{'wrote' if args.offline else 'uploaded'} {s['name']}")

    fig_dir = os.path.join(scratch, "figures")
    plot.main(["--results", args.results, "--out", fig_dir, "--impl", args.figures_impl])
    me = api.viewer.username if api is not None else None
    for key, rs in sorted(groups.items()):
        if key[3] != args.figures_impl:
            continue
        group = with_session(session, plot.group_name(key, "/"))
        # Figures are regenerated from all results, so they always replace this user's
        # previous figures run for the group (other users' figures runs are left alone).
        if api is not None:
            for old in existing_runs(api, args.entity, args.project, "figures_group", group):
                if old.user is not None and old.user.username == me:
                    old.delete()
                    print(f"replace  figures {group} (previous upload by {me})")
        prefix = plot.group_name(key, "__") + "__"
        images = {f[len(prefix):-4]: os.path.join(fig_dir, f) for f in sorted(os.listdir(fig_dir))
                  if f.startswith(prefix) and f.endswith(".png")}
        spec = {"name": f"figures {group}", "group": group,
                "tags": ["figures", key[0], f"max_tokens_{key[1]}", f"n_{key[2]}", key[3]]
                        + ([f"session:{session}"] if session else []),
                "config": {"figures_group": group, "session": session, "tasks": sorted({r["task"] for r in rs})}}
        upload_run(wandb, args, spec, job_type="figures", images=images)
        print(f"{'wrote' if args.offline else 'uploaded'} figures {group}")

    if api is not None:
        print(f"\nproject: https://wandb.ai/{args.entity}/{args.project}")
        print("check who can see it: project page -> Overview -> Project visibility")


if __name__ == "__main__":
    main()
