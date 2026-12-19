#!/usr/bin/env python3
"""Run every scissorhands-kv, VaSE, H2O and LRU job of a sweep, as one run, on a pool of GPUs.

The sweep is the product of a config's models x tasks x (each harness's methods x budgets), plus each
harness's no-eviction reference. Every job is one process on one GPU (CUDA_VISIBLE_DEVICES), running
the harness's own entry point:

    scissorhands  scissorhands-kv/eval_reasoning.py or eval_longbench_v2.py, one results .jsonl per job
    vase          reasoning_tasks/vase.py for one (task, method, budget), which writes metrics.json
    h2o           baselines/h2o/evaluate.py (vLLM/Tangram) for one (task, mode, budget), one .jsonl per
                  job, in its own env (baselines/h2o/.venv, made by setup.sh; --prepare runs it). It
                  reads VaSE's task files (data/{task}/test.jsonl, which scissorhands-kv also reads), so
                  all three harnesses answer the same questions on every task
    lru           lru-kv/eval_math500.py or eval_longbench_v2.py, one results .jsonl per job (math500, aime26,
                  gpqa, longbench_v2 and planted: LRU has no runner for the other tasks). Reads the same
                  question files: VaSE's data/{task}/test.jsonl, scissorhands-kv's planted file

The longest jobs start first. A job that fails is retried (scissorhands and VaSE resume where they
stopped; H2O writes its file at the end, so it starts over) up to `retries` times, then left failed;
the sweep carries on. Rerunning the same command skips the
jobs that are complete, so a stopped sweep is resumed by starting it again. A sweep refuses to start
over results its jobs made with other settings (scissorhands cuda_graph, VaSE rollouts or greedy):
give it another results root. At the end (or with --aggregate) combine_results.py writes combined.csv
and combined.md under the results root.

usage (in tmux, on the GPU machine, from the repo root):
    uv run python orchestrate.py --prepare                      # models, datasets, exported tasks, H2O env
    uv run python orchestrate.py --dry_run                      # the job table and a time estimate
    uv run python orchestrate.py --filter model=Qwen3-0.6B --n_examples 2 --results_root sweep_results/smoke
    uv run python orchestrate.py                                # the whole sweep (configs/full.toml)
    uv run python orchestrate.py --aggregate                    # only rebuild the combined table
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import signal
import subprocess
import sys
import time
import tomllib
from collections import deque
from typing import Optional

ROOT = os.path.dirname(os.path.abspath(__file__))
SH_DIR = os.path.join(ROOT, "scissorhands-kv")
LRU_DIR = os.path.join(ROOT, "lru-kv")
VASE_DIR = os.path.join(ROOT, "src", "hpml_26_project_team1", "eval", "reasoning_tasks")
DEFAULT_CONFIG = os.path.join(ROOT, "configs", "full.toml")

# Questions per task: the done check's target and the cap on --n_examples.
TASK_SIZE = {"math500": 500, "gsm8k": 1319, "gpqa": 198, "aime25": 30, "aime26": 30, "hmmt": 60,
             "longbench_v2": 503, "planted": 120}
LONG_DOC = ("longbench_v2", "planted")
# VaSE's name for a task (its data/ folder), where it differs.
VASE_TASK = {"math500": "math"}
# Rollouts per question in VaSE (parallel_run_hf.choose_task_config); scissorhands answers once.
VASE_ROLLOUTS = {"math500": 8, "gsm8k": 8, "gpqa": 8, "aime25": 16, "aime26": 16, "hmmt": 16,
                 "longbench_v2": 1, "planted": 1}
VASE_EVICTION = ("range_sink_sample_attn", "cur_resample_gauss", "cur_fixed_gauss", "attn_rkv", "attn")
SH_POLICIES = ("scissorhands", "random", "recent")
H2O_DIR = os.path.join(ROOT, "baselines", "h2o")
H2O_METHODS = ("dense", "h2o")
# LRU (lru-kv): full = the full-cache reference; lru = plain LRU; lru_pq = LRU with span pooling and, on
# long documents, question-aware scoring ([lru] pool and question_share); recent = keep the newest tokens.
LRU_METHODS = ("full", "lru", "lru_pq", "recent")
LRU_TASKS = ("math500", "aime26", "gpqa", "longbench_v2", "planted")
# Long documents: tokens kept free for the chat template around VaSE's truncated (<= long_doc_prompt_tokens)
# prompts, since H2O excludes, rather than cuts, a prompt whose answer room doesn't fit the context.
H2O_TEMPLATE_ROOM = 256


def task_file(task):
    """The task's question file, shared by the harnesses: VaSE's data/{task}/test.jsonl (gsm8k,
    longbench_v2 and planted are written there by --prepare's export step)."""
    vtask = VASE_TASK.get(task, task)
    return os.path.join(VASE_DIR, "data", vtask, "test.jsonl")


def h2o_python():
    """The H2O env's interpreter (vLLM/Tangram, Python 3.12), separate from the repo's uv env."""
    sub = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    return os.path.join(H2O_DIR, ".venv", *sub)

# Rough cost model, only for ordering jobs and the --dry_run estimate. Calibration: VaSE with
# cudagraph took ~6 h for Qwen3-0.6B on all of MATH-500 (8 rollouts, 8192 tokens) on one A100.
HOURS_PER_QUESTION = 6.0 / 500
LENGTH_FACTOR = {"math500": 1.0, "gsm8k": 0.3, "gpqa": 1.3, "aime25": 2.0, "aime26": 2.0, "hmmt": 2.0,
                 "longbench_v2": 1.5, "planted": 1.0}


def model_factor(model):
    m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)b\b", model.lower())  # "Qwen3-14B" -> 14 (not 4)
    if not m:
        return 3.0
    return {0.6: 1.0, 1.7: 1.5, 4: 2.5, 8: 4.0, 14: 6.0, 32: 12.0}.get(float(m.group(1)), 3.0)


@dataclasses.dataclass
class Job:
    id: str
    harness: str              # scissorhands | vase | h2o | lru
    model: str
    task: str                 # canonical name (TASK_SIZE)
    method: str
    budget: str               # a number, or full (scissorhands) / dense (vase, h2o) / control (vase)
    cmd: list
    cwd: str
    out: str                  # scissorhands, h2o, lru: results .jsonl; vase: the method's output dir
    n_questions: int
    est_hours: float
    baseline: bool = False
    # Settings the job's outputs record and the done checks compare: scissorhands cuda_graph; VaSE
    # rollouts (its config dir's bs) and greedy
    settings: dict = dataclasses.field(default_factory=dict)

    @property
    def group(self):
        """The jobs compared with one another: a harness's methods and budgets for one model and task,
        against that group's no-eviction baseline."""
        return self.harness, self.model, self.task

    def done(self) -> bool:
        if self.harness in ("scissorhands", "lru"):   # the same results rows and run settings
            return sh_done(self.out, self.n_questions, self.settings.get("cuda_graph", False))
        if self.harness == "h2o":
            return h2o_done(self.out)
        return vase_done(self.out, VASE_TASK.get(self.task, self.task), self.budget,
                         self.settings.get("rollouts"), self.settings.get("greedy"))

    def stale(self) -> Optional[str]:
        """What is wrong with this job's outputs on disk, if they were made with other settings than the
        job's (None if there are none, or they match). The job can't resume them, and they mustn't be
        combined with the sweep's other results."""
        if self.harness in ("scissorhands", "lru"):
            return sh_stale(self.out, self.settings.get("cuda_graph", False))
        if self.harness == "vase":
            return vase_stale(self.out, VASE_TASK.get(self.task, self.task), self.budget,
                              self.settings.get("rollouts"), self.settings.get("greedy"))
        return None


# ------------------------------------------------------------------ config and job list
def load_config(path, overrides=None):
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    for k, v in (overrides or {}).items():
        if v is not None:
            cfg[k] = v
    unknown = set(cfg["tasks"]) - set(TASK_SIZE)
    if unknown:
        raise SystemExit(f"unknown tasks in config: {sorted(unknown)}; choose from {sorted(TASK_SIZE)}")
    bad = set(cfg["vase"]["methods"]) - {"dense", *VASE_EVICTION}
    bad |= set(cfg["scissorhands"]["methods"]) - {"full", *SH_POLICIES}
    if "h2o" in cfg["harnesses"]:
        if "h2o" not in cfg:
            raise SystemExit("harness h2o needs an [h2o] section in the config")
        bad |= set(cfg["h2o"]["methods"]) - set(H2O_METHODS)
    if "lru" in cfg["harnesses"]:
        if "lru" not in cfg:
            raise SystemExit("harness lru needs an [lru] section in the config")
        bad |= set(cfg["lru"]["methods"]) - set(LRU_METHODS)
    if bad:
        raise SystemExit(f"unknown methods in config: {sorted(bad)}")
    return cfg


def model_name(model):
    return os.path.basename(model.rstrip("/"))


def n_questions(cfg, task):
    n = cfg.get("n_examples") or 0
    return min(n, TASK_SIZE[task]) if n > 0 else TASK_SIZE[task]


def sh_jobs(cfg, model, task):
    sc, root = cfg["scissorhands"], os.path.abspath(cfg["results_root"])
    nq = n_questions(cfg, task)
    if task in LONG_DOC:
        base = [sys.executable, "eval_longbench_v2.py", "--model", model, "--dtype", cfg["dtype"],
                "--max_len", str(cfg["long_doc_prompt_tokens"]), "--mode", sc["long_doc_mode"]]
        if sc["long_doc_mode"] == "generate":
            # the room VaSE leaves for thinking and the answer after its longest prompts
            base += ["--max_new_tokens", str(cfg["vase"]["long_doc_max_tokens"] - cfg["long_doc_prompt_tokens"])]
        if task == "planted":
            base += ["--data_file", os.path.normpath(os.path.join(SH_DIR, sc["planted_file"]))]
        # choice mode reads the answer after one forced step: the cost is the prefill
        hours = HOURS_PER_QUESTION * nq * (0.1 if sc["long_doc_mode"] == "choice" else LENGTH_FACTOR[task])
    else:
        base = [sys.executable, "eval_reasoning.py", "--task", task, "--model", model, "--dtype", cfg["dtype"],
                "--max_new_tokens", str(cfg["max_new_tokens"])]
        hours = HOURS_PER_QUESTION * nq * LENGTH_FACTOR[task]
    if cfg.get("n_examples"):
        base += ["--limit", str(nq)]
    if sc.get("cuda_graph"):  # decode replayed from a CUDA graph, as VaSE (impl cudagraph) and vLLM's H2O do
        base += ["--cuda_graph"]
    hours *= model_factor(model)
    jobs = []
    for method in sc["methods"]:
        budgets = ["full"] if method == "full" else [str(b) for b in cfg["budgets"]]
        for b in budgets:
            out = os.path.join(root, "scissorhands", model_name(model), task, f"{method}_b{b}.jsonl")
            cmd = base + ["--budget", "none" if b == "full" else b,
                          "--policy", "scissorhands" if method == "full" else method, "--out", out]
            jobs.append(Job(f"scissorhands__{model_name(model)}__{task}__{method}__{b}", "scissorhands", model,
                            task, method, b, cmd, SH_DIR, out, nq, hours, baseline=method == "full",
                            settings={"cuda_graph": bool(sc.get("cuda_graph"))}))
    return jobs


def lru_jobs(cfg, model, task):
    """LRU (lru-kv) jobs: one greedy answer per question, like scissorhands-kv, from the same question
    files. No jobs for tasks LRU has no runner for (LRU_TASKS)."""
    if task not in LRU_TASKS:
        return []
    lc, root = cfg["lru"], os.path.abspath(cfg["results_root"])
    nq = n_questions(cfg, task)
    common = ["--model", model, "--dtype", cfg["dtype"], "--keep_first", str(lc.get("keep_first", 4)),
              "--warmup", "1", "--profile_n", "0"]   # no extra profiled run inside the sweep
    if task in LONG_DOC:
        mode = lc.get("long_doc_mode", "generate")
        base = [sys.executable, "eval_longbench_v2.py", *common,
                "--max_len", str(cfg["long_doc_prompt_tokens"]), "--mode", mode]
        if mode == "generate":
            # VaSE's room for thinking and the answer, like scissorhands-kv; free text unless forced
            base += ["--max_new_tokens", str(cfg["vase"]["long_doc_max_tokens"] - cfg["long_doc_prompt_tokens"])]
            if not lc.get("force_answer", False):
                base.append("--no_force")
        if task == "planted":
            base += ["--data_file", os.path.normpath(os.path.join(SH_DIR, cfg["scissorhands"]["planted_file"]))]
        hours = HOURS_PER_QUESTION * nq * (0.1 if mode == "choice" else LENGTH_FACTOR[task])
    else:
        base = [sys.executable, "eval_math500.py", *common, "--task", task, "--data_file", task_file(task),
                "--max_new_tokens", str(cfg["max_new_tokens"])]
        hours = HOURS_PER_QUESTION * nq * LENGTH_FACTOR[task]
    if cfg.get("n_examples"):
        base += ["--limit", str(nq)]
    if lc.get("cuda_graph"):
        base.append("--cuda_graph")
    hours *= model_factor(model)
    jobs = []
    for method in lc["methods"]:
        budgets = ["full"] if method == "full" else [str(b) for b in cfg["budgets"]]
        for b in budgets:
            out = os.path.join(root, "lru", model_name(model), task, f"{method}_b{b}.jsonl")
            cmd = base + ["--budget", "none" if b == "full" else b,
                          "--policy", "recent" if method == "recent" else "lru", "--out", out]
            if method == "lru_pq":
                cmd += ["--pool", str(lc.get("pool", 7))]
                if task in LONG_DOC:   # the question follows the document: score by what it attends to
                    cmd += ["--question_share", str(lc.get("question_share", 0.5))]
            jobs.append(Job(f"lru__{model_name(model)}__{task}__{method}__{b}", "lru", model, task, method, b,
                            cmd, LRU_DIR, out, nq, hours, baseline=method == "full",
                            settings={"cuda_graph": bool(lc.get("cuda_graph"))}))
    return jobs


def vase_max_tokens(cfg, task):
    """VaSE's --max_tokens counts prompt + generated tokens."""
    return cfg["vase"]["long_doc_max_tokens"] if task in LONG_DOC else cfg["max_new_tokens"]


def vase_jobs(cfg, model, task):
    vc, root = cfg["vase"], os.path.abspath(cfg["results_root"])
    vtask, nq, max_tokens = VASE_TASK.get(task, task), n_questions(cfg, task), vase_max_tokens(cfg, task)
    rollouts = vc.get("rollouts") or VASE_ROLLOUTS[task]
    hours = HOURS_PER_QUESTION * nq * LENGTH_FACTOR[task] * rollouts / 8 * model_factor(model)
    base = [sys.executable, "vase.py", "--model", model, "--tasks", vtask, "--max_tokens", str(max_tokens),
            "--impl", vc["impl"], "--output_root", os.path.join(root, "vase")]
    if cfg.get("n_examples"):
        base += ["--n_examples", str(nq)]
    if vc.get("rollouts"):
        base += ["--rollouts", str(vc["rollouts"])]
    if vc.get("greedy"):
        base.append("--greedy")
    if vc.get("zeus", True):
        base.append("--zeus")
    jobs = []
    for method in vc["methods"]:
        out = os.path.join(root, "vase", vtask, model_name(model), f"max_tokens_{max_tokens}", f"n_{nq}",
                           vc["impl"], method)
        settings = {"rollouts": rollouts, "greedy": bool(vc.get("greedy"))}
        if method == "dense":
            jobs.append(Job(f"vase__{model_name(model)}__{task}__dense__dense", "vase", model, task, method,
                            "dense", base + ["--methods", "dense"], VASE_DIR, out, nq, hours, baseline=True,
                            settings=dict(settings)))
            continue
        # control: budget = max_tokens, so nothing is ever evicted, on the eviction code path
        budgets = [str(b) for b in cfg["budgets"]] + (["control"] if vc.get("control", True) else [])
        for b in budgets:
            value = str(max_tokens) if b == "control" else b
            jobs.append(Job(f"vase__{model_name(model)}__{task}__{method}__{b}", "vase", model, task, method,
                            value, base + ["--methods", method, "--budgets", value], VASE_DIR, out, nq, hours,
                            settings=dict(settings)))
    return jobs


def h2o_lengths(cfg, task):
    """(--max-model-len, --max-new-tokens). Reasoning: scissorhands-kv's generated-token limit, plus room
    for the prompt. Long documents: VaSE's total context, minus the prompt limit and the chat template's
    room, for the answer. H2O never truncates a prompt: one that doesn't fit is recorded as excluded."""
    if task in LONG_DOC:
        total = cfg["vase"]["long_doc_max_tokens"]
        return total, total - cfg["long_doc_prompt_tokens"] - H2O_TEMPLATE_ROOM
    return cfg["max_new_tokens"] + cfg["h2o"].get("prompt_reserve", 4096), cfg["max_new_tokens"]


def h2o_jobs(cfg, model, task):
    hc, root = cfg["h2o"], os.path.abspath(cfg["results_root"])
    nq = n_questions(cfg, task)
    max_len, max_new = h2o_lengths(cfg, task)
    # one greedy answer per question, like scissorhands-kv (VaSE's estimate is for 8 batched rollouts)
    hours = HOURS_PER_QUESTION * nq * LENGTH_FACTOR[task] / 8 * model_factor(model)
    base = [hc.get("python") or h2o_python(), "evaluate.py", "--dataset", "shared",
            "--task-name", VASE_TASK.get(task, task), "--task-file", task_file(task), "--model", model,
            "--max-model-len", str(max_len), "--max-new-tokens", str(max_new),
            "--h2o-observation-window", str(hc.get("observation_window", 0)), "--overwrite"]
    if cfg.get("n_examples"):
        base += ["--limit", str(nq)]
    jobs = []
    for method in hc["methods"]:
        budgets = ["dense"] if method == "dense" else [str(b) for b in cfg["budgets"]]
        for b in budgets:
            out = os.path.join(root, "h2o", model_name(model), task, f"{method}_b{b}.jsonl")
            cmd = base + ["--mode", method, "--out", out] + ([] if method == "dense" else ["--h2o-budget-tokens", b])
            jobs.append(Job(f"h2o__{model_name(model)}__{task}__{method}__{b}", "h2o", model, task, method, b,
                            cmd, H2O_DIR, out, nq, hours, baseline=method == "dense"))
    return jobs


def build_jobs(cfg):
    jobs = []
    for model in cfg["models"]:
        for task in cfg["tasks"]:
            if "scissorhands" in cfg["harnesses"]:
                jobs += sh_jobs(cfg, model, task)
            if "vase" in cfg["harnesses"]:
                jobs += vase_jobs(cfg, model, task)
            if "h2o" in cfg["harnesses"]:
                jobs += h2o_jobs(cfg, model, task)
            if "lru" in cfg["harnesses"]:
                jobs += lru_jobs(cfg, model, task)
    ids = [j.id for j in jobs]
    assert len(ids) == len(set(ids)), "duplicate job ids"
    # Longest first, so the sweep doesn't end on one long job; the references first among equals.
    return sorted(jobs, key=lambda j: (-j.est_hours, not j.baseline, j.id))


def apply_filter(jobs, spec):
    """spec: comma list of key=value (harness, model, task, method, budget); values may be a|b."""
    if not spec:
        return jobs
    conds = []
    for part in spec.split(","):
        key, _, val = part.partition("=")
        if key not in ("harness", "model", "task", "method", "budget") or not val:
            raise SystemExit(f"bad --filter term {part!r}: use harness|model|task|method|budget=value")
        conds.append((key, set(val.split("|"))))

    def ok(j):
        for key, vals in conds:
            v = getattr(j, key)
            if v not in vals and not (key == "model" and model_name(v) in vals):
                return False
        return True
    return [j for j in jobs if ok(j)]


# ------------------------------------------------------------------ done checks
def sh_rows(path):
    """The usable rows of a scissorhands results file: parsed, without error rows (which it retries)."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not r.get("error"):
                rows.append(r)
    return rows


def sh_graphed(row):
    """The row's answer was decoded with --cuda_graph (its run settings record it only when set)."""
    return bool((row.get("run") or {}).get("cuda_graph"))


def sh_done(path, expected, cuda_graph=False):
    """Every question has a usable row (scissorhands drops and retries error rows on resume), decoded
    with the job's cuda_graph setting."""
    return len({r.get("_id") for r in sh_rows(path) if sh_graphed(r) == cuda_graph}) >= expected


def sh_stale(path, cuda_graph=False):
    """Rows decoded with the other cuda_graph setting: eval_*.py refuses to resume their file."""
    n = sum(sh_graphed(r) != cuda_graph for r in sh_rows(path))
    if not n:
        return None
    return (f"{n} rows decoded {'without' if cuda_graph else 'with'} CUDA graphs "
            f"(this sweep: cuda_graph = {'true' if cuda_graph else 'false'})")


def h2o_done(path):
    """evaluate.py wrote its summary line (it writes the file once, at the end) and no question failed.
    Questions whose prompt doesn't fit are excluded, not failed: rerunning would exclude them again."""
    if not os.path.exists(path):
        return False
    summary = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("record_type") == "summary":
                summary = r
    return summary is not None and not summary.get("failed_samples")


def vase_config_dirs(method_dir, vtask, budget):
    """[(name, bs, greedy)] of the config dirs of `budget` in a VaSE method dir: {task}_bs{bs}_{config},
    bs being the rollouts per question. greedy is from the dir's config.json; a dir without one (or
    without the key) was written before VaSE had the option, so it sampled."""
    if not os.path.isdir(method_dir):
        return []
    found = []
    for d in sorted(os.listdir(method_dir)):
        m = re.fullmatch(re.escape(vtask) + r"_bs(\d+)_(.+)", d)
        if not m or not ((budget == "dense" and m.group(2) == "dense") or m.group(2).startswith(f"budget={budget}_")):
            continue
        greedy = False
        try:
            with open(os.path.join(method_dir, d, "config.json"), encoding="utf-8") as f:
                greedy = bool(json.load(f).get("params", {}).get("greedy"))
        except (OSError, ValueError):
            pass
        found.append((d, int(m.group(1)), greedy))
    return found


def vase_done(method_dir, vtask, budget, rollouts=None, greedy=None):
    """summary_results.py wrote metrics.json for this config (it runs after every rollout finished),
    with the job's rollouts and decoding (None: any)."""
    return any(os.path.exists(os.path.join(method_dir, d, "metrics.json"))
               for d, bs, g in vase_config_dirs(method_dir, vtask, budget)
               if rollouts in (None, bs) and greedy in (None, g))


def vase_stale(method_dir, vtask, budget, rollouts, greedy):
    """Config dirs of this budget made with other rollouts or decoding. One with other rollouts sits
    beside the job's (bs is in its name) and would be combined with the sweep's results; one with the
    same rollouts but other decoding is the job's own dir, whose config.json VaSE refuses to resume."""
    if rollouts is None:
        return None
    other = [f"{d} ({bs} rollouts, {'greedy' if g else 'sampled'})"
             for d, bs, g in vase_config_dirs(method_dir, vtask, budget) if (bs, g) != (rollouts, bool(greedy))]
    if not other:
        return None
    return f"{', '.join(other)}; this sweep: {rollouts} rollouts, {'greedy' if greedy else 'sampled'}"


def check_stale(jobs, root):
    """Refuse to run over outputs its jobs made with other settings (Job.stale): a scissorhands job
    would refuse to resume its file on every retry, and finished ones would count as done and be
    compared with the new ones as if they were one experiment."""
    stale = [(j, why) for j in jobs for why in [j.stale()] if why]
    if not stale:
        return
    print(f"{len(stale)} jobs already have results in {root} made with other settings than this sweep's:",
          flush=True)
    for j, why in stale[:20]:
        print(f"  {j.id}: {why}")
    if len(stale) > 20:
        print(f"  ... and {len(stale) - 20} more")
    raise SystemExit("refusing to mix them with this sweep's results: give the sweep another results root "
                     "(--results_root, or results_root in its config), or move those results away")


# ------------------------------------------------------------------ scheduler
class Sweep:
    """Run jobs on a pool of GPUs, one job per GPU, retrying failures; append each attempt to state.jsonl.

    GPUs of one model still differ in energy for the same work, so the jobs of a comparison group (Job.group)
    keep to one GPU where they can: a group is bound to the GPU its first job starts on, and a free GPU
    takes, in order, the next job of a group bound to it, the next job of a group not bound yet (binding
    it), or else any job, so no GPU sits idle. combine_results.py corrects comparisons whose jobs still
    ran on different GPUs with each GPU's reference-work energy (measure_idle)."""

    def __init__(self, jobs, gpus, root, retries, poll_s=5.0, env=None):
        self.queue = deque(jobs)
        self.free = deque(gpus)
        self.root = root
        self.retries = retries
        self.poll_s = poll_s
        self.env = env if env is not None else os.environ
        self.running = {}            # Popen -> (job, gpu, start, attempt)
        self.attempts = {}
        self.bound = {}              # group -> GPU
        self.failed, self.finished = [], []
        os.makedirs(os.path.join(root, "logs"), exist_ok=True)
        self.state_path = os.path.join(root, "state.jsonl")

    def record(self, **row):
        with open(self.state_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def start(self, job, gpu):
        attempt = self.attempts.get(job.id, 0) + 1
        self.attempts[job.id] = attempt
        env = {**self.env, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1",
               "TOKENIZERS_PARALLELISM": "false"}
        log = open(os.path.join(self.root, "logs", f"{job.id}.log"), "a", encoding="utf-8")
        log.write(f"\n===== attempt {attempt} on GPU {gpu} at {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                  f"$ (cd {job.cwd} && {subprocess.list2cmdline(job.cmd)})\n")
        log.flush()
        kw = {"start_new_session": True} if os.name == "posix" else {}
        proc = subprocess.Popen(job.cmd, cwd=job.cwd, env=env, stdout=log, stderr=subprocess.STDOUT, **kw)
        log.close()
        self.running[proc] = (job, gpu, time.time(), attempt)
        print(f"[start] {job.id} on GPU {gpu} (attempt {attempt})", flush=True)

    def reap(self):
        for proc in [p for p in self.running if p.poll() is not None]:
            job, gpu, start, attempt = self.running.pop(proc)
            self.free.append(gpu)
            ok = proc.returncode == 0 and job.done()
            self.record(job=job.id, gpu=gpu, attempt=attempt, rc=proc.returncode, done=ok,
                        start=start, end=time.time(), out=job.out)
            mins = (time.time() - start) / 60
            if ok:
                self.finished.append(job)
                print(f"[done]  {job.id} on GPU {gpu} in {mins:.1f} min", flush=True)
            elif attempt <= self.retries:
                print(f"[retry] {job.id} (rc {proc.returncode}, incomplete) after {mins:.1f} min", flush=True)
                self.queue.append(job)
            else:
                self.failed.append(job)
                print(f"[FAIL]  {job.id} (rc {proc.returncode}) after {attempt} attempts; "
                      f"log: logs/{job.id}.log", flush=True)

    def pick(self, gpu):
        """The next job for a free GPU (see the class docstring), removed from the queue."""
        for want in ("bound here", "unbound", "any"):
            for job in self.queue:
                g = self.bound.get(job.group)
                if want == "any" or (want == "bound here" and g == gpu) or (want == "unbound" and g is None):
                    self.queue.remove(job)
                    self.bound.setdefault(job.group, gpu)
                    return job

    def run(self):
        while self.queue or self.running:
            self.reap()
            while self.queue and self.free:
                gpu = self.free.popleft()
                self.start(self.pick(gpu), gpu)
            if self.running:
                time.sleep(self.poll_s)
        return self.finished, self.failed

    def stop(self):
        for proc in list(self.running):
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGTERM)  # vase.py's eval_hf.py children too
                else:
                    proc.terminate()
            except (ProcessLookupError, PermissionError):
                pass


# ------------------------------------------------------------------ idle power
# Idle power, then the energy of a fixed reference workload: bf16 matmuls (compute, like prefill) and
# copies of a 256 MiB buffer (memory traffic, like decode), the same work on every GPU.
IDLE_CODE = """import json, sys
from scissorhands.energy import EnergyMeter
m = EnergyMeter(enabled=True, idle_seconds=float(sys.argv[1]))
out = {"idle_w": m.idle_w, "work_j": None, "work_s": None}
iters = int(sys.argv[2]) if len(sys.argv) > 2 else 0
if m.enabled and iters > 0:
    import torch
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    src = torch.empty(256 * 2 ** 20, device="cuda", dtype=torch.uint8)
    dst = torch.empty_like(src)
    for _ in range(20):
        x @ x
        dst.copy_(src)
    torch.cuda.synchronize()
    m.begin("work")
    for _ in range(iters):
        x @ x
        dst.copy_(src)
    torch.cuda.synchronize()
    e = m.end("work")
    out.update(work_j=e["gpu_j"], work_s=e["s"])
print(json.dumps(out))
"""
WORK_ITERS = 10000  # ~10 s on an A100


def measure_idle(gpus, root, seconds, py=None, work_iters=WORK_ITERS):
    """Idle power of each GPU, and its energy for a fixed reference workload, measured with Zeus
    before any job runs, into gpu_idle.json.

    combine_results.py subtracts idle W x time from every harness's energy to get its dynamic energy,
    so all three subtract the same figure on a GPU, and scales a comparison between jobs on different
    GPUs by each GPU's dynamic reference-work energy. scissorhands-kv also measures idle itself at the
    start of every job (same EnergyMeter); the table uses that only for a GPU missing from this file.
    GPUs already in the file are not measured again (a resumed sweep would measure them warm)."""
    path = os.path.join(root, "gpu_idle.json")
    idle = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            idle = json.load(f)
    todo = [g for g in gpus if str(g) not in idle]
    if not todo or seconds <= 0:
        return idle
    print(f"measuring idle power of GPUs {todo} for {seconds:g} s", flush=True)
    procs = {g: subprocess.Popen([py or sys.executable, "-c", IDLE_CODE, str(seconds), str(work_iters)], cwd=SH_DIR,
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)},
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for g in todo}
    for g, p in procs.items():
        out, err = p.communicate()
        try:
            res = json.loads(out.strip().splitlines()[-1])
            w = res["idle_w"]
        except (IndexError, ValueError, KeyError):
            res, w = {}, None
        if w is None:
            print(f"  GPU {g}: idle power unavailable (Zeus/NVML); VaSE dynamic energy will be blank\n"
                  f"  {err.strip()[-300:]}", flush=True)
            continue
        idle[str(g)] = {"idle_w": w, "seconds": seconds, "work_j": res.get("work_j"), "work_s": res.get("work_s"),
                        "work_iters": work_iters, "measured": time.strftime("%Y-%m-%d %H:%M:%S")}
        work = f", reference work {res['work_j']:.0f} J in {res['work_s']:.1f} s" if res.get("work_j") else ""
        print(f"  GPU {g}: {w:.1f} W idle{work}", flush=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(idle, f, indent=2)
    return idle


# ------------------------------------------------------------------ lock, prepare, aggregate
def acquire_lock(root):
    """One orchestrator per results root: two would start the same jobs twice."""
    path = os.path.join(root, "orchestrate.lock")
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        with open(path) as f:
            pid = int(f.read().strip() or 0)
        if pid and pid_alive(pid):
            raise SystemExit(f"another orchestrator (pid {pid}) is using {root}")
        os.remove(path)
        return acquire_lock(root)
    with os.fdopen(fd, "w") as f:
        f.write(str(os.getpid()))
    return path


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


def prepare(cfg):
    """Download the models and datasets, build the planted set and export the VaSE tasks."""
    py = sys.executable
    sc = cfg["scissorhands"]
    planted = os.path.normpath(os.path.join(SH_DIR, sc["planted_file"]))
    steps = []
    code = ("import sys\nfrom huggingface_hub import snapshot_download\nfrom datasets import load_dataset\n"
            "for m in sys.argv[1:]:\n    print('model', m, flush=True); snapshot_download(m)\n"
            "load_dataset('THUDM/LongBench-v2', split='train')\n"
            "load_dataset('HuggingFaceH4/MATH-500', split='test')\n"
            "load_dataset('openai/gsm8k', 'main', split='test')\n")
    steps.append(([py, "-c", code, *cfg["models"]], ROOT))
    if "planted" in cfg["tasks"] and not os.path.exists(planted):
        steps.append(([py, "make_planted.py", "--tokenizer", cfg["models"][0], "--out", planted], SH_DIR))
    shared = [t for t in ("gsm8k", "longbench_v2", "planted") if t in cfg["tasks"]]
    if {"vase", "h2o"} & set(cfg["harnesses"]) and shared:
        steps.append(([py, os.path.join("scripts", "export_tasks.py"), "--tasks", ",".join(shared),
                       "--tokenizer", cfg["models"][0], "--max_prompt_tokens", str(cfg["long_doc_prompt_tokens"]),
                       "--planted", planted], VASE_DIR))
    if "h2o" in cfg["harnesses"] and not cfg["h2o"].get("python"):
        # Tangram checkout + patch and the isolated env; safe to rerun.
        steps.append((["bash", "setup.sh"], H2O_DIR))
    for cmd, cwd in steps:
        print(f"$ (cd {cwd} && {subprocess.list2cmdline(cmd[:3] if cmd[1] == '-c' else cmd)} ...)", flush=True)
        subprocess.run(cmd, cwd=cwd, check=True)


def aggregate(root):
    rc = subprocess.run([sys.executable, os.path.join(ROOT, "combine_results.py"), root]).returncode
    vase_root = os.path.join(root, "vase")
    if os.path.isdir(vase_root):  # VaSE's own figures; best effort
        r = subprocess.run([sys.executable, "plot.py", "--results", vase_root], cwd=VASE_DIR)
        if r.returncode:
            print(f"plot.py failed (rc {r.returncode}); the combined table is unaffected", flush=True)
    return rc


# ------------------------------------------------------------------ main
def print_table(jobs, gpus):
    print(f"{'job':<70} {'est h':>6}  done")
    status = {j.id: "stale" if j.stale() else ("yes" if j.done() else "") for j in jobs}
    for j in jobs:
        print(f"{j.id:<70} {j.est_hours:6.1f}  {status[j.id]}")
    todo = [j for j in jobs if status[j.id] != "yes"]
    total = sum(j.est_hours for j in todo)
    by = {}
    for j in jobs:
        by[j.harness] = by.get(j.harness, 0) + 1
    print(f"\n{len(jobs)} jobs ({', '.join(f'{k} {v}' for k, v in sorted(by.items()))}); "
          f"{len(jobs) - len(todo)} done, {len(todo)} to run")
    print(f"rough estimate: {total:,.0f} GPU-hours, ~{total / max(1, len(gpus)) / 24:,.1f} days on "
          f"{len(gpus)} GPUs (calibrated on one A100 run; treat as an order of magnitude)")
    n_stale = sum(v == "stale" for v in status.values())
    if n_stale:
        print(f"{n_stale} jobs have results made with other settings (stale): the sweep won't start over "
              "them; give it another results root, or move them away")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--results_root", default=None, help="override the config's results_root")
    ap.add_argument("--gpus", default=None, help="comma list of GPU indices, overriding the config's")
    ap.add_argument("--n_examples", type=int, default=None, help="first N questions per task (0 = all)")
    ap.add_argument("--filter", default=None,
                    help="e.g. harness=vase,model=Qwen3-0.6B,task=math500|gsm8k,budget=512")
    ap.add_argument("--retries", type=int, default=None)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry_run", action="store_true", help="print the job table and estimate, run nothing")
    g.add_argument("--prepare", action="store_true", help="download models/datasets, export tasks and set up the H2O env, then exit")
    g.add_argument("--aggregate", action="store_true", help="only rebuild the combined table")
    ap.add_argument("--no_aggregate", action="store_true", help="skip the combined table after the sweep")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    gpus = [int(g) for g in a.gpus.split(",")] if a.gpus else None
    cfg = load_config(a.config, {"results_root": a.results_root, "gpus": gpus, "n_examples": a.n_examples,
                                 "retries": a.retries})
    root = os.path.abspath(cfg["results_root"])
    if a.prepare:
        return prepare(cfg)
    if a.aggregate:
        return aggregate(root)
    jobs = apply_filter(build_jobs(cfg), a.filter)
    if a.dry_run:
        print_table(jobs, cfg["gpus"])
        return 0
    check_stale(jobs, root)
    os.makedirs(root, exist_ok=True)
    lock = acquire_lock(root)
    try:
        todo = [j for j in jobs if not j.done()]
        print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run "
              f"on GPUs {cfg['gpus']}; results in {root}", flush=True)
        with open(os.path.join(root, "sweep_config.json"), "w", encoding="utf-8") as f:
            json.dump({"config": cfg, "filter": a.filter, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
        if todo:
            measure_idle(cfg["gpus"], root, cfg.get("idle_seconds", 10), work_iters=cfg.get("work_iters", WORK_ITERS))
        sweep = Sweep(todo, cfg["gpus"], root, cfg["retries"])
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            finished, failed = sweep.run()
        except KeyboardInterrupt:
            print("\nstopping: terminating running jobs (rerun the same command to resume)", flush=True)
            sweep.stop()
            raise SystemExit(130)
        print(f"\nsweep over: {len(finished)} done, {len(failed)} failed", flush=True)
        for j in failed:
            print(f"  failed: {j.id}  (logs/{j.id}.log)")
        if not a.no_aggregate:
            aggregate(root)
        return 1 if failed else 0
    finally:
        os.remove(lock)


if __name__ == "__main__":
    sys.exit(main())
