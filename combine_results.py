#!/usr/bin/env python3
"""One table for a sweep's results from all harnesses: combined.csv and combined.md in the results root.

    uv run python combine_results.py sweep_results/full

Reads what orchestrate.py's jobs write:
    scissorhands/{model}/{task}/{method}_b{budget}.jsonl            one row per question
    vase/{task}/{model}/max_tokens_{N}/n_{Q}/{impl}/{method}/{task}_bs{bs}_{config}/metrics.json (+ config.json)
    h2o/{model}/{task}/{method}_b{budget}.jsonl                     one record per question, then a summary
    lru/{model}/{task}/{method}_b{budget}.jsonl                     one row per question (like scissorhands)

One row per (harness, model, task, method, budget). The harnesses keep their own protocols, so compare
methods within a harness first; the `protocol` column says how they differ. Energy is GPU energy from
Zeus; "per answer" divides by answers generated (VaSE generates several rollouts per question, batched,
so its time and energy per answer are shares of a batch).
"""
import csv
import glob
import json
import os
import re
import sys

VASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "hpml_26_project_team1", "eval",
                        "reasoning_tasks")
sys.path.insert(0, VASE_DIR)
from plot import RESIDUAL, kv_stats  # noqa: E402  (VaSE's cache arithmetic)

# The same columns, with the same definitions, for both harnesses. Energy is GPU energy from Zeus;
# "dyn_" is dynamic energy, total minus idle power x time. Compression is per KV head (per layer):
#   tokens_seen_per_answer   prompt + generated tokens: what a full cache would hold at the end
#   peak_kv_tokens_per_head  the most tokens a head held at once
#   evicted_pct              share of the tokens written to the cache that eviction removed
# scissorhands-kv measures its cache and its idle power (per job); for VaSE they are computed from
# answer lengths and the budget (plot.kv_stats), and idle power is orchestrate.py's gpu_idle.json.
# Phases: prefill (the prompt's forward pass and the first token) and decode (the rest):
#   dyn_prefill_j_per_answer, dyn_decode_j_per_answer   a phase's dynamic energy per answer
#   accuracy_se          standard error of accuracy over questions (a question's score is the mean of
#                        its answers), so the uncertainty from the question sample
# Cache, measured in both harnesses (scissorhands-kv's cache.py, VaSE's EvictCache):
#   eviction_s_per_answer  time spent evicting per answer, all layers
#   needle_seen_end        planted: share of (layer, KV head) pairs whose cache held the fact when the
#                          answer's last token was produced
#   kept_by_position       share of each tenth of the sequence still cached at the end, over the
#                          answers that evicted (10 values, JSON list in the csv)
# H2O (vLLM/Tangram) measures energy per answer and per phase (Zeus windows split at the first decode
# step), with idle power from gpu_idle.json, like VaSE. Its peak and evicted % are measured at each
# compaction (cache lengths before and after, per layer and KV-head group), and its eviction time with
# CUDA events around the keep decision, score accumulation and compaction. Its kept positions stay
# inside Tangram, so needle_seen_end and kept_by_position are blank (and it doesn't run planted). Its
# errors count failed questions plus those excluded because the prompt and answer room didn't fit.
# lru-kv (harness lru) writes one row per question like scissorhands-kv (ROW_KEYS maps its field names):
# energy, idle power per job, peak KV per head and kept_by_position are measured; evicted % divides its
# evicted count (summed over layers and KV heads) by the model's layers x KV heads; needle_seen_end and
# graph_captures are blank.
# Decode path (decode, graph_captures): whether a config's decode steps were replayed from CUDA graphs.
#   scissorhands  cudagraph when run with --cuda_graph (recorded in its rows' run settings), with the mean
#                 graphs captured per answer (1, plus one per 512 tokens a full cache grows); else eager;
#                 none in long_doc_mode choice, which reads the answer from the prefill's logits
#   vase          cudagraph for the eviction methods under impl cudagraph; dense runs eagerly (VaSE graphs
#                 only its eviction cache), so its "control" configs (an eviction method at budget = max
#                 tokens: graphed, never evicting) are a graphed no-eviction reference as well
#   h2o           cudagraph: vLLM's default, which the runner doesn't turn off. Not read from the run.
# Graph capture runs inside each answer's measured time for scissorhands and VaSE (a capture is about
# one step's work, against thousands of steps); vLLM captures once when the engine starts, outside it.
# Comparison with VaSE's control (vase eviction rows only; blank elsewhere), the same as the baseline
# columns but against the same method's control config: acc_delta_vs_control, acc_delta_vs_control_se,
# dyn_energy_saved_vs_control_pct, dyn_energy_saved_vs_control_se, same_questions_as_control,
# same_gpu_as_control. Against dense, VaSE's energy saved also includes graph vs eager decoding; against
# control it is the eviction's effect alone. A VaSE config is compared only with a dense or control run
# with as many rollouts per question.
# Idle power, which dynamic energy subtracts: every harness uses orchestrate.py's per-GPU reading
# (gpu_idle.json), so the three subtract the same figure for the same GPU. scissorhands-kv also measures
# idle itself at the start of each job (idle_w_job). When gpu_idle.json has no reading for the GPU of one
# of a (model, task)'s scissorhands-kv configs (or orchestrate.py's state.jsonl doesn't say which GPU ran
# it), all of that (model, task)'s scissorhands-kv configs use their jobs' own readings instead, so a
# config and its baseline subtract idle power read the same way.
# Columns that follow from these are left out: J per correct answer (J/answer / accuracy), J per
# generated token (J/answer / generated tokens), power (J/answer / s/answer), compression ratio
# (tokens seen / peak tokens held), peak KV MB (peak tokens x the model's KV bytes per token). Also left
# out as low value: eviction count (set by answer length and budget; evicted_pct says the same), the
# planted fact after prefill (always 1 in VaSE, which never evicts in prefill), total energy by phase
# (dynamic shows the method's effect), and the protocol text (in combined.md's header).
COLUMNS = ["model", "task", "harness", "method", "budget", "decode", "graph_captures", "n_questions",
           "answers_per_question", "accuracy", "accuracy_se",
           "j_per_answer", "dyn_j_per_answer", "dyn_j_per_correct",
           "dyn_prefill_j_per_answer", "dyn_decode_j_per_answer", "idle_w", "idle_w_job",
           "s_per_answer", "prefill_s_per_answer", "decode_s_per_answer", "avg_generated_tokens",
           "tokens_seen_per_answer", "peak_kv_tokens_per_head", "peak_kv_mb_per_answer", "evicted_pct",
           "peak_gpu_mb",
           "eviction_s_per_answer", "needle_seen_end", "kept_by_position", "truncated_pct",
           "acc_delta", "acc_delta_se", "dyn_energy_saved_pct", "dyn_energy_saved_se",
           "acc_delta_vs_control", "acc_delta_vs_control_se",
           "dyn_energy_saved_vs_control_pct", "dyn_energy_saved_vs_control_se",
           "same_questions_as_baseline", "same_gpu_as_baseline", "same_questions_as_control",
           "same_gpu_as_control", "gpu_energy_factor",
           "errors", "gpu_index", "source"]
# Time by phase, per answer: prefill (the prompt and the first token) and decode (the rest), the same split
# as the energy columns. VaSE's are shares of a batch.
#   peak_kv_mb_per_answer  peak_kv_tokens_per_head x the model's KV bytes per token per head (K and V, every
#                          layer and KV head, bf16): the KV cache one answer needed at its peak, comparable
#                          across harnesses, unlike peak_gpu_mb
# GPU differences: gpu_energy_factor is the row's GPU's dynamic energy for orchestrate.py's fixed reference
# workload, over the median GPU's. When a config and its baseline ran on different GPUs
# (same_gpu_as_baseline False), dyn_energy_saved_pct and its se divide each side's energy by its GPU's
# factor first; the plain energy columns stay as measured.
# Comparison with the harness's no-eviction baseline (same model and task), question by question over
# the questions both answered (a question's score is the mean of its answers):
#   acc_delta                   accuracy minus the baseline's, in points of accuracy share (0.02 = 2 points)
#   acc_delta_se                its paired standard error: sd of the per-question differences / sqrt(n), much
#                               smaller than the two accuracy_se combined, since both answer the same questions
#   dyn_energy_saved_pct        100 x (1 - this config's dynamic J per answer / the baseline's)
#   dyn_energy_saved_se         its standard error from the per-question energies (ratio estimator, paired
#                               on the same questions); covers question-to-question variation, not
#                               run-to-run or GPU-to-GPU variation
# peak_gpu_mb: the most GPU memory allocated while generating (weights + KV cache + activations), measured;
# scissorhands-kv holds one answer at a time, VaSE a batch of rollouts, so compare within a harness.
#   same_questions_as_baseline  False if either side lacks questions the other answered (errors, limits),
#                               so the plain accuracy and energy columns cover different questions
# truncated_pct: answers cut off at the generation limit (no final answer; eviction can make a model ramble).
BASELINE = {"scissorhands": "full", "vase": "dense", "h2o": "dense", "lru": "full"}
PROTOCOL = {
    "scissorhands": "1 greedy answer per question; scissorhands-kv attention loop; grader scissorhands/grading.py"
                    "; long-document tasks: the last 'The correct answer is (X)' of a free-text answer "
                    "(or the A-D logits, with long_doc_mode = choice)",
    "vase": "answers per question and decoding from the sweep config's [vase] rollouts / greedy (default: "
            "8-16 sampled rollouts, Qwen3 generation defaults), batched; flash-attn; "
            "grader Utils/grader.py on \\boxed{}",
    "h2o": "1 greedy answer per question; vLLM (Tangram) with FlashAttention, batch 1; H2O heavy hitters "
           "scored over all prefill queries, re-evicting every 32 decode steps; grader baselines/h2o/evaluation/"
           "adapters.py; prompts never truncated (too long: excluded)",
    "lru": "1 greedy answer per question; lru-kv attention loop (LRU: evict the token whose last above-average "
           "attention is oldest; 4 sink tokens kept); lru_pq adds span pooling and, on long documents, "
           "question-aware scoring; grader lru/math_grade.py (Math-Verify when installed); long-document "
           "tasks: the last 'The correct answer is (X)' of a free-text answer",
}
TASK_FROM_VASE = {"math": "math500"}
METHOD_ORDER = ["full", "scissorhands", "random", "recent", "lru", "lru_pq", "dense", "range_sink_sample_attn",
                "cur_resample_gauss", "cur_fixed_gauss", "attn_rkv", "attn", "h2o"]

# Where scissorhands-kv and lru-kv rows keep the same quantity (both write one row per question).
# kv_evicted: how the row tells what eviction removed: tokens kept per head at the end (scissorhands-kv),
# or tokens evicted summed over every layer and KV head (lru-kv; divided by layers x KV heads here).
ROW_KEYS = {
    "scissorhands": {"correct": "judge", "peak": "peak_kv_tokens_per_head", "evict_s": "compress_s",
                     "hit_cap": "hit_max_tokens", "kv_evicted": "final_kv_tokens_per_head"},
    "lru": {"correct": "correct", "peak": "peak_kv_tokens", "evict_s": "evict_s",
            "hit_cap": "hit_cap", "kv_evicted": "evicted"},
}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def ratio(a, b):
    return a / b if a is not None and b else None


def std_error(scores):
    """Standard error of the mean of per-question scores (None for fewer than two questions)."""
    n = len(scores)
    if n < 2:
        return None
    m = sum(scores) / n
    return (sum((x - m) ** 2 for x in scores) / (n - 1) / n) ** 0.5


def dyn(j, idle_w, s):
    return j - idle_w * s if j is not None and idle_w is not None and s is not None else None


def phase_columns(answers, prefill_j, decode_j, prefill_s, decode_s, idle_w):
    return {"dyn_prefill_j_per_answer": ratio(dyn(prefill_j, idle_w, prefill_s), answers),
            "dyn_decode_j_per_answer": ratio(dyn(decode_j, idle_w, decode_s), answers)}


def mean_kept(lists):
    lists = [k for k in lists if k]
    return [round(sum(col) / len(lists), 4) for col in zip(*lists)] if lists else None


def gpu_by_output(root):
    """{output path: GPU index} from orchestrate.py's state.jsonl (the last successful attempt)."""
    out = {}
    path = os.path.join(root, "state.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("done"):
                    out[os.path.normcase(os.path.abspath(r["out"]))] = r.get("gpu")
    return out


def scissorhands_answer_dyn(r, idle_w):
    """An answer's dynamic energy with idle power idle_w. The answer's measured window is recovered from
    the row's own subtraction (dynamic = total - its idle x window); without one, prefill + decode time."""
    total, own_dyn, own_idle = r.get("energy_total_j"), r.get("energy_dynamic_j"), r.get("gpu_idle_w")
    if total is None or idle_w is None:
        return own_dyn
    if own_dyn is not None and own_idle:
        s = (total - own_dyn) / own_idle
    elif r.get("prefill_s") is not None and r.get("decode_s") is not None:
        s = r["prefill_s"] + r["decode_s"]
    else:
        return own_dyn
    return total - idle_w * s


def scissorhands_decode(rs):
    """The decode column: cudagraph or eager from the rows' run settings; none in choice mode, where
    the answer is read from the prefill's logits and nothing is decoded."""
    runs = [r.get("run") or {} for r in rs]
    if all(run.get("mode") == "choice" for run in runs):
        return "none"
    return "cudagraph" if any(run.get("cuda_graph") for run in runs) else "eager"


def scissorhands_files(root, gpus, harness="scissorhands"):
    """[(path, model, task, method, budget, usable rows, error rows, GPU)] of the results files with rows
    (scissorhands-kv's, or lru-kv's, which have the same layout)."""
    files = []
    for path in sorted(glob.glob(os.path.join(root, harness, "*", "*", "*_b*.jsonl"))):
        model = os.path.basename(os.path.dirname(os.path.dirname(path)))
        task = os.path.basename(os.path.dirname(path))
        method, budget = re.fullmatch(r"(.+)_b([^_]+)\.jsonl", os.path.basename(path)).groups()
        good, errors = {}, 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("error"):
                    errors += 1
                else:
                    good[r["_id"]] = r  # a resumed file keeps the last row per question
        if good:
            files.append((path, model, task, method, budget, list(good.values()), errors,
                          gpus.get(os.path.normcase(os.path.abspath(path)))))
    return files


def evicted_pct(model, rs, k):
    """Share of the tokens written to the cache that eviction removed, over a config's answers."""
    seen = sum((r.get("prompt_tokens") or 0) + (r.get("new_tokens") or 0) for r in rs)
    if not seen:
        return None
    if k["kv_evicted"] == "evicted":          # lru-kv: summed over layers and KV heads
        shape = kv_shape(model)
        if shape is None:
            return None
        per_head = sum(r.get("evicted") or 0 for r in rs) / (shape[0] * shape[1])
        return 100 * per_head / seen
    kept = sum(r.get("final_kv_tokens_per_head") or 0 for r in rs)
    return 100 * (seen - kept) / seen if kept else None


def lru_rows(root, gpus):
    """lru-kv's configs: the same columns, from its rows (ROW_KEYS)."""
    return scissorhands_rows(root, gpus, harness="lru")


def scissorhands_rows(root, gpus, harness="scissorhands"):
    k = ROW_KEYS[harness]
    rows, idle = [], load_idle(root)
    files = scissorhands_files(root, gpus, harness)
    # (model, task)s with a config that has no sweep reading: there every config uses its job's own
    no_sweep = {(model, task) for _, model, task, _, _, _, _, gpu in files
                if gpu is None or idle.get(str(gpu)) is None}
    for path, model, task, method, budget, rs, errors, gpu in files:
        idle_job = mean([r.get("gpu_idle_w") for r in rs])
        idle_w = idle_job if (model, task) in no_sweep else idle[str(gpu)]
        qdyn = {r["_id"]: scissorhands_answer_dyn(r, idle_w) for r in rs}
        total_j = total_or_none(rs, "energy_total_j")
        dyn_j = sum(qdyn.values()) if None not in qdyn.values() else None
        decode = scissorhands_decode(rs)
        n_correct = sum(bool(r.get(k["correct"])) for r in rs)
        new_tokens = sum(r.get("new_tokens") or 0 for r in rs)
        seen = sum((r.get("prompt_tokens") or 0) + (r.get("new_tokens") or 0) for r in rs)
        peak = sum(r.get(k["peak"]) or 0 for r in rs)
        rows.append({
            "model": model, "task": task, "harness": harness, "method": method, "budget": budget,
            "decode": decode,
            "graph_captures": mean([r.get("graph_captures") for r in rs]) if decode == "cudagraph" else None,
            "n_questions": len(rs), "answers_per_question": 1, "accuracy": n_correct / len(rs),
            "accuracy_se": std_error([float(bool(r.get(k["correct"]))) for r in rs]),
            **energy_columns(total_j, dyn_j, len(rs), n_correct),
            "idle_w": idle_w, "idle_w_job": idle_job,
            **phase_columns(len(rs), total_or_none(rs, "energy_prefill_j"), total_or_none(rs, "energy_decode_j"),
                            total_or_none(rs, "prefill_s"), total_or_none(rs, "decode_s"), idle_w),
            "s_per_answer": mean([(r.get("prefill_s") or 0) + (r.get("decode_s") or 0) for r in rs]),
            "prefill_s_per_answer": ratio(total_or_none(rs, "prefill_s"), len(rs)),
            "decode_s_per_answer": ratio(total_or_none(rs, "decode_s"), len(rs)),
            "avg_generated_tokens": new_tokens / len(rs),
            **kv_columns(seen / len(rs), peak / len(rs) if peak else None, evicted_pct(model, rs, k)),
            "eviction_s_per_answer": mean([r.get(k["evict_s"]) for r in rs]),
            "needle_seen_end": mean([r.get("needle_seen_end") for r in rs]),
            "kept_by_position": mean_kept([r.get("kept_by_position") for r in rs]),
            "peak_gpu_mb": max((r["peak_gpu_mb"] for r in rs if r.get("peak_gpu_mb") is not None), default=None),
            "truncated_pct": 100 * mean([float(r[k["hit_cap"]]) if r.get(k["hit_cap"]) is not None
                                         else None for r in rs]) if any(r.get(k["hit_cap"]) is not None
                                                                        for r in rs) else None,
            "_scores": {r["_id"]: float(bool(r.get(k["correct"]))) for r in rs},
            "_dyn": qdyn,
            "errors": errors, "gpu_index": gpu,
            "source": os.path.relpath(path, root),
        })
    return rows


def total_or_none(rows, key):
    vals = [r.get(key) for r in rows]
    return sum(vals) if vals and all(v is not None for v in vals) else None


def energy_columns(total_j, dyn_j, answers, n_correct):
    return {"j_per_answer": ratio(total_j, answers), "dyn_j_per_answer": ratio(dyn_j, answers),
            "dyn_j_per_correct": ratio(dyn_j, n_correct)}


def kv_columns(seen, peak, evicted_pct):
    """The compression columns from mean tokens seen and mean peak tokens held per answer."""
    return {"tokens_seen_per_answer": seen, "peak_kv_tokens_per_head": peak, "evicted_pct": evicted_pct}


def vase_tokens_seen(per_question_path):
    """Mean prompt + generated tokens per rollout (the prompt length is prefill_tokens / rollouts, so
    this needs runs with --zeus, as plot.kv_stats does); None without energy records."""
    total = n = 0
    with open(per_question_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            e = row.get("energy")
            if not e:
                return None
            prompt = e["prefill_tokens"] // len(row["generate_len"])
            total += sum(prompt + g for g in row["generate_len"])
            n += len(row["generate_len"])
    return total / n if n else None


def vase_per_question(per_question_path, max_tokens=None, idle_w=None):
    """From per_question.jsonl:
      scores     {question: mean correctness over all its rollouts}
      dyn        {question: dynamic J per answer} (None without energy records or idle power)
      truncated  % of rollouts that reached max_tokens (prompt + generated; None without energy
                 records, which give the prompt length as prefill_tokens / rollouts)
      phases     totals over all batches {prefill_j, decode_j, prefill_s, decode_s}; None without
                 energy records"""
    by_q, tot = {}, {"prefill_j": 0.0, "decode_j": 0.0, "prefill_s": 0.0, "decode_s": 0.0}
    dyn_q, n_q = {}, {}
    cut = n_ans = 0
    has_energy = True
    with open(per_question_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q, k = row["question"], len(row["generate_len"])
            by_q.setdefault(q, []).extend(float(c) for c in row["correct"])
            e = row.get("energy")
            if not e or "prefill" not in e:
                has_energy = False
                continue
            if max_tokens:
                prompt = e["prefill_tokens"] // k
                cut += sum(prompt + g >= max_tokens for g in row["generate_len"])
                n_ans += k
            if idle_w is not None and "gpu_energy_j" in e and "time_s" in e:
                dyn_q[q] = dyn_q.get(q, 0.0) + e["gpu_energy_j"] - idle_w * e["time_s"]
                n_q[q] = n_q.get(q, 0) + k
            for p in ("prefill", "decode"):
                tot[p + "_j"] += e.get(p, {}).get("gpu_energy_j", 0.0)
                tot[p + "_s"] += e.get(p, {}).get("time_s", 0.0)
    if not has_energy:
        tot.update(prefill_j=None, decode_j=None, prefill_s=None, decode_s=None)
    scores = {q: sum(v) / len(v) for q, v in sorted(by_q.items())}
    dyn = {q: dyn_q[q] / n_q[q] if has_energy and q in dyn_q else None for q in scores}
    truncated = 100 * cut / n_ans if has_energy and n_ans else None
    return scores, dyn, truncated, tot


def read_gpu_file(root):
    path = os.path.join(root, "gpu_idle.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_idle(root):
    return {k: v.get("idle_w") for k, v in read_gpu_file(root).items()}


def gpu_energy_factors(root):
    """{GPU: its dynamic reference-work energy / the median GPU's}, for GPUs with a measurement."""
    work = {}
    for g, v in read_gpu_file(root).items():
        if v.get("work_j") is not None and v.get("work_s") is not None and v.get("idle_w") is not None:
            dyn_j = v["work_j"] - v["idle_w"] * v["work_s"]
            if dyn_j > 0:
                work[g] = dyn_j
    if not work:
        return {}
    vals = sorted(work.values())
    mid = len(vals) // 2
    median = vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2
    return {g: j / median for g, j in work.items()}


# (layers, KV heads, head dim) of the sweep's models; other models are read from their cached config.
KV_SHAPE = {"Qwen3-0.6B": (28, 8, 128), "Qwen3-1.7B": (28, 8, 128), "Qwen3-4B": (36, 8, 128),
            "Qwen3-8B": (36, 8, 128), "Qwen3-14B": (40, 8, 128), "Qwen3-32B": (64, 8, 128),
            "Qwen3-4B-Instruct-2507": (36, 8, 128)}
KV_DTYPE_BYTES = 2  # bfloat16, the sweep's dtype


def kv_shape(model):
    """(layers, KV heads, head dim) of the model, or None if unknown."""
    shape = KV_SHAPE.get(model)
    if shape is None:
        try:
            from transformers import AutoConfig
            c = AutoConfig.from_pretrained(f"Qwen/{model}", local_files_only=True)
            shape = (c.num_hidden_layers, c.num_key_value_heads,
                     getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads)
        except Exception:
            return None
    return shape


def kv_bytes_per_token_per_head(model):
    """K and V of one token in every layer and KV head, per head of the peak count (bytes); None if the
    model's shape is unknown."""
    shape = kv_shape(model)
    if shape is None:
        return None
    layers, kv_heads, head_dim = shape
    return 2 * layers * kv_heads * head_dim * KV_DTYPE_BYTES


def add_kv_mb(rows):
    for r in rows:
        per = kv_bytes_per_token_per_head(r["model"])
        peak = r.get("peak_kv_tokens_per_head")
        r["peak_kv_mb_per_answer"] = peak * per / 2 ** 20 if peak is not None and per else None


def vase_rows(root):
    rows, idle = [], load_idle(root)
    pattern = os.path.join(root, "vase", "*", "*", "max_tokens_*", "n_*", "*", "*", "*", "metrics.json")
    for path in sorted(glob.glob(pattern)):
        cfg_dir = os.path.dirname(path)
        parts = os.path.relpath(cfg_dir, os.path.join(root, "vase")).split(os.sep)
        vtask, model, max_tokens, _, impl, method, name = parts
        max_tokens = int(max_tokens.rsplit("_", 1)[1])  # max_tokens_8192
        m = re.search(r"_budget=(\d+)", name)
        budget = "dense" if m is None else ("control" if int(m.group(1)) >= max_tokens else m.group(1))
        with open(path, encoding="utf-8") as f:
            met = json.load(f)
        gpu, residual = None, RESIDUAL
        if os.path.exists(os.path.join(cfg_dir, "config.json")):
            with open(os.path.join(cfg_dir, "config.json"), encoding="utf-8") as f:
                config = json.load(f)
            gpu = config.get("provenance", {}).get("gpu_index")
            cli = config.get("params", {}).get("cli_params", [])
            if "--residual_length" in cli:
                residual = int(cli[cli.index("--residual_length") + 1])
        n, runs = met["n_examples"], met["total_run"]
        answers = n * runs
        n_correct = round(met["acc_mean"] * answers)
        e = met.get("energy") or {}
        total_j = e.get("total_energy_j")
        idle_w = idle.get(str(gpu)) if gpu is not None else None
        dyn_j = total_j - idle_w * e["time_s"] if total_j is not None and idle_w is not None and e.get("time_s") else None
        evicted = peak = seen = None
        scores, qdyn, truncated, ph = {}, {}, None, {}
        pq = os.path.join(cfg_dir, "per_question.jsonl")
        if os.path.exists(pq):
            evicted, peak = kv_stats(pq, None if m is None else int(m.group(1)), residual)
            seen = vase_tokens_seen(pq)
            scores, qdyn, truncated, ph = vase_per_question(pq, max_tokens, idle_w)
        cache = met.get("cache") or {}
        rows.append({
            "model": model, "task": TASK_FROM_VASE.get(vtask, vtask), "harness": "vase", "method": method,
            "budget": budget,
            # VaSE builds graphs only for its eviction cache (impls.impl_options): dense decodes eagerly
            "decode": "cudagraph" if impl == "cudagraph" and method != "dense" else "eager",
            "graph_captures": None, "n_questions": n, "answers_per_question": runs, "accuracy": met["acc_mean"],
            "accuracy_se": std_error(list(scores.values())),
            **energy_columns(total_j, dyn_j, answers, n_correct), "idle_w": idle_w, "idle_w_job": None,
            **phase_columns(answers, ph.get("prefill_j"), ph.get("decode_j"), ph.get("prefill_s"),
                            ph.get("decode_s"), idle_w),
            "s_per_answer": ratio(met.get("total_time_s"), answers),
            "prefill_s_per_answer": ratio(ph.get("prefill_s"), answers),
            "decode_s_per_answer": ratio(ph.get("decode_s"), answers),
            "avg_generated_tokens": met.get("avg_generate_len"),
            **kv_columns(seen, peak, evicted),
            **{k: cache.get(k) for k in ("eviction_s_per_answer", "needle_seen_end", "kept_by_position",
                                         "peak_gpu_mb")},
            "truncated_pct": truncated, "_scores": scores, "_dyn": qdyn,
            "errors": 0,
            "gpu_index": gpu, "source": os.path.relpath(path, root),
        })
    return rows


def h2o_rows(root, gpus):
    rows, idle = [], load_idle(root)
    for path in sorted(glob.glob(os.path.join(root, "h2o", "*", "*", "*_b*.jsonl"))):
        model = os.path.basename(os.path.dirname(os.path.dirname(path)))
        task = os.path.basename(os.path.dirname(path))
        method, budget = re.fullmatch(r"(.+)_b([^_]+)\.jsonl", os.path.basename(path)).groups()
        rs, summary = [], {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("record_type") == "summary":
                    summary = r
                elif r.get("record_type") == "sample" and r.get("status") in ("completed", "output-capped"):
                    rs.append(r)
        if not rs:
            continue
        gpu = gpus.get(os.path.normcase(os.path.abspath(path)))
        idle_w = idle.get(str(gpu)) if gpu is not None else None
        score = {r["sample_id"]: float(r.get("correct") is True) for r in rs}
        qdyn = {r["sample_id"]: dyn(r.get("gpu_energy_joules"), idle_w, r.get("latency_seconds")) for r in rs}
        n_correct = int(sum(score.values()))
        total_j = total_or_none(rs, "gpu_energy_joules")
        dyn_j = sum(qdyn.values()) if None not in qdyn.values() else None
        peaks = [r["peak_allocated_gpu_memory_bytes"] for r in rs if r.get("peak_allocated_gpu_memory_bytes")]
        seen = [(r.get("input_tokens") or 0) + (r.get("output_tokens") or 0) for r in rs]
        # Cache columns need records from the instrumented runner (older files lack the keys). A peak
        # of None there means nothing was compacted (dense, or under budget): every token was held.
        measured = all("peak_kv_tokens_per_head" in r for r in rs)
        peak = mean([r["peak_kv_tokens_per_head"] or s for r, s in zip(rs, seen)]) if measured else None
        evicted = (100 * sum(r.get("evicted_tokens_per_head") or 0 for r in rs) / sum(seen)
                   if measured and sum(seen) else None)
        rows.append({
            "model": model, "task": task, "harness": "h2o", "method": method, "budget": budget,
            "decode": "cudagraph", "graph_captures": None,  # vLLM's default (not read from the run)
            "n_questions": len(rs), "answers_per_question": 1, "accuracy": n_correct / len(rs),
            "accuracy_se": std_error(list(score.values())),
            **energy_columns(total_j, dyn_j, len(rs), n_correct), "idle_w": idle_w, "idle_w_job": None,
            **phase_columns(len(rs), total_or_none(rs, "prefill_gpu_energy_joules"),
                            total_or_none(rs, "decode_gpu_energy_joules"),
                            total_or_none(rs, "prefill_window_seconds"),
                            total_or_none(rs, "decode_window_seconds"), idle_w),
            "s_per_answer": mean([r.get("latency_seconds") for r in rs]),
            "prefill_s_per_answer": ratio(total_or_none(rs, "prefill_window_seconds"), len(rs)),
            "decode_s_per_answer": ratio(total_or_none(rs, "decode_window_seconds"), len(rs)),
            "avg_generated_tokens": mean([r.get("output_tokens") for r in rs]),
            **kv_columns(mean(seen), peak, evicted),
            "eviction_s_per_answer": mean([r.get("eviction_seconds") for r in rs]),
            "needle_seen_end": None, "kept_by_position": None,
            "peak_gpu_mb": max(peaks) / 2 ** 20 if peaks else None,
            "truncated_pct": 100 * mean([float(bool(r.get("hit_output_token_limit"))) for r in rs]),
            "_scores": score, "_dyn": qdyn,
            "errors": (summary.get("failed_samples") or 0) + (summary.get("excluded_samples") or 0),
            "gpu_index": gpu, "source": os.path.relpath(path, root),
        })
    return rows


def compare(r, b, scores, dyn, b_scores, b_dyn):
    """Row r against reference row b, question by question: (acc_delta, acc_delta_se, dyn_energy_saved_pct,
    dyn_energy_saved_se, same_questions, same_gpu). Energy is scaled by each GPU's factor when they differ."""
    same_gpu = None
    scale_mine = scale_theirs = 1.0
    if r.get("gpu_index") is not None and b.get("gpu_index") is not None:
        same_gpu = str(r["gpu_index"]) == str(b["gpu_index"])
        if not same_gpu and r["gpu_energy_factor"] and b["gpu_energy_factor"]:
            scale_mine, scale_theirs = 1 / r["gpu_energy_factor"], 1 / b["gpu_energy_factor"]
    same_q = set(scores) == set(b_scores)
    acc = acc_se = saved = saved_se = None
    common = sorted(set(scores) & set(b_scores), key=str)
    if common:
        d = [scores[q] - b_scores[q] for q in common]
        acc, acc_se = sum(d) / len(d), std_error(d)
        mine, theirs = [dyn.get(q) for q in common], [b_dyn.get(q) for q in common]
        if None not in mine and None not in theirs and sum(theirs):
            mine = [m * scale_mine for m in mine]
            theirs = [t * scale_theirs for t in theirs]
            ratio_ = sum(mine) / sum(theirs)
            saved = 100 * (1 - ratio_)
            n = len(common)
            if n >= 2:
                # ratio estimator: SE(R) = sqrt(sum (m - R b)^2 / (n (n - 1))) / mean(b)
                resid = sum((m - ratio_ * b) ** 2 for m, b in zip(mine, theirs))
                saved_se = 100 * (resid / (n * (n - 1))) ** 0.5 / abs(sum(theirs) / n)
    return acc, acc_se, saved, saved_se, same_q, same_gpu


def add_baseline_columns(rows, factors=None):
    """Fill the comparison columns from each row's per-question scores and dynamic energy (the
    private _scores and _dyn, which are dropped here): against the harness's no-eviction baseline, and
    for VaSE's eviction configs also against the same method's control. factors: gpu_energy_factors()."""
    factors = factors or {}
    data = [(r.pop("_scores", {}), r.pop("_dyn", {})) for r in rows]
    # With the rollouts per question in the key, a VaSE config is never compared with a reference that
    # answered each question a different number of times (a results root with both, from two sweeps)
    base = {(r["model"], r["task"], r["harness"], r["answers_per_question"]): i for i, r in enumerate(rows)
            if r["method"] == BASELINE[r["harness"]]}
    control = {(r["model"], r["task"], r["method"], r["answers_per_question"]): i for i, r in enumerate(rows)
               if r["harness"] == "vase" and r["budget"] == "control"}
    for r in rows:
        r["gpu_energy_factor"] = factors.get(str(r["gpu_index"])) if r.get("gpu_index") is not None else None
    for r, (scores, dyn) in zip(rows, data):
        r.update(acc_delta=None, acc_delta_se=None, dyn_energy_saved_pct=None, dyn_energy_saved_se=None,
                 same_questions_as_baseline=None, same_gpu_as_baseline=None,
                 acc_delta_vs_control=None, acc_delta_vs_control_se=None,
                 dyn_energy_saved_vs_control_pct=None, dyn_energy_saved_vs_control_se=None,
                 same_questions_as_control=None, same_gpu_as_control=None)
        i = base.get((r["model"], r["task"], r["harness"], r["answers_per_question"]))
        if i is not None:
            (r["acc_delta"], r["acc_delta_se"], r["dyn_energy_saved_pct"], r["dyn_energy_saved_se"],
             r["same_questions_as_baseline"], r["same_gpu_as_baseline"]) = compare(r, rows[i], scores, dyn, *data[i])
        j = (control.get((r["model"], r["task"], r["method"], r["answers_per_question"]))
             if r["harness"] == "vase" else None)
        if j is not None and str(r["budget"]).isdigit():
            (r["acc_delta_vs_control"], r["acc_delta_vs_control_se"], r["dyn_energy_saved_vs_control_pct"],
             r["dyn_energy_saved_vs_control_se"], r["same_questions_as_control"],
             r["same_gpu_as_control"]) = compare(r, rows[j], scores, dyn, *data[j])


def sort_key(r):
    b = r["budget"]
    return (r["model"], r["task"], r["harness"],
            METHOD_ORDER.index(r["method"]) if r["method"] in METHOD_ORDER else 99,
            int(b) if str(b).isdigit() else (-1 if b in ("full", "dense") else 10**9))


def fmt(v, digits=3):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{digits}g}" if abs(v) < 1000 else f"{v:,.0f}"
    return str(v)


def write_md(rows, path):
    lines = ["# Combined sweep results", "",
             "Accuracy, GPU energy and KV compression per (model, task); compare methods within a harness first "
             f"(protocols: scissorhands: {PROTOCOL['scissorhands']}. vase: {PROTOCOL['vase']}. "
             f"h2o: {PROTOCOL['h2o']}. lru: {PROTOCOL['lru']}).", "",
             "dyn = dynamic energy, total minus idle power x time. tokens seen = prompt + generated tokens; peak "
             "= the most KV tokens a head held; evicted % = share of the tokens written to the cache that "
             "eviction removed. scissorhands-kv and H2O measure peak; for VaSE peak and evicted % are "
             "computed from answer lengths and the budget. Idle power is measured per GPU at the start of the "
             "sweep and is the same for every harness on a GPU (where the sweep has no reading for one of a "
             "model and task's scissorhands-kv configs, all of them use their jobs' own readings). needle end = share of (layer, KV head) pairs holding the planted fact at the last token.", "",
             "Δacc vs base = accuracy minus the no-eviction baseline's (scissorhands: full, vase and h2o: dense), in "
             "points, "
             "over the questions both answered, with its paired standard error; * = the two configs answered "
             "different question sets, so their plain accuracy and energy columns are not like for like. dyn "
             "energy saved % = 1 - dynamic J per answer / the baseline's, on the same questions, ± its standard "
             "error over questions. peak GPU MB = the most GPU memory allocated while generating (VaSE holds a "
             "batch of rollouts, scissorhands-kv one answer); peak KV MB = peak KV/head x the model's KV bytes "
             "per token per head, the cache one answer needed, comparable across harnesses. truncated % = "
             "answers cut off at the generation limit. prefill / decode s = time per answer by phase (prefill "
             "includes the first token). † = the config and its baseline ran on different GPUs; the energy "
             "saved is corrected by each GPU's energy for a fixed reference workload (GPU factor). * and † mark "
             "the vs control columns the same way, against the control config.", "",
             "decode = whether decode steps were replayed from CUDA graphs (cudagraph) or launched from Python "
             "(eager), or none (scissorhands-kv's choice mode reads the answer from the prompt's logits); graphs = graphs captured per answer (scissorhands-kv). VaSE graphs only its eviction "
             "cache, so its dense baseline decodes eagerly and its energy saved vs dense includes graph vs "
             "eager decoding; vs control compares against the same method at budget = max tokens (graphed, "
             "never evicting), the eviction's effect alone. H2O's cudagraph is vLLM's default, not read from "
             "the run. Graph capture is inside each answer's time for scissorhands-kv and VaSE (about one "
             "step's work per capture); vLLM captures once at engine start, outside it.", ""]
    head = ["harness", "method", "budget", "decode", "graphs", "n", "ans/q", "acc ± se", "Δacc vs base ± se",
            "dyn energy saved % ± se", "truncated %", "Δacc vs control ± se", "dyn saved vs control % ± se", "J/answer", "dyn J/answer", "dyn J/correct",
            "dyn prefill J/ans", "dyn decode J/ans", "idle W", "s/answer", "prefill s/ans", "decode s/ans",
            "gen tokens", "tokens seen", "peak KV/head", "peak KV MB", "evicted %", "peak GPU MB", "evict s/ans",
            "needle end", "kept 1st/last tenth", "errors", "GPU", "GPU factor"]
    key = None
    for r in rows:
        if (r["model"], r["task"]) != key:
            key = (r["model"], r["task"])
            lines += ["", f"## {r['model']} / {r['task']}", "", "| " + " | ".join(head) + " |",
                      "|" + "---|" * len(head)]
        acc = f"{100 * r['accuracy']:.1f}%" if r["accuracy"] is not None else ""
        if acc and r.get("accuracy_se") is not None:
            acc += f" ± {100 * r['accuracy_se']:.1f}"
        k = r.get("kept_by_position")
        kept = f"{k[0]:.2f} / {k[-1]:.2f}" if k else ""
        delta = ""
        if r.get("acc_delta") is not None:
            delta = f"{100 * r['acc_delta']:+.1f}"
            if r.get("acc_delta_se") is not None:
                delta += f" ± {100 * r['acc_delta_se']:.1f}"
            if r.get("same_questions_as_baseline") is False:
                delta += " *"
        saved = fmt(r["dyn_energy_saved_pct"])
        if saved and r.get("dyn_energy_saved_se") is not None:
            saved += f" ± {r['dyn_energy_saved_se']:.1f}"
        if saved and r.get("same_gpu_as_baseline") is False:
            saved += " †"
        c_delta = ""
        if r.get("acc_delta_vs_control") is not None:
            c_delta = f"{100 * r['acc_delta_vs_control']:+.1f}"
            if r.get("acc_delta_vs_control_se") is not None:
                c_delta += f" ± {100 * r['acc_delta_vs_control_se']:.1f}"
            if r.get("same_questions_as_control") is False:
                c_delta += " *"
        c_saved = fmt(r["dyn_energy_saved_vs_control_pct"])
        if c_saved and r.get("dyn_energy_saved_vs_control_se") is not None:
            c_saved += f" ± {r['dyn_energy_saved_vs_control_se']:.1f}"
        if c_saved and r.get("same_gpu_as_control") is False:
            c_saved += " †"
        cells = [r["harness"], r["method"], r["budget"], r["decode"], fmt(r["graph_captures"]), r["n_questions"],
                 r["answers_per_question"], acc, delta, saved, fmt(r["truncated_pct"]), c_delta, c_saved, fmt(r["j_per_answer"]), fmt(r["dyn_j_per_answer"]), fmt(r["dyn_j_per_correct"]),
                 fmt(r["dyn_prefill_j_per_answer"]), fmt(r["dyn_decode_j_per_answer"]), fmt(r["idle_w"]),
                 fmt(r["s_per_answer"]), fmt(r["prefill_s_per_answer"]), fmt(r["decode_s_per_answer"]),
                 fmt(r["avg_generated_tokens"], 4), fmt(r["tokens_seen_per_answer"], 4),
                 fmt(r["peak_kv_tokens_per_head"], 4), fmt(r["peak_kv_mb_per_answer"]), fmt(r["evicted_pct"]),
                 fmt(r["peak_gpu_mb"]), fmt(r["eviction_s_per_answer"]), fmt(r["needle_seen_end"]), kept,
                 r["errors"], fmt(r["gpu_index"]), fmt(r["gpu_energy_factor"])]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def combine(root):
    root = os.path.abspath(root)
    gpus = gpu_by_output(root)
    rows = sorted(scissorhands_rows(root, gpus) + vase_rows(root) + h2o_rows(root, gpus) + lru_rows(root, gpus),
                  key=sort_key)
    add_kv_mb(rows)
    add_baseline_columns(rows, gpu_energy_factors(root))
    with open(os.path.join(root, "combined.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows({**r, "kept_by_position": json.dumps(r["kept_by_position"])
                     if r.get("kept_by_position") is not None else None} for r in rows)
    write_md(rows, os.path.join(root, "combined.md"))
    print(f"{len(rows)} configs -> {os.path.join(root, 'combined.csv')} and combined.md")
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    combine(sys.argv[1])
