"""Pieces both evals share: model loading, warm-up, repeats, profiling, row fields.

measure() runs one prompt `repeat` times and row_fields() turns the runs into
the JSON fields every result row carries. With repeat > 1 the energy and time
fields are means over the repeats, with standard deviations beside them;
greedy decoding is deterministic, so text and accuracy come from the first run.
"""

from __future__ import annotations

import json
import statistics
import time
import traceback
from pathlib import Path
from typing import Optional

import torch

from . import profiling

# energy and timing fields averaged over repeats
_MEAN_FIELDS = ("energy_prefill_j", "energy_decode_j", "energy_total_j",
                "energy_dynamic_j", "prefill_s", "decode_s")


def load_model(name: str, revision: Optional[str], dtype: str, score_chunk: int,
               attn_fp32: bool = False, cuda_graph: bool = False):
    """Tokenizer, HF model, LRULM wrapper and the GPU memory the weights take (MB)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .model import LRULM

    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=getattr(torch, dtype),
        device_map="cuda" if torch.cuda.is_available() else "cpu",
    ).eval()
    weights_mb = (torch.cuda.memory_allocated() / 2 ** 20
                  if torch.cuda.is_available() else None)
    return tok, model, LRULM(model, tok, score_chunk=score_chunk, attn_fp32=attn_fp32,
                                   cuda_graph=cuda_graph), weights_mb


def warmup(lm, ids, cfg, n: int, **gen_kwargs):
    """Untimed runs so CUDA kernels, the allocator and GPU clocks settle first."""
    if n <= 0:
        return
    kw = dict(gen_kwargs, meter=None)
    if kw.get("max_new_tokens"):
        kw["max_new_tokens"] = min(16, kw["max_new_tokens"])
    t0 = time.perf_counter()
    for _ in range(n):
        if isinstance(ids, (list, tuple)):
            lm.generate_batch(list(ids), cfg, **kw)
        else:
            lm.generate(ids, cfg, **kw)
    print(f"warm-up: {n} run(s), {time.perf_counter() - t0:.1f} s")


def measure(lm, ids, cfg, meter, repeat: int = 1, **gen_kwargs):
    """Run one prompt `repeat` times. Returns a list of per-run dicts."""
    runs = []
    for _ in range(max(1, repeat)):
        t0 = time.perf_counter()
        text, stats, logits = lm.generate(ids, cfg, meter=meter, **gen_kwargs)
        wall = time.perf_counter() - t0
        samples = meter.pop_samples() if (meter is not None and meter.enabled) else {}
        runs.append({"text": text, "stats": stats, "logits": logits,
                     "wall_s": wall, "samples": samples})
    return runs


_SHARE_FIELDS = ("energy_prefill_j", "energy_decode_j", "energy_total_j",
                 "energy_dynamic_j", "prefill_s", "decode_s")


def measure_batch(lm, ids_list, cfg, meter, repeat: int = 1, **gen_kwargs):
    """Run several prompts as one batch, `repeat` times. Returns per-run dicts."""
    runs = []
    for _ in range(max(1, repeat)):
        t0 = time.perf_counter()
        texts, stats, logits = lm.generate_batch(ids_list, cfg, meter=meter, **gen_kwargs)
        wall = time.perf_counter() - t0
        samples = meter.pop_samples() if (meter is not None and meter.enabled) else {}
        runs.append({"texts": texts, "stats": stats, "logits": logits,
                     "wall_s": wall, "samples": samples})
    return runs


def batch_row_fields(runs, row: int) -> dict:
    """Row fields for one prompt of a batch.

    The GPU works on every row at once, so a row is charged an equal share of
    the batch's time and energy (batch value / batch size): summed over rows,
    totals and J/correct come out right. The batch's own values are kept as
    batch_* fields.
    """
    import dataclasses
    b = runs[0]["stats"][row].batch_size
    per_row = []
    for r in runs:
        st = r["stats"][row]
        share = {f: (getattr(st, f) / b if getattr(st, f) is not None else None)
                 for f in _SHARE_FIELDS}
        per_row.append({"text": r["texts"][row], "logits": (r["logits"][row] if r["logits"] else None),
                        "stats": dataclasses.replace(st, **share),
                        "wall_s": r["wall_s"] / b, "samples": r["samples"]})
    row_ = row_fields(per_row)
    first = runs[0]
    st0 = first["stats"][row]
    total_new = sum(s.new_tokens for s in first["stats"])
    row_.update({
        "batch_size": b,
        "batch_prefill_s": st0.prefill_s, "batch_decode_s": st0.decode_s,
        "batch_energy_j": st0.energy_total_j, "batch_wall_s": first["wall_s"],
        "batch_new_tokens": total_new,
        # throughput of the whole batch; a single row's tok/s means little here
        "decode_tok_s": (total_new / st0.decode_s) if st0.decode_s else None,
        "energy_per_token_j": None,
    })
    return row_


def _mean_std(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    return statistics.fmean(vals), (statistics.stdev(vals) if len(vals) > 1 else None)


def row_fields(runs) -> dict:
    """The stats fields every result row carries, from measure()'s runs."""
    first = runs[0]
    s = first["stats"]
    row = {
        "prompt_tokens": s.prompt_tokens, "new_tokens": s.new_tokens,
        "hit_cap": s.hit_cap,
        "decode_tok_s": (s.new_tokens / s.decode_s) if s.decode_s else None,
        "prefill_s": s.prefill_s, "decode_s": s.decode_s,
        "evict_s": s.evict_s, "evicted": s.evicted,
        "peak_kv_tokens": s.peak_kv_tokens, "final_kv_mb": s.final_kv_mb,
        "peak_gpu_mb": s.peak_gpu_mb,
        "mean_staleness": s.mean_staleness,
        "never_used_share": s.never_used_share,
        "kept_by_position": s.kept_by_position,
        "energy_prefill_j": s.energy_prefill_j,
        "energy_decode_j": s.energy_decode_j,
        "energy_total_j": s.energy_total_j,
        "energy_dynamic_j": s.energy_dynamic_j,
        "energy_per_token_j": s.energy_per_token_j,
        "gpu_idle_w": s.gpu_idle_w,
        "wall_s": first["wall_s"],
    }

    # GPU utilization, memory-bandwidth busy %, power and clock per phase
    for phase in ("prefill", "decode"):
        w = first["samples"].get(phase) or {}
        row[f"gpu_util_{phase}"] = w.get("gpu_util")
        row[f"mem_util_{phase}"] = w.get("mem_util")
        row[f"power_{phase}_w"] = w.get("power_w")
        row[f"sm_clock_{phase}_mhz"] = w.get("sm_clock_mhz")
    maxes = [w.get("power_max_w") for w in first["samples"].values() if w.get("power_max_w")]
    row["power_max_w"] = max(maxes) if maxes else None
    used = [w.get("mem_used_mb") for w in first["samples"].values() if w.get("mem_used_mb")]
    row["nvml_mem_used_mb"] = max(used) if used else None

    # repeats: means replace single values, spread kept beside them
    row["reps"] = len(runs)
    if len(runs) > 1:
        for f in _MEAN_FIELDS:
            m, sd = _mean_std([getattr(r["stats"], f) for r in runs])
            row[f] = m
            row[f"{f}_std"] = sd
        m, sd = _mean_std([r["wall_s"] for r in runs])
        row["wall_s"], row["wall_s_std"] = m, sd
        row["rep_energy_j"] = [r["stats"].energy_total_j for r in runs]
        row["rep_wall_s"] = [r["wall_s"] for r in runs]
        row["outputs_identical"] = all(r["text"] == first["text"] for r in runs)

    # average power over the whole answer, from the (mean) energy and time
    secs = (row["prefill_s"] or 0) + (row["decode_s"] or 0)
    row["avg_power_w"] = (row["energy_total_j"] / secs
                          if row["energy_total_j"] and secs else None)
    return row


# ------------------------------------------------------------------ profiling

def _dev_time(e, attr):
    """Device time in µs; the attribute name changed across torch releases."""
    for a in (attr.replace("cuda", "device"), attr):
        v = getattr(e, a, None)
        if v is not None:
            return v
    return 0.0


def profile(lm, ids, cfg, path_stem: Path, decode_skip: Optional[int] = None,
            decode_active: int = 48, **gen_kwargs) -> Optional[dict]:
    """One untimed run under torch.profiler.

    decode_skip=None profiles the whole run (right for long prompts and short
    answers). An integer profiles only a window of `decode_active` decode steps
    after skipping prefill and `decode_skip` steps: tracing hundreds of decode
    steps records millions of events and can run the machine out of memory.
    Pick decode_skip so the window falls where eviction is happening.

    Writes <stem>.profile.json (time per region, kernel launches, CPU-GPU syncs,
    GPU busy share) and <stem>.profile.txt (top ops).
    Never raises: a profiling failure must not stop a sweep.
    """
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity
    from torch.profiler import profile as tprofile

    acts = [ProfilerActivity.CPU]
    on_gpu = torch.cuda.is_available()
    if on_gpu:
        acts.append(ProfilerActivity.CUDA)
    out_json = Path(str(path_stem) + ".profile.json")
    out_txt = Path(str(path_stem) + ".profile.txt")
    if out_json.exists() and "error" not in out_json.read_text()[:20]:
        print(f"profile: {out_json.name} already exists, skipped (resumed run)")
        return None
    profiling.ENABLED = True
    try:
        kw = dict(gen_kwargs, meter=None)
        windowed = decode_skip is not None
        times: list = []
        if windowed:
            from torch.profiler import schedule
            warm = 2
            first = 1 + decode_skip + warm          # step index of the first active step
            kw["max_new_tokens"] = min(kw.get("max_new_tokens") or 10 ** 9,
                                       decode_skip + warm + decode_active + 1)
            sched = schedule(skip_first=1 + decode_skip, wait=0, warmup=warm,
                             active=decode_active, repeat=1)
            prof_ctx = tprofile(activities=acts, schedule=sched)
        else:
            prof_ctx = tprofile(activities=acts)
        with prof_ctx as prof:
            def on_step():
                if on_gpu:
                    torch.cuda.synchronize()
                times.append(time.perf_counter())
                prof.step()
            t0 = time.perf_counter()
            hook = on_step if windowed else None
            if isinstance(ids, (list, tuple)):          # a batch: profile it as one
                _, all_stats, _ = lm.generate_batch(list(ids), cfg, on_step=hook, **kw)
                stats = max(all_stats, key=lambda s: s.new_tokens)
            else:
                _, stats, _ = lm.generate(ids, cfg, on_step=hook, **kw)
            if on_gpu:
                torch.cuda.synchronize()
            wall = time.perf_counter() - t0
        active_steps = None
        if windowed:
            # times[i] is when step i ended; step 0 is prefill
            last = min(first + decode_active - 1, len(times) - 1)
            active_steps = last - first + 1
            if active_steps <= 0:
                raise RuntimeError(f"generation stopped before the profiled window "
                                   f"({len(times) - 1} decode steps, window starts at {first - 1})")
            wall = times[last] - times[first - 1]

        avgs = prof.key_averages()
        regions, kernel_us, launches, syncs, memcpy = {}, 0.0, 0, 0, 0
        for e in avgs:
            key = e.key
            if key in ("prefill", "decode") or ("/" in key and key.split("/")[0] in ("prefill", "decode")):
                r = regions.setdefault(key, {"calls": 0, "cpu_ms": 0.0, "gpu_ms": 0.0})
                r["calls"] += e.count
                r["cpu_ms"] += e.cpu_time_total / 1000
                r["gpu_ms"] = max(r["gpu_ms"], _dev_time(e, "cuda_time_total") / 1000)
                continue
            if key in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC"):
                launches += e.count
            elif key in ("cudaStreamSynchronize", "cudaDeviceSynchronize",
                         "cudaEventSynchronize"):
                syncs += e.count
            elif key == "cudaMemcpyAsync":
                memcpy += e.count
            # count each kernel once: only GPU-side entries, not the CPU ops that launched them
            if getattr(e, "device_type", None) == DeviceType.CUDA:
                kernel_us += _dev_time(e, "self_cuda_time_total")

        # share of each phase's GPU (or CPU, without a GPU) time per region
        for phase in ("prefill", "decode"):
            parts = {k: v for k, v in regions.items() if k.startswith(phase + "/")}
            basis = "gpu_ms"
            tot = sum(v[basis] for v in parts.values())
            if not tot:                     # CPU-only run, or GPU times unavailable
                basis = "cpu_ms"
                tot = sum(v[basis] for v in parts.values())
            for v in parts.values():
                v["share_basis"] = basis
            for v in parts.values():
                v["share"] = (v[basis] / tot) if tot else None

        if windowed:
            per_tok = active_steps
            ms_tok = wall * 1000 / active_steps
        else:
            per_tok = max(1, stats.new_tokens)
            ms_tok = (stats.decode_s * 1000 / stats.new_tokens) if stats.new_tokens else None
        summary = {
            "prompt_tokens": stats.prompt_tokens, "new_tokens": stats.new_tokens,
            "batch_size": stats.batch_size,
            "budget": cfg.budget, "policy": cfg.policy,
            "window": ({"decode_skip": decode_skip, "active_steps": active_steps,
                        "cache_tokens_at_window": stats.prompt_tokens + decode_skip + 2}
                       if windowed else None),
            "wall_s": wall, "prefill_s": stats.prefill_s, "decode_s": stats.decode_s,
            "kernel_ms": kernel_us / 1000,
            "gpu_busy": (kernel_us / 1e6 / wall) if (on_gpu and wall) else None,
            "kernel_launches": launches, "syncs": syncs, "memcpy_calls": memcpy,
            "launches_per_token": launches / (per_tok if windowed else
                                              max(1, stats.prompt_tokens + stats.new_tokens)),
            "syncs_per_decode_token": syncs / per_tok,
            "decode_ms_per_token": ms_tok,
            "regions": regions,
            "note": ("decode window only; " if windowed else "") +
                    "profiled run is untimed and slower than measured runs; use shares, not absolutes",
        }
        out_json.write_text(json.dumps(summary, indent=1))
        sort_by = "self_cuda_time_total" if on_gpu else "self_cpu_time_total"
        try:
            table = avgs.table(sort_by=sort_by, row_limit=40)
        except Exception:
            table = avgs.table(sort_by="self_cpu_time_total", row_limit=40)
        out_txt.write_text(table)
        busy = summary["gpu_busy"]
        print(f"profile: {launches} kernel launches, {syncs} syncs, "
              f"GPU busy {busy:.0%} -> {out_json.name}" if busy is not None else
              f"profile: written to {out_json.name}")
        return summary
    except Exception:
        err = traceback.format_exc()
        out_json.write_text(json.dumps({"error": err}))
        print(f"profile failed (sweep continues):\n{err}")
        return None
    finally:
        profiling.ENABLED = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
