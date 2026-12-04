"""GPU energy measurement for the eval harness, built on Zeus.

One `EnergyMonitor` is created per eval process (one process per GPU shard) and
shared by everything that measures energy in that process.
"""
try:
    from zeus.monitor import ZeusMonitor
except ImportError:  # only needed to measure (--zeus); summarizing works without it
    ZeusMonitor = None


class EnergyMonitor:
    """Measures time and energy of named windows on a single GPU.

    Windows can be nested or overlapping as long as their names differ. `end()`
    returns a plain dict so results can be written straight into the JSON outputs.

    CPU/DRAM energy is not measured: RAPL counters are per socket and shared by all
    concurrently running shard processes, so they cannot be attributed to one run.
    """

    def __init__(self, gpu_index: int):
        # `gpu_index` is the CUDA device the model runs on (`args.rank`), from
        # PyTorch's point of view, i.e. after CUDA_VISIBLE_DEVICES is applied.
        self.gpu_index = gpu_index
        if ZeusMonitor is None:
            raise ImportError("energy measurement (--zeus) needs Zeus: pip install zeus==0.16.0")
        # approx_instant_energy: windows shorter than NVML's energy-counter update
        # period (e.g. prefill of a short prompt) would otherwise read as 0 J; Zeus then
        # estimates them as instantaneous power x elapsed time.
        self._monitor = ZeusMonitor(
            gpu_indices=[gpu_index],
            cpu_indices=[],
            approx_instant_energy=True,
        )

    def begin(self, name: str) -> None:
        """Start window `name`. Waits for queued GPU work first, so it isn't counted."""
        self._monitor.begin_window(name)

    def end(self, name: str) -> dict:
        """End window `name` and return {"time_s": seconds, "gpu_energy_j": joules}.

        Waits for the GPU work launched inside the window to finish before reading the
        energy counter, so the window covers all of it.
        """
        measurement = self._monitor.end_window(name)
        return {
            "time_s": measurement.time,
            "gpu_energy_j": measurement.gpu_energy[self.gpu_index],
        }


PHASES = ("prefill", "decode", "postprocess")


def summarize_energy(batch_energy: list[dict], generated_tokens: int, n_correct: int) -> dict:
    """Aggregate per-batch energy records (as written to other_info["batch_energy"]).

    batch_energy:     one record per batch, each batch counted once (not once per rollout).
    generated_tokens: generated tokens over all rollouts of those batches (sum of generate_lens).
    n_correct:        correct answers over all rollouts of those batches.

    Ratios with a zero denominator, and phases missing from any batch (e.g. runs that used
    model.generate instead of batch_exist_generate), are None.
    """
    if not batch_energy:
        raise ValueError("no batch energy records to summarize")

    def ratio(num, den):
        return num / den if num is not None and den else None

    def phase_sum(phase, key):
        if not all(phase in b for b in batch_energy):
            return None
        return sum(b[phase][key] for b in batch_energy)

    def token_sum(key):
        if not all(key in b for b in batch_energy):
            return None
        return sum(b[key] for b in batch_energy)

    total_j = sum(b["gpu_energy_j"] for b in batch_energy)
    time_s = sum(b["time_s"] for b in batch_energy)
    phase_j = {p: phase_sum(p, "gpu_energy_j") for p in PHASES}

    return {
        "n_batches": len(batch_energy),
        "total_energy_j": total_j,
        "time_s": time_s,
        **{f"{p}_energy_j": phase_j[p] for p in PHASES},
        "energy_per_batch_j": total_j / len(batch_energy),
        "avg_power_w": ratio(total_j, time_s),
        "j_per_token": ratio(total_j, generated_tokens),
        "prefill_j_per_prompt_token": ratio(phase_j["prefill"], token_sum("prefill_tokens")),
        "decode_j_per_decode_token": ratio(phase_j["decode"], token_sum("decode_tokens")),
        "j_per_correct": ratio(total_j, n_correct),
    }


# (label, metric key, scale, format) for overall_summary.txt; aggregate_results.py parses
# these labels, so keep them in sync if renamed.
ENERGY_SUMMARY_LINES = (
    ("Energy batches", "n_batches", 1, "{:d}"),
    ("Total energy (kJ)", "total_energy_j", 1e-3, "{:.3f}"),
    ("Prefill energy (kJ)", "prefill_energy_j", 1e-3, "{:.3f}"),
    ("Decode energy (kJ)", "decode_energy_j", 1e-3, "{:.3f}"),
    ("Postprocess energy (kJ)", "postprocess_energy_j", 1e-3, "{:.3f}"),
    ("Avg energy per batch (J)", "energy_per_batch_j", 1, "{:.1f}"),
    ("Avg power (W)", "avg_power_w", 1, "{:.1f}"),
    ("Energy per token (J)", "j_per_token", 1, "{:.4f}"),
    ("Prefill energy per prompt token (J)", "prefill_j_per_prompt_token", 1, "{:.5f}"),
    ("Decode energy per decode token (J)", "decode_j_per_decode_token", 1, "{:.4f}"),
    ("Energy per correct answer (J)", "j_per_correct", 1, "{:.1f}"),
)


def format_energy_summary(metrics: dict) -> list[str]:
    """Render summarize_energy() output as 'Label: value' lines (N/A for None)."""
    lines = []
    for label, key, scale, fmt in ENERGY_SUMMARY_LINES:
        value = metrics[key]
        lines.append(f"{label}: {'N/A' if value is None else fmt.format(value * scale if scale != 1 else value)}")
    return lines
