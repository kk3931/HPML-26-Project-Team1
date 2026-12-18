import json
import os
import sys

import pytest
from zeus.monitor import Measurement

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import energy_utils  # noqa: E402
from energy_utils import EnergyMonitor  # noqa: E402


class FakeZeusMonitor:
    """Stands in for ZeusMonitor (no GPU needed); returns real Zeus Measurements."""

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.open_windows = []
        self.next_measurement = None

    def begin_window(self, key):
        self.open_windows.append(key)

    def end_window(self, key):
        if key not in self.open_windows:
            raise ValueError(f"Measurement window '{key}' does not exist")
        self.open_windows.remove(key)
        return self.next_measurement


@pytest.fixture
def fake_zeus(monkeypatch):
    created = []

    def factory(**kwargs):
        monitor = FakeZeusMonitor(**kwargs)
        created.append(monitor)
        return monitor

    monkeypatch.setattr(energy_utils, "ZeusMonitor", factory)
    return created


def test_monitors_only_the_requested_gpu(fake_zeus):
    EnergyMonitor(gpu_index=3)

    kwargs = fake_zeus[0].init_kwargs
    assert kwargs["gpu_indices"] == [3]
    assert kwargs["cpu_indices"] == []  # shared RAPL counters are not attributable
    assert kwargs["approx_instant_energy"] is True  # short prefill windows


def test_end_returns_time_and_energy_of_that_gpu(fake_zeus):
    monitor = EnergyMonitor(gpu_index=3)
    fake_zeus[0].next_measurement = Measurement(time=2.5, gpu_energy={3: 410.0})

    monitor.begin("batch")
    result = monitor.end("batch")

    assert result == {"time_s": 2.5, "gpu_energy_j": 410.0}


def test_result_is_json_serializable(fake_zeus):
    monitor = EnergyMonitor(gpu_index=0)
    fake_zeus[0].next_measurement = Measurement(time=1.0, gpu_energy={0: 12.5})

    monitor.begin("batch")
    result = monitor.end("batch")

    assert json.loads(json.dumps(result)) == result


def test_nested_windows_are_independent(fake_zeus):
    monitor = EnergyMonitor(gpu_index=0)
    zeus = fake_zeus[0]

    monitor.begin("batch")
    monitor.begin("prefill")
    zeus.next_measurement = Measurement(time=0.1, gpu_energy={0: 5.0})
    prefill = monitor.end("prefill")
    zeus.next_measurement = Measurement(time=3.0, gpu_energy={0: 300.0})
    batch = monitor.end("batch")

    assert prefill["gpu_energy_j"] == 5.0
    assert batch["gpu_energy_j"] == 300.0
    assert zeus.open_windows == []


def test_ending_unknown_window_raises(fake_zeus):
    monitor = EnergyMonitor(gpu_index=0)

    with pytest.raises(ValueError, match="does not exist"):
        monitor.end("never-started")


# --- summarize_energy / format_energy_summary ---

from energy_utils import format_energy_summary, summarize_energy  # noqa: E402


def batch(total_j, time_s, prefill_j, decode_j, post_j, prefill_tokens, decode_tokens):
    return {
        "time_s": time_s, "gpu_energy_j": total_j,
        "prefill": {"time_s": 0.1, "gpu_energy_j": prefill_j},
        "decode": {"time_s": time_s - 0.2, "gpu_energy_j": decode_j},
        "postprocess": {"time_s": 0.1, "gpu_energy_j": post_j},
        "prefill_tokens": prefill_tokens, "decode_tokens": decode_tokens,
    }


TWO_BATCHES = [
    batch(1000.0, 10.0, 20.0, 979.0, 1.0, prefill_tokens=200, decode_tokens=1900),
    batch(3000.0, 30.0, 40.0, 2959.0, 1.0, prefill_tokens=400, decode_tokens=5900),
]


def test_summarize_energy_totals_and_ratios():
    m = summarize_energy(TWO_BATCHES, generated_tokens=8000, n_correct=8)

    assert m["n_batches"] == 2
    assert m["total_energy_j"] == 4000.0
    assert m["time_s"] == 40.0
    assert m["prefill_energy_j"] == 60.0
    assert m["decode_energy_j"] == 3938.0
    assert m["postprocess_energy_j"] == 2.0
    assert m["energy_per_batch_j"] == 2000.0
    assert m["avg_power_w"] == 100.0
    assert m["j_per_token"] == 0.5
    assert m["prefill_j_per_prompt_token"] == 60.0 / 600
    assert m["decode_j_per_decode_token"] == 3938.0 / 7800
    assert m["j_per_correct"] == 500.0


def test_summarize_energy_no_correct_answers_gives_none():
    m = summarize_energy(TWO_BATCHES, generated_tokens=8000, n_correct=0)

    assert m["j_per_correct"] is None
    assert m["total_energy_j"] == 4000.0


def test_summarize_energy_without_phases_gives_none_for_phase_metrics():
    # model.generate() path: only the batch total is recorded
    plain = [{"time_s": 10.0, "gpu_energy_j": 1000.0}, {"time_s": 10.0, "gpu_energy_j": 1000.0}]

    m = summarize_energy(plain, generated_tokens=1000, n_correct=1)

    assert m["prefill_energy_j"] is None and m["decode_energy_j"] is None
    assert m["prefill_j_per_prompt_token"] is None and m["decode_j_per_decode_token"] is None
    assert m["j_per_token"] == 2.0


def test_summarize_energy_rejects_empty():
    with pytest.raises(ValueError):
        summarize_energy([], generated_tokens=0, n_correct=0)


def test_format_energy_summary_scales_kj_and_marks_none():
    lines = format_energy_summary(summarize_energy(TWO_BATCHES, generated_tokens=8000, n_correct=0))

    assert "Energy batches: 2" in lines
    assert "Total energy (kJ): 4.000" in lines
    assert "Avg energy per batch (J): 2000.0" in lines
    assert "Energy per token (J): 0.5000" in lines
    assert "Energy per correct answer (J): N/A" in lines


def test_monitor_without_zeus_installed_raises_clear_error(monkeypatch):
    monkeypatch.setattr(energy_utils, "ZeusMonitor", None)

    with pytest.raises(ImportError, match="--zeus"):
        EnergyMonitor(gpu_index=0)
