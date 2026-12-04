import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "profiling"))
from energy_decode import rotations, summarize  # noqa: E402


def test_every_impl_runs_first_equally_often_and_in_every_round():
    impls = ["a", "b", "c"]
    rounds = rotations(impls, 3)

    assert sorted(r[0] for r in rounds) == impls
    assert all(sorted(r) == impls for r in rounds)


def test_summary_is_per_step_and_power_is_energy_over_time():
    reps = [{"time_s": 2.0, "gpu_energy_j": 100.0}, {"time_s": 2.0, "gpu_energy_j": 120.0}]
    s = summarize(reps, window_len=100)

    assert s["j_per_step"]["mean"] == 1.1 and round(s["j_per_step"]["sd"], 4) == 0.1414
    assert s["ms_per_step"]["mean"] == 20.0
    assert s["avg_power_w"]["mean"] == 55.0
