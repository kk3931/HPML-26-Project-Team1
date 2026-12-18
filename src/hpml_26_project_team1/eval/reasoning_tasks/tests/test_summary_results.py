import json
import os
import subprocess
import sys

import pytest

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HARNESS)
from energy_utils import format_energy_summary, summarize_energy  # noqa: E402
from summary_results import merge_shard_files  # noqa: E402


def write_shard(run_dir, shard_start, lens, times, energy=None):
    with open(os.path.join(run_dir, f"completions_shard{shard_start}.jsonl"), "w") as f:
        for k in range(len(lens)):
            f.write(json.dumps({"completion": f"s{shard_start}-{k}"}) + "\n")
    info = {"generate_lens": lens, "batch_times": times}
    if energy is not None:
        info["batch_energy"] = energy
    with open(os.path.join(run_dir, f"other_info_shard{shard_start}.json"), "w") as f:
        json.dump(info, f)


def e(j):
    return {"time_s": 1.0, "gpu_energy_j": float(j)}


def test_merge_keeps_energy_in_question_order(tmp_path):
    # shard 100 must come after shard 0 and before shard 250 (numeric, not lexicographic)
    write_shard(tmp_path, 250, [3], [3.0], [e(3)])
    write_shard(tmp_path, 0, [1], [1.0], [e(1)])
    write_shard(tmp_path, 100, [2], [2.0], [e(2)])

    merge_shard_files(str(tmp_path))

    merged = json.load(open(tmp_path / "other_info.json"))
    assert merged["generate_lens"] == [1, 2, 3]
    assert merged["batch_times"] == [1.0, 2.0, 3.0]
    assert merged["batch_energy"] == [e(1), e(2), e(3)]
    completions = [json.loads(l)["completion"] for l in open(tmp_path / "completions.jsonl")]
    assert completions == ["s0-0", "s100-0", "s250-0"]


def test_merge_omits_energy_if_any_shard_lacks_it(tmp_path):
    write_shard(tmp_path, 0, [1], [1.0], [e(1)])
    write_shard(tmp_path, 100, [2], [2.0], energy=None)

    merge_shard_files(str(tmp_path))

    merged = json.load(open(tmp_path / "other_info.json"))
    assert "batch_energy" not in merged
    assert merged["generate_lens"] == [1, 2]


def write_overall_summary(path, acc, energy_lines):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "overall_summary.txt"), "w") as f:
        f.write("# Examples: 2\nTotal_run: 8\nAverage Acc: %.2f%%\nNo ans count: 0\n"
                "Average generate length: 900\n" % acc)
        for line in energy_lines:
            f.write(line + "\n")


def test_aggregate_results_shows_energy_columns(tmp_path):
    batches = [
        {"time_s": 10.0, "gpu_energy_j": 1000.0,
         "prefill": {"time_s": 0.1, "gpu_energy_j": 20.0},
         "decode": {"time_s": 9.8, "gpu_energy_j": 979.0},
         "postprocess": {"time_s": 0.1, "gpu_energy_j": 1.0},
         "prefill_tokens": 200, "decode_tokens": 1900},
    ]
    lines = format_energy_summary(summarize_energy(batches, generated_tokens=2000, n_correct=4))
    write_overall_summary(tmp_path / "Qwen3-0.6B" / "vase" / "math_bs8_budget=512", 50.0, lines)
    write_overall_summary(tmp_path / "Qwen3-0.6B" / "old" / "math_bs8_dense", 60.0, [])  # pre-energy

    out = subprocess.run([sys.executable, os.path.join(HARNESS, "aggregate_results.py"), str(tmp_path)],
                         capture_output=True, text=True, check=True).stdout.splitlines()

    header = out[0].split()
    for col in ("kJ", "J/batch", "J/tok", "J/correct", "W"):
        assert col in header
    vase = next(l for l in out if "budget=512" in l).split()
    assert vase[-7:] == ["1.000", "0.020", "0.979", "1000.0", "0.5000", "250.0", "100.0"]
    old = next(l for l in out if "math_bs8_dense" in l).split()
    assert old[-7:] == ["N/A"] * 7


def test_per_question_rows_align_energy_correctness_and_lengths(tmp_path):
    import numpy as np
    from summary_results import write_per_question

    # 4 runs in 2 groups of bs=2, 3 questions
    correct = np.array([[1, 0, 1], [0, 0, 1], [1, 1, 0], [1, 0, 0]], dtype=bool)
    lens = {0: [10, 11, 12], 1: [20, 21, 22], 2: [30, 31, 32], 3: [40, 41, 42]}
    energy = {0: [e(100), e(101), e(102)], 2: [e(200), e(201), e(202)]}

    write_per_question(str(tmp_path / "pq.jsonl"), correct, lens, energy, bs=2)

    rows = [json.loads(l) for l in open(tmp_path / "pq.jsonl")]
    assert len(rows) == 2 * 3
    assert rows[1] == {"question": 1, "run_group": 0, "correct": [False, False],
                       "generate_len": [11, 21], "energy": e(101), "cache": [None, None], "batch_cache": None}
    assert rows[5] == {"question": 2, "run_group": 2, "correct": [False, False],
                       "generate_len": [32, 42], "energy": e(202), "cache": [None, None], "batch_cache": None}


def test_per_question_without_energy(tmp_path):
    import numpy as np
    from summary_results import write_per_question

    write_per_question(str(tmp_path / "pq.jsonl"), np.ones((2, 1), dtype=bool), {0: [5], 1: [6]}, None, bs=2)

    assert [json.loads(l) for l in open(tmp_path / "pq.jsonl")] == [
        {"question": 0, "run_group": 0, "correct": [True, True], "generate_len": [5, 6], "energy": None,
         "cache": [None, None], "batch_cache": None}]


# ---------------------------------------------------------------- cache statistics
def row(kept, needle, evictions):
    return {"kept_by_position": kept, "needle_seen": needle, "evictions": evictions}


def test_merge_keeps_cache_stats_and_marks_old_shards_unknown(tmp_path):
    write_shard(tmp_path, 0, [1, 2], [1.0, 2.0])
    info = json.load(open(tmp_path / "other_info_shard0.json"))
    info.update(cache_stats=[row(None, 1.0, 0), row([0.5] * 10, 0.5, 3)],
                batch_cache=[{"eviction_s": 0.1, "needle_seen_prefill": 1.0}] * 2)
    json.dump(info, open(tmp_path / "other_info_shard0.json", "w"))
    write_shard(tmp_path, 2, [3], [3.0])  # written before cache statistics existed

    merge_shard_files(str(tmp_path))

    merged = json.load(open(tmp_path / "other_info.json"))
    assert merged["cache_stats"] == [row(None, 1.0, 0), row([0.5] * 10, 0.5, 3), None]
    assert merged["batch_cache"][2] is None and len(merged["batch_cache"]) == 3


def test_summarize_cache_averages_over_answers():
    from summary_results import summarize_cache

    # 2 groups of 2 runs, 2 questions; one unknown answer, one unknown batch
    cache_by_run = {0: [row([0.2] * 10, 1.0, 2), row([0.4] * 10, 0.0, 4)],
                    1: [row(None, 1.0, 0), None],
                    2: [row([0.6] * 10, 0.5, 6), row([0.8] * 10, 0.5, 8)],
                    3: [row([0.2] * 10, 0.5, 2), row([0.4] * 10, 0.5, 4)]}
    batch_cache = {0: [{"eviction_s": 1.0, "needle_seen_prefill": 1.0, "peak_gpu_mb": 900.0}, None],
                   2: [{"eviction_s": 2.0, "needle_seen_prefill": 0.5, "peak_gpu_mb": 1200.0},
                       {"eviction_s": 3.0, "needle_seen_prefill": 0.5}]}  # written before peak_gpu_mb
    got = summarize_cache(cache_by_run, batch_cache)
    assert got["n_answers_with_stats"] == 7
    assert got["peak_gpu_mb"] == 1200.0  # the largest batch
    assert got["evictions_per_answer"] == (2 + 4 + 0 + 6 + 8 + 2 + 4) / 7
    assert got["eviction_s_per_answer"] == 6.0 / 6   # 3 known batches of 2 answers
    assert got["needle_seen_prefill"] == 2.0 / 3
    assert got["needle_seen_end"] == (1 + 0 + 1 + .5 + .5 + .5 + .5) / 7
    assert got["kept_by_position"] == pytest.approx([(0.2 + 0.4 + 0.6 + 0.8 + 0.2 + 0.4) / 6] * 10)


def test_summarize_cache_without_statistics():
    from summary_results import summarize_cache

    got = summarize_cache({0: [None, None]}, {0: [None, None]})
    assert got == {"evictions_per_answer": None, "eviction_s_per_answer": None, "needle_seen_prefill": None,
                   "needle_seen_end": None, "kept_by_position": None, "peak_gpu_mb": None,
                   "n_answers_with_stats": 0}


def test_per_question_rows_carry_cache_statistics(tmp_path):
    import numpy as np
    from summary_results import write_per_question

    cache = {0: [row(None, 1.0, 0)], 1: [row([0.5] * 10, 0.0, 2)]}
    batch = {0: [{"eviction_s": 0.3, "needle_seen_prefill": 1.0}]}
    write_per_question(str(tmp_path / "pq.jsonl"), np.ones((2, 1), dtype=bool), {0: [5], 1: [6]}, None, 2,
                       cache, batch)
    (r,) = [json.loads(l) for l in open(tmp_path / "pq.jsonl")]
    assert r["cache"] == [row(None, 1.0, 0), row([0.5] * 10, 0.0, 2)] and r["batch_cache"]["eviction_s"] == 0.3
