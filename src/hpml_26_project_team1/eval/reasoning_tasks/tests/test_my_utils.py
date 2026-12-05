import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from my_utils import get_ckpt_start_i, load_cache_stats, needle_positions  # noqa: E402


def energy(j):
    return {"time_s": float(j), "gpu_energy_j": 100.0 * j}


def write_run_group(output_dir, run_id, batch_size, n_batches, with_energy=True,
                    completion_filename="completions.jsonl", other_info_filename="other_info.json"):
    """Mimic eval_hf.py's outputs after `n_batches` batches: per-run completions and
    other_info, with batch_times / batch_energy shared across the group's runs."""
    batch_times = [10.0 + b for b in range(n_batches)]
    batch_energy = [energy(b + 1) for b in range(n_batches)]
    for j in range(batch_size):
        run_dir = os.path.join(output_dir, f"run_{run_id + j}")
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, completion_filename), "w") as f:
            for b in range(n_batches):
                f.write(json.dumps({"completion": f"run{run_id + j} ex{b}"}) + "\n")
        info = {"generate_lens": [100 * (j + 1) + b for b in range(n_batches)], "batch_times": batch_times}
        if with_energy:
            info["batch_energy"] = batch_energy
        with open(os.path.join(run_dir, other_info_filename), "w") as f:
            json.dump(info, f)
    return batch_times, batch_energy


def test_fresh_output_dir_starts_from_zero(tmp_path):
    start_i, generate_lens, batch_times, batch_energy = get_ckpt_start_i(str(tmp_path), run_id=0, batch_size=3)

    assert start_i == 0
    assert generate_lens == [[], [], []]
    assert batch_times == []
    assert batch_energy == []


def test_resume_restores_energy_with_times_and_lens(tmp_path):
    times, energies = write_run_group(str(tmp_path), run_id=0, batch_size=2, n_batches=3)

    start_i, generate_lens, batch_times, batch_energy = get_ckpt_start_i(str(tmp_path), run_id=0, batch_size=2, zeus=True)

    assert start_i == 3
    assert generate_lens == [[100, 101, 102], [200, 201, 202]]
    assert batch_times == times
    assert batch_energy == energies
    assert len(batch_energy) == start_i  # one entry per completed batch


def test_resume_second_run_group_reads_its_own_files(tmp_path):
    write_run_group(str(tmp_path), run_id=0, batch_size=2, n_batches=3)
    _, energies = write_run_group(str(tmp_path), run_id=2, batch_size=2, n_batches=1)

    start_i, _, _, batch_energy = get_ckpt_start_i(str(tmp_path), run_id=2, batch_size=2, zeus=True)

    assert start_i == 1
    assert batch_energy == energies


def test_resume_with_shard_filenames(tmp_path):
    _, energies = write_run_group(
        str(tmp_path), run_id=0, batch_size=2, n_batches=2,
        completion_filename="completions_shard100.jsonl", other_info_filename="other_info_shard100.json",
    )

    start_i, _, _, batch_energy = get_ckpt_start_i(
        str(tmp_path), run_id=0, batch_size=2,
        completion_filename="completions_shard100.jsonl", other_info_filename="other_info_shard100.json", zeus=True,
    )

    assert start_i == 2
    assert batch_energy == energies


def test_resume_of_pre_energy_output_dir_fails_loudly(tmp_path):
    write_run_group(str(tmp_path), run_id=0, batch_size=2, n_batches=2, with_energy=False)

    with pytest.raises(ValueError, match="batch_energy"):
        get_ckpt_start_i(str(tmp_path), run_id=0, batch_size=2, zeus=True)


def test_resume_without_energy_measurement_ignores_energy(tmp_path):
    # --zeus off: resuming works with or without energy in the checkpoint, and returns none
    write_run_group(str(tmp_path / "a"), run_id=0, batch_size=2, n_batches=2, with_energy=False)
    write_run_group(str(tmp_path / "b"), run_id=0, batch_size=2, n_batches=2, with_energy=True)

    for d in ("a", "b"):
        start_i, generate_lens, batch_times, batch_energy = get_ckpt_start_i(str(tmp_path / d), run_id=0, batch_size=2)
        assert (start_i, len(batch_times), batch_energy) == (2, 2, [])
        assert generate_lens == [[100, 101], [200, 201]]


# --- write_run_config ---

from my_utils import write_run_config  # noqa: E402

PARAMS = {"model": "Qwen/Qwen3-0.6B", "task": "math", "cli_params": ["--token_budget", "512"]}


def test_write_run_config_records_params_and_provenance(tmp_path):
    write_run_config(str(tmp_path / "cfg"), PARAMS)

    record = json.load(open(tmp_path / "cfg" / "config.json"))
    assert record["params"] == PARAMS
    assert set(record["provenance"]) == {"git_commit", "git_dirty", "gpu", "gpu_index", "created_at"}


def test_write_run_config_records_the_gpu_the_run_uses(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    write_run_config(str(tmp_path / "a"), PARAMS)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    write_run_config(str(tmp_path / "b"), PARAMS)

    assert json.load(open(tmp_path / "a" / "config.json"))["provenance"]["gpu_index"] == 5
    assert json.load(open(tmp_path / "b" / "config.json"))["provenance"]["gpu_index"] == 0


def test_write_run_config_resume_with_same_params_keeps_original(tmp_path):
    write_run_config(str(tmp_path), PARAMS)
    first = json.load(open(tmp_path / "config.json"))

    write_run_config(str(tmp_path), dict(PARAMS))

    assert json.load(open(tmp_path / "config.json")) == first


def test_write_run_config_refuses_mixing_different_params(tmp_path):
    write_run_config(str(tmp_path), PARAMS)

    with pytest.raises(ValueError, match="different parameters"):
        write_run_config(str(tmp_path), {**PARAMS, "cli_params": ["--token_budget", "1024"]})


def make_repo(path):
    """A git repo with one committed code file, like the harness."""
    import subprocess
    path.mkdir()
    for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "t@t"], ["git", "config", "user.name", "t"]):
        subprocess.run(cmd, cwd=path, check=True)
    (path / "eval_hf.py").write_text("print('code')\n")
    subprocess.run(["git", "add", "."], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=path, check=True)
    return path


def dirty_flag(tmp_path, repo):
    cfg = tmp_path / f"cfg{len(list(tmp_path.glob('cfg*')))}"
    write_run_config(str(cfg), PARAMS, code_dir=str(repo))
    return json.load(open(cfg / "config.json"))["provenance"]["git_dirty"]


def test_git_dirty_ignores_run_outputs(tmp_path):
    repo = make_repo(tmp_path / "repo")
    (repo / "results" / "math").mkdir(parents=True)
    (repo / "results" / "math" / "overall_summary.txt").write_text("Average Acc: 50%\n")
    (repo / "results_sweep_math.log").write_text("log\n")

    assert dirty_flag(tmp_path, repo) is False


def test_git_dirty_reports_code_changes(tmp_path):
    repo = make_repo(tmp_path / "repo")
    (repo / "eval_hf.py").write_text("print('changed')\n")

    assert dirty_flag(tmp_path, repo) is True


def test_git_dirty_reports_new_untracked_code(tmp_path):
    repo = make_repo(tmp_path / "repo")
    (repo / "new_method.py").write_text("x = 1\n")

    assert dirty_flag(tmp_path, repo) is True


# ---------------------------------------------------------------- cache statistics
def test_load_cache_stats_restores_per_run_and_per_batch(tmp_path):
    write_run_group(str(tmp_path), 0, 2, 2)
    for j in range(2):
        path = tmp_path / f"run_{j}" / "other_info.json"
        info = json.load(open(path))
        info["cache_stats"] = [{"evictions": 10 * j + b} for b in range(2)]
        info["batch_cache"] = [{"eviction_s": float(b)} for b in range(2)]
        json.dump(info, open(path, "w"))
    cache, batch = load_cache_stats(str(tmp_path), 0, 2, 2)
    assert cache == [[{"evictions": 0}, {"evictions": 1}], [{"evictions": 10}, {"evictions": 11}]]
    assert batch == [{"eviction_s": 0.0}, {"eviction_s": 1.0}]


def test_load_cache_stats_of_older_checkpoint_fills_unknowns(tmp_path):
    write_run_group(str(tmp_path), 0, 2, 3)
    assert load_cache_stats(str(tmp_path), 0, 2, 3) == ([[None] * 3, [None] * 3], [None] * 3)
    assert load_cache_stats(str(tmp_path / "fresh"), 0, 2, 0) == ([[], []], [])


class CharTokenizer:
    """One token per character, so offsets are easy to check."""

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return "<user>" + messages[0]["content"] + "<assistant>"

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_needle_positions_finds_the_code_inside_the_document():
    tok = CharTokenizer()
    # the code also appears in the choices, after </text>: only the document's copy counts
    msgs = [{"role": "user", "content": "<text>\nfiller ZX9 more\n</text>\n(A) ZX9"}]
    ids = tok(tok.apply_chat_template(msgs))["input_ids"]
    text = tok.apply_chat_template(msgs)
    pos = needle_positions(tok, msgs, ids, "ZX9")
    assert "".join(text[p] for p in pos) == "ZX9" and pos[0] == text.index("ZX9")
    assert needle_positions(tok, msgs, ids, None) is None
    assert needle_positions(tok, msgs, ids, "QQQ") is None
    assert needle_positions(tok, msgs, ids[:-1], "ZX9") is None   # ids don't match the template text
