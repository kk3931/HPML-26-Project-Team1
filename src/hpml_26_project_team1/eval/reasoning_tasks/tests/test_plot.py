import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plot import accuracy_se, load_results, main  # noqa: E402


def write_config(root, method, budget=None, max_tokens=4096, task="math", acc=0.5, energy=True,
                 correct=((True, False), (True, True)), finished=True):
    name = f"{task}_bs2_dense" if method == "dense" else f"{task}_bs2_budget={budget}_{method}"
    d = os.path.join(root, task, "Qwen3-0.6B", f"max_tokens_{max_tokens}", method, name)
    os.makedirs(d)
    cli = [] if method == "dense" else ["--token_budget", str(budget), "--eviction_mode", method]
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"params": {"model": "Qwen/Qwen3-0.6B", "task": task, "max_tokens": max_tokens,
                              "sparsity_method": "dense" if method == "dense" else "eviction",
                              "cli_params": cli}}, f)
    if not finished:
        return d
    e = {"time_s": 10.0, "gpu_energy_j": 1000.0, "prefill_tokens": 20, "decode_tokens": 100,
         "prefill": {"time_s": 0.1, "gpu_energy_j": 5.0}, "decode": {"time_s": 9.9, "gpu_energy_j": 990.0}}
    with open(os.path.join(d, "metrics.json"), "w") as f:
        json.dump({"acc_mean": acc, "n_examples": len(correct), "total_run": 2,
                   "energy": {"j_per_correct": 400.0, "j_per_token": 0.5, "energy_per_batch_j": 1000.0}
                   if energy else None}, f)
    with open(os.path.join(d, "per_question.jsonl"), "w") as f:
        for q, c in enumerate(correct):
            f.write(json.dumps({"question": q, "run_group": 0, "correct": list(c), "generate_len": [50, 60],
                                "energy": e if energy else None}) + "\n")
    return d


def test_accuracy_se_is_over_questions(tmp_path):
    d = write_config(str(tmp_path), "dense", correct=((True, False), (True, True), (False, False)))

    # question means 0.5, 1.0, 0.0 -> sd 0.5, se 0.5 / sqrt(3)
    assert accuracy_se(os.path.join(d, "per_question.jsonl")) == pytest.approx(0.5 / 3 ** 0.5)


def test_load_results_parses_method_budget_and_control(tmp_path):
    write_config(str(tmp_path), "dense")
    write_config(str(tmp_path), "range_sink_sample_attn", budget=512)
    write_config(str(tmp_path), "range_sink_sample_attn", budget=4096)

    recs = {(r["method"], r["budget"]): r for r in load_results(str(tmp_path))}

    assert set(recs) == {("dense", None), ("range_sink_sample_attn", 512), ("range_sink_sample_attn", 4096)}
    assert not recs[("dense", None)]["is_control"]
    assert not recs[("range_sink_sample_attn", 512)]["is_control"]
    assert recs[("range_sink_sample_attn", 4096)]["is_control"]  # budget = max_tokens
    assert recs[("dense", None)]["model"] == "Qwen3-0.6B" and recs[("dense", None)]["max_tokens"] == 4096


def test_load_results_skips_unfinished_configs(tmp_path):
    write_config(str(tmp_path), "dense")
    write_config(str(tmp_path), "cur_resample_gauss", budget=512, finished=False)

    assert [r["method"] for r in load_results(str(tmp_path))] == ["dense"]


def test_main_writes_one_figure_set_per_model_and_max_tokens(tmp_path):
    for mt in (4096, 8192):
        write_config(str(tmp_path), "dense", max_tokens=mt)
        write_config(str(tmp_path), "range_sink_sample_attn", budget=512, max_tokens=mt)
        write_config(str(tmp_path), "cur_resample_gauss", budget=mt, max_tokens=mt)
    write_config(str(tmp_path), "dense", task="gpqa")

    main(["--results", str(tmp_path), "--out", str(tmp_path / "fig")])

    assert sorted(os.listdir(tmp_path / "fig")) == sorted(
        f"Qwen3-0.6B__max_tokens_{mt}__n_2__baseline__{kind}.png"
        for mt in (4096, 8192) for kind in ("budget_sweep", "acc_vs_energy", "decode_cost"))


def test_main_without_energy_writes_only_budget_sweep(tmp_path):
    write_config(str(tmp_path), "dense", energy=False)
    write_config(str(tmp_path), "range_sink_sample_attn", budget=512, energy=False)

    main(["--results", str(tmp_path), "--out", str(tmp_path / "fig")])

    assert os.listdir(tmp_path / "fig") == ["Qwen3-0.6B__max_tokens_4096__n_2__baseline__budget_sweep.png"]


def test_task_title_shows_questions_and_rollouts():
    from plot import task_title
    recs = [{"task": "math", "n_examples": 10, "total_run": 8}, {"task": "math", "n_examples": 10, "total_run": 8}]

    assert task_title(recs, "math") == "math: 10 questions x 8 rollouts"


def test_task_title_warns_when_settings_differ(capsys):
    from plot import task_title
    recs = [{"task": "math", "n_examples": 10, "total_run": 8}, {"task": "math", "n_examples": 50, "total_run": 8}]

    assert task_title(recs, "math") == "math: 10/50 questions x 8 rollouts"
    assert "not like for like" in capsys.readouterr().out


def test_place_labels_avoids_overlap_for_points_at_same_accuracy():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot import place_labels

    fig, ax = plt.subplots(figsize=(4.5, 3.8), layout="constrained")
    pts = [("1024", 16.52, 0.75), ("no evict", 17.18, 0.75), ("1024", 13.68, 0.7625), ("2048", 13.93, 0.7625)]
    ax.plot([p[1] for p in pts], [p[2] for p in pts], "o")
    ax.set_xlim(12, 26)  # the real figure's range (dense at 25 kJ), so default labels collide
    ax.set_ylim(0.5, 0.95)
    fig.canvas.draw()
    default = [ax.annotate(t, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
               for t, x, y in pts]
    fig.canvas.draw()
    dboxes = [a.get_window_extent(fig.canvas.get_renderer()) for a in default]
    assert any(dboxes[i].overlaps(dboxes[j]) for i in range(4) for j in range(i + 1, 4))  # precondition
    for a in default:
        a.remove()

    place_labels(fig, ax, [(t, x, y, "k") for t, x, y in pts])

    fig.canvas.draw()
    boxes = [t.get_window_extent(fig.canvas.get_renderer()) for t in ax.texts]
    assert len(boxes) == 4
    assert not any(boxes[i].overlaps(boxes[j]) for i in range(4) for j in range(i + 1, 4))
    plt.close(fig)


def test_question_counts_get_separate_figures(tmp_path):
    write_config(str(tmp_path), "dense")                                             # 2 questions
    write_config(str(tmp_path / "big"), "dense", correct=((True, False),) * 5)       # 5 questions

    main(["--results", str(tmp_path), "--out", str(tmp_path / "fig")])

    names = sorted(os.listdir(tmp_path / "fig"))
    assert {n.split("__")[2] for n in names} == {"n_2", "n_5"}
