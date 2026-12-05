import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plot import accuracy_se, curve, kv_stats, load_results, main, rollout_stats  # noqa: E402


def write_config(root, method, budget=None, max_tokens=4096, task="math", acc=0.5, energy=True,
                 correct=((True, False), (True, True)), finished=True, impl="cudagraph"):
    name = f"{task}_bs2_dense" if method == "dense" else f"{task}_bs2_budget={budget}_{method}"
    d = os.path.join(root, task, "Qwen3-0.6B", f"max_tokens_{max_tokens}", impl, method, name)
    os.makedirs(d)
    cli = [] if method == "dense" else ["--token_budget", str(budget), "--eviction_mode", method]
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"params": {"model": "Qwen/Qwen3-0.6B", "task": task, "max_tokens": max_tokens,
                              "sparsity_method": "dense" if method == "dense" else "eviction", "impl": impl,
                              "cli_params": cli}}, f)
    if not finished:
        return d
    e = {"time_s": 10.0, "gpu_energy_j": 1000.0, "prefill_tokens": 20, "decode_tokens": 100,
         "prefill": {"time_s": 0.1, "gpu_energy_j": 5.0}, "decode": {"time_s": 9.9, "gpu_energy_j": 990.0}}
    with open(os.path.join(d, "metrics.json"), "w") as f:
        json.dump({"acc_mean": acc, "n_examples": len(correct), "total_run": 2,
                   "avg_generate_len": 55.0, "total_time_s": 20.0,
                   "energy": {"j_per_correct": 400.0, "j_per_token": 0.5, "energy_per_batch_j": 1000.0, "avg_power_w": 100.0}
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


FIGURES = ("acc_vs_ratio", "jcorrect_vs_ratio", "acc_vs_jcorrect", "key_metrics", "rollout_use", "dense_vs_control")


def test_main_writes_the_figures_per_model_and_max_tokens(tmp_path):
    for mt in (4096, 8192):
        write_config(str(tmp_path), "dense", max_tokens=mt)
        write_config(str(tmp_path), "range_sink_sample_attn", budget=512, max_tokens=mt)
        write_config(str(tmp_path), "cur_resample_gauss", budget=mt, max_tokens=mt)
    write_config(str(tmp_path), "dense", task="gpqa")

    main(["--results", str(tmp_path), "--out", str(tmp_path / "fig")])

    assert sorted(os.listdir(tmp_path / "fig")) == sorted(
        f"Qwen3-0.6B__max_tokens_{mt}__n_2__cudagraph__{kind}.png" for mt in (4096, 8192) for kind in FIGURES)


def test_main_without_energy_writes_no_figures(tmp_path, capsys):
    write_config(str(tmp_path), "dense", energy=False)
    write_config(str(tmp_path), "range_sink_sample_attn", budget=512, energy=False)

    main(["--results", str(tmp_path), "--out", str(tmp_path / "fig")])

    assert os.listdir(tmp_path / "fig") == []
    assert "needs runs made with --zeus" in capsys.readouterr().out


def test_eviction_figures_are_drawn_for_one_impl_and_compared_across_impls(tmp_path):
    for impl in ("baseline", "nosync", "cudagraph"):
        write_config(str(tmp_path), "range_sink_sample_attn", budget=512, impl=impl)
        write_config(str(tmp_path), "range_sink_sample_attn", budget=4096, impl=impl)

    main(["--results", str(tmp_path), "--out", str(tmp_path / "fig")])

    names = sorted(os.listdir(tmp_path / "fig"))
    assert {n.split("__")[3] for n in names} == {"cudagraph"}               # no figures for the other impls
    assert "Qwen3-0.6B__max_tokens_4096__n_2__cudagraph__opt_comparison.png" in names

    main(["--results", str(tmp_path), "--out", str(tmp_path / "base"), "--impl", "baseline"])

    assert "Qwen3-0.6B__max_tokens_4096__n_2__baseline__acc_vs_ratio.png" in os.listdir(tmp_path / "base")


def test_unknown_impl_is_an_error(tmp_path):
    write_config(str(tmp_path), "dense")

    with pytest.raises(SystemExit, match="no configs of impl 'fast'"):
        main(["--results", str(tmp_path), "--impl", "fast"])


def write_lengths(path, gen_lens, prefill_tokens=20):
    """per_question.jsonl with one question whose rollouts generated gen_lens tokens."""
    with open(path, "w") as f:
        f.write(json.dumps({"question": 0, "correct": [True] * len(gen_lens), "generate_len": gen_lens,
                            "energy": {"prefill_tokens": prefill_tokens}}) + "\n")


def test_kv_stats_counts_entries_removed_by_eviction(tmp_path):
    path = str(tmp_path / "per_question.jsonl")
    write_lengths(path, [300, 50])  # prompt 10 each: caches of 309 and 59 entries

    ratio, peak = kv_stats(path, budget=128, residual=64)

    # 309 entries pass 192 and 256: two evictions of 64; 59 entries never evict
    assert ratio == pytest.approx(100 * 128 / (309 + 59))
    assert peak == pytest.approx((192 + 59) / 2)  # a cache never holds more than budget + residual


def test_kv_stats_control_and_dense_remove_nothing(tmp_path):
    path = str(tmp_path / "per_question.jsonl")
    write_lengths(path, [300, 50])

    assert kv_stats(path, budget=4096, residual=64) == (0.0, pytest.approx((309 + 59) / 2))
    assert kv_stats(path, budget=None, residual=64) == (0.0, pytest.approx((309 + 59) / 2))


def test_kv_stats_needs_energy_records(tmp_path):
    path = str(tmp_path / "per_question.jsonl")
    with open(path, "w") as f:
        f.write(json.dumps({"question": 0, "correct": [True], "generate_len": [50], "energy": None}) + "\n")

    assert kv_stats(path, budget=128, residual=64) == (None, None)


def test_load_results_adds_ratio_cache_size_tokens_and_time(tmp_path):
    d = write_config(str(tmp_path), "range_sink_sample_attn", budget=64)
    write_lengths(os.path.join(d, "per_question.jsonl"), [300, 50])

    (r,) = load_results(str(tmp_path))

    assert r["eviction_ratio"] == pytest.approx(100 * 192 / (309 + 59))   # 309 entries: three evictions
    assert r["cache_mb"] == pytest.approx((128 + 59) / 2 * 114688 / 1e6)  # Qwen3-0.6B: 114,688 B per token
    assert r["tokens"] == 55.0 and r["time_per_question_s"] == 10.0 and r["trial"] == 0


def test_curve_averages_trials_and_reports_their_spread(tmp_path):
    for trial, acc in (("t1", 0.4), ("t2", 0.6)):
        d = write_config(str(tmp_path / trial), "range_sink_sample_attn", budget=64, acc=acc)
        write_lengths(os.path.join(d, "per_question.jsonl"), [300, 50])

    recs = load_results([str(tmp_path / "t1"), str(tmp_path / "t2")])
    (pt,) = curve(recs, "math", "range_sink_sample_attn", lambda r: r["eviction_ratio"], lambda r: r["acc"])

    assert {r["trial"] for r in recs} == {0, 1}
    assert pt["y"] == pytest.approx(0.5) and pt["err"] == pytest.approx(0.1414, abs=1e-4)
    assert len(pt["ys"]) == 2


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


def test_rollout_stats_counts_padding_and_capped_rollouts(tmp_path):
    path = str(tmp_path / "per_question.jsonl")
    with open(path, "w") as f:
        # prompt 10, cap 100 - 10 = 90: rollouts of 90 (capped, wrong), 30 and 10 (finished)
        f.write(json.dumps({"question": 0, "correct": [False, True, False], "generate_len": [90, 30, 10],
                            "energy": {"prefill_tokens": 30}}) + "\n")

    stats = rollout_stats(path, max_tokens=100)

    assert stats["row_step_utilization_pct"] == pytest.approx(100 * 130 / 270)
    assert stats["empty_row_steps_per_batch"] == pytest.approx(140)
    assert stats["useful_tokens_per_step"] == pytest.approx(130 / 90)
    assert stats["capped_rollouts_pct"] == pytest.approx(100 / 3)
    assert stats["capped_token_share_pct"] == pytest.approx(100 * 90 / 130)
    assert stats["finished_rollout_acc_pct"] == pytest.approx(50)


def test_rollout_stats_needs_energy_records(tmp_path):
    path = str(tmp_path / "per_question.jsonl")
    with open(path, "w") as f:
        f.write(json.dumps({"question": 0, "correct": [True], "generate_len": [50], "energy": None}) + "\n")

    assert rollout_stats(path, max_tokens=100) is None
