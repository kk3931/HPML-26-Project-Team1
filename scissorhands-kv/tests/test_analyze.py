#!/usr/bin/env python3
"""analyze.py statistics and comparisons, checked against values worked out by hand."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import analyze as A  # noqa: E402


def row(i, judge, pred=None, **over):
    answer = "ABCD"[i % 4]
    pred = pred or (answer if judge else "ABCD"[(i + 1) % 4])
    return {"_id": f"id{i}", "domain": "d", "sub_domain": "s", "difficulty": "easy", "length": "short",
            "answer": answer, "pred": pred, "judge": judge, "error": None, "prompt_tokens": 1000, "new_tokens": 0,
            "prefill_s": 10.0, "decode_s": 0.0, "peak_gpu_mb": 1000.0, "energy_total_j": 100.0, "gpu_idle_w": 2.0,
            **over}


def rows(judges, **over):
    return {f"id{i}": row(i, j, **over) for i, j in enumerate(judges)}


def test_binomial_matches_hand_values():
    assert A.binom_two_sided(0, 3) == pytest.approx(0.25)    # (1 + 1) / 8
    assert A.binom_two_sided(1, 3) == pytest.approx(1.0)
    assert A.binom_two_sided(0, 2, 0.25) == pytest.approx(1.0)  # 0.5625 is the likeliest outcome
    assert A.binom_two_sided(2, 2, 0.25) == pytest.approx(0.0625)
    assert A.binom_two_sided(0, 0) == 1.0


def test_mcnemar_ignores_questions_that_did_not_change():
    assert A.mcnemar(0, 5) == pytest.approx(2 / 32)
    assert A.mcnemar(5, 5) == pytest.approx(1.0)
    assert A.mcnemar(0, 0) == 1.0


def test_holm_matches_hand_values_and_keeps_input_order():
    assert A.holm([0.03, 0.01, 0.04]) == pytest.approx([0.06, 0.03, 0.06])  # 0.01*3, 0.03*2, max(0.06, 0.04)
    assert A.holm([0.9, 0.9]) == pytest.approx([1.0, 1.0])  # capped at 1


def test_bootstrap_ci_is_exact_when_every_difference_is_equal():
    assert A.bootstrap_ci([2.0] * 50, n_boot=200) == pytest.approx((2.0, 2.0))


def test_bootstrap_ci_contains_the_mean_and_is_reproducible():
    diffs = [100.0] * 10 + [0.0] * 80 + [-100.0] * 10
    low, high = A.bootstrap_ci(diffs, n_boot=1000, seed=1)
    assert low < 0 < high
    assert (low, high) == A.bootstrap_ci(diffs, n_boot=1000, seed=1)


@pytest.mark.parametrize("ci,expected", [((-1, 2), "safe"), ((-5, -4), "harmful"), ((-4, 1), "inconclusive"),
                                         ((-3, 1), "inconclusive"), ((-5, -3), "inconclusive")])
def test_verdict_needs_the_whole_interval_on_one_side(ci, expected):
    assert A.verdict(*ci, margin=3) == expected


def test_kl_divergence_of_a_distribution_with_itself_is_zero():
    p = A.softmax([1.0, 2.0, 3.0, 4.0])
    assert sum(p) == pytest.approx(1.0)
    assert A.kl_divergence(p, p) == pytest.approx(0.0)
    assert A.kl_divergence([0.5, 0.5], [0.25, 0.75]) > 0


def test_compare_counts_lost_gained_and_changed_answers():
    base = rows([True, True, False, False, False])
    cfg = rows([True, False, True, False, False])
    cfg["id4"]["pred"] = "D"  # wrong -> still wrong, but a different answer (the baseline said "A")
    c = A.compare(base, cfg, n_boot=100)
    assert (c["n"], c["lost"], c["gained"], c["delta"]) == (5, 1, 1, 0.0)
    assert c["base_acc"] == c["acc"] == 40.0
    assert c["changed"] == 3
    assert c["changed_when_right"] == 50.0
    assert c["changed_when_wrong"] == pytest.approx(200 / 3)


def test_compare_uses_only_shared_questions():
    base = rows([True, True, True, True])
    cfg = rows([False, False])
    c = A.compare(base, cfg, n_boot=100)
    assert (c["n"], c["lost"], c["delta"]) == (2, 2, -100.0)


def test_savings_and_one_idle_power_for_dynamic_energy():
    base = rows([True, False], prefill_s=10.0, energy_total_j=100.0, peak_gpu_mb=1000.0, gpu_idle_w=2.0)
    cfg = rows([True, False], prefill_s=5.0, energy_total_j=60.0, peak_gpu_mb=900.0, gpu_idle_w=2.0)
    s = A.savings(base, cfg)
    assert s["time"] == pytest.approx(50.0)
    assert s["energy"] == pytest.approx(40.0)
    assert s["peak_gpu"] == pytest.approx(10.0)
    # dynamic: base 100 - 2*10 = 80, cfg 60 - 2*5 = 50
    assert s["dynamic_energy"] == pytest.approx(100 * (1 - 50 / 80))


def test_savings_without_energy():
    base, cfg = rows([True], energy_total_j=None), rows([True], energy_total_j=None)
    assert "energy" not in A.savings(base, cfg)


def test_logit_shift():
    assert A.logit_shift(rows([True]), rows([True])) is None
    same = rows([True], choice_logits=[1.0, 2.0, 3.0, 5.0])
    moved = rows([True], choice_logits=[5.0, 2.0, 3.0, 1.0])
    assert A.logit_shift(same, same)["mean_kl"] == pytest.approx(0.0)
    s = A.logit_shift(same, moved)
    assert s["mean_kl"] > 1 and s["base_margin"] == 2.0 and s["margin"] == 2.0


def test_reference_lines():
    # answers cycle A B C D, so with 8 rows each letter is 25%
    r = A.reference_lines(rows([True, True, True, True, False, False, False, False]))
    assert (r["n"], r["acc"], r["letter"], r["letter_acc"]) == (8, 50.0, "A", 25.0)
    assert r["p_chance"] == pytest.approx(A.binom_two_sided(4, 8, 0.25))
    # model alone right on id1, id2, id3; always-A alone right on id4
    assert r["p_letter"] == pytest.approx(A.mcnemar(1, 3))


def test_truncated_uses_the_recorded_field_and_falls_back_for_older_rows():
    assert A.is_truncated({"truncated": False, "prompt_tokens": 40000}, 32000) is False
    assert A.is_truncated({"prompt_tokens": 32034}, 32000)
    assert not A.is_truncated({"prompt_tokens": 500}, 32000)


def test_breakdown_splits_groups_and_corrects_across_all_tests():
    base = rows([True] * 8)
    for i in range(4):
        base[f"id{i}"]["domain"] = "x"
    cfgs = {"r2": rows([False] * 8), "r3": rows([True] * 8)}
    lines = A.breakdown(base, cfgs, "domain", 32000, n_boot=50)
    assert len(lines) == 4  # 2 groups x 2 configs
    raw = [c["p"] for _, _, c, _ in lines]
    assert [h for *_, h in lines] == pytest.approx(A.holm(raw))
    assert {g for g, *_ in lines} == {"x", "d"}


def test_main_prints_a_report_and_skips_failed_rows(tmp_path, capsys):
    def write(name, rs):
        p = tmp_path / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
        return str(p)
    base = list(rows([True, False] * 20).values())
    cfg = list(rows([True, False] * 20).values())
    cfg[0] = {**cfg[0], "error": "OOM", "judge": False}
    code = A.main([write("X_full.jsonl", base), write("X_r2.jsonl", cfg), "--bootstraps", "50"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Baseline full: 50.0% of 40 questions" in out
    assert "r2" in out and "By sub_domain" in out and "By document" in out
    assert "39" in out  # the failed row isn't compared


def test_main_reports_a_baseline_with_no_rows(tmp_path):
    empty = tmp_path / "X_full.jsonl"
    empty.write_text("", encoding="utf-8")
    assert A.main([str(empty)]) == 1


def test_config_names_stay_distinct_when_files_share_their_last_piece(tmp_path, capsys):
    """X_r5_random.jsonl and X_r20_random.jsonl both end in 'random': neither may replace the other."""
    paths = ["res/X_r5.jsonl", "res/X_r5_random.jsonl", "res/X_r20_random.jsonl", "res/X_closedbook.jsonl"]
    assert A.config_names(paths) == {paths[0]: "r5", paths[1]: "r5_random", paths[2]: "r20_random",
                                     paths[3]: "closedbook"}
    assert A.config_name("res/X_r5.jsonl") == "r5"

    files = {"X_full": [True, True, True, True], "X_r5_random": [True, False, False, False],
             "X_r20_random": [False, False, False, False]}
    for name, judges in files.items():
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows(judges).values()), encoding="utf-8")
    assert A.main([str(tmp_path / f"{n}.jsonl") for n in files] + ["--bootstraps", "50"]) == 0
    out = capsys.readouterr().out
    assert "r5_random" in out and "r20_random" in out


def test_savings_with_no_shared_questions_is_empty():
    base, cfg = rows([True]), {"other": row(5, True)}
    assert A.savings(base, cfg) == {}


def test_shuffled_options_compare_by_original_option():
    """The same option is 'B' in a shuffled file (choice_order 'CBAD' shows original C first) and 'A' unshuffled."""
    base = {"id0": row(0, False, pred="A")}
    cfg = {"id0": row(0, False, pred="C", choice_order="CBAD")}  # shown C = original A
    assert A.compare(base, cfg)["changed"] == 0
    assert A.original_logits({"choice_logits": [1.0, 2.0, 3.0, 4.0], "choice_order": "CBAD"}) == [3.0, 2.0, 1.0, 4.0]
    b = {"id0": {**base["id0"], "choice_logits": [5.0, 0.0, 0.0, 0.0]}}
    c = {"id0": {**cfg["id0"], "choice_logits": [0.0, 0.0, 5.0, 0.0]}}
    assert A.logit_shift(b, c)["mean_kl"] == pytest.approx(0.0)
