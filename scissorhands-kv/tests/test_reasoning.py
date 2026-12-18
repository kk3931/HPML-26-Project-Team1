#!/usr/bin/env python3
"""
Offline tests for the reasoning eval (eval_reasoning.py) and its grader (scissorhands/grading.py):
  * \\boxed{} extraction with nested braces, GSM8K fallbacks
  * MATH-style equivalence (fractions, units, degrees, "x =", commas) and the cases that must NOT match
  * the eval end to end on a tiny random model: rows, resume, --ratio budgets from a full-cache reference
  * analyze.py / summarize.py accept the rows
"""
import json
import math
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import analyze as A  # noqa: E402
import eval_reasoning as R  # noqa: E402
import summarize as S  # noqa: E402
from scissorhands.grading import extract_answer, is_equiv, last_boxed  # noqa: E402
from test_resume import FakeTok, tiny_model  # noqa: E402


# ---------------------------------------------------------------- grading
@pytest.mark.parametrize("text,want", [
    (r"so the answer is $\boxed{5}$.", "5"),
    (r"\boxed{1} then \boxed{\frac{3}{4}}", r"\frac{3}{4}"),
    (r"\boxed{\left( 3, \frac{\pi}{2} \right)}", r"\left( 3, \frac{\pi}{2} \right)"),
    (r"\boxed{x^{2}+\sqrt{2}}", r"x^{2}+\sqrt{2}"),
    (r"\fbox{7}", "7"),
    (r"cut off \boxed{\frac{1}{", None),
    ("no box here", None),
])
def test_last_boxed(text, want):
    assert last_boxed(text) == want


def test_gsm8k_fallbacks():
    assert extract_answer("She has 3 + 4 = 7 apples. The answer is 1,200.", "gsm8k") == "1200"
    assert extract_answer("3 + 4 = 7 and then 18 left", "gsm8k") == "18"
    assert extract_answer("3 + 4 = 7 and then 18 left", "math500") is None  # MATH needs the box
    assert extract_answer(r"\boxed{42} and 7", "gsm8k") == "42"


@pytest.mark.parametrize("pred,gold", [
    (r"\dfrac{1}{2}", r"\frac{1}{2}"),
    ("0.5", r"\frac12"),
    ("1/2", r"\frac{1}{2}"),
    (r"106^\circ", r"106^\circ"),
    ("106", r"106^\circ"),
    (r"5 \text{ cm}", "5"),
    ("1,000", "1000"),
    ("18.00", "18"),
    ("x = 3", "3"),
    (r"\left( 3, \frac{\pi}{2} \right)", r"\left( 3, \frac{\pi}{2} \right)"),
    (r"(3,\frac{\pi}{2})", r"\left( 3, \frac{\pi}{2} \right)"),
    (r"\$18", "18"),
    (r"10\%", "10"),
])
def test_equivalent(pred, gold):
    assert is_equiv(pred, gold)


@pytest.mark.parametrize("pred,gold", [
    ("3", "3i"), ("2", "3"), (r"\frac{1}{3}", "0.33"), (None, "1"), ("", "1"), (r"\sqrt{2}", "2"),
])
def test_not_equivalent(pred, gold):
    assert not is_equiv(pred, gold)


def test_normalize_gsm8k_answer():
    ex = R.normalize_example({"question": " Q? ", "answer": "steps <<1+1=2>>\n#### 1,234"}, 3, "gsm8k")
    assert ex == {"_id": "gsm8k-3", "problem": "Q?", "answer": "1234", "subject": None, "level": None}


# ---------------------------------------------------------------- eval end to end
@pytest.fixture
def run_eval(monkeypatch, tmp_path):
    from datasets import Dataset
    monkeypatch.setattr(R, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *_, **__: FakeTok()))
    monkeypatch.setattr(R, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=tiny_model))
    data = Dataset.from_list([{"problem": f"What is {i} + {i}? " * 3, "answer": str(2 * i), "subject": "Algebra",
                               "level": 1 + i % 2, "unique_id": f"p{i}"} for i in range(3)])
    monkeypatch.setattr(R, "load_dataset", lambda *_, **__: data)
    monkeypatch.setattr(R, "run_summary", lambda *_: None)  # the summary step has its own tests

    def run(out, *args):
        R.main(["--dtype", "float32", "--no_energy", "--max_new_tokens", "60", "--out", str(tmp_path / out), *args])
        with open(tmp_path / out, encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    return run


def test_full_and_ratio_runs(run_eval, tmp_path):
    full = run_eval("full.jsonl")
    assert [r["_id"] for r in full] == ["p0", "p1", "p2"]
    for r in full:
        assert r["budget"] is None and r["compressions"] == 0
        assert r["new_tokens"] > 0 and r["task"] == "math500" and r["subject"] == "Algebra"
        assert r["judge"] is False or r["judge"] is True
        assert r["peak_kv_tokens_per_head"] <= r["prompt_tokens"] + r["new_tokens"]

    r4 = run_eval("r4.jsonl", "--ratio", "4", "--ratio_ref", str(tmp_path / "full.jsonl"))
    by_id = {r["_id"]: r for r in full}
    floor = R.eviction_config(R.parse_args(["--out", "x"]), None).floor()
    for r in r4:
        ref = by_id[r["_id"]]
        assert r["budget"] == max(math.ceil((ref["prompt_tokens"] + ref["new_tokens"]) / 4), floor)
        assert r["compressions"] > 0
        # The prompt goes in as one chunk, so the peak is the prompt or B plus the token being added.
        assert r["peak_kv_tokens_per_head"] <= max(r["budget"] + 1, r["prompt_tokens"])


def test_resume_skips_done_and_refuses_other_settings(run_eval, tmp_path):
    run_eval("b.jsonl", "--budget", "32", "--limit", "2")
    rows = run_eval("b.jsonl", "--budget", "32")
    assert [r["_id"] for r in rows] == ["p0", "p1", "p2"]
    with pytest.raises(SystemExit):
        run_eval("b.jsonl", "--budget", "64")


def test_ratio_ref_must_be_full_cache(run_eval, tmp_path):
    run_eval("b.jsonl", "--budget", "32")
    with pytest.raises(SystemExit):
        run_eval("r.jsonl", "--ratio", "2", "--ratio_ref", str(tmp_path / "b.jsonl"))


@pytest.mark.parametrize("args", [["--ratio", "4"], ["--ratio_ref", "x.jsonl"], ["--ratio", "0", "--ratio_ref", "x"],
                                  ["--budget", "5"]])
def test_bad_budget_flags_rejected(args):
    with pytest.raises(SystemExit):
        R.parse_args(["--out", "x.jsonl", *args])


def test_task_sets_default_max_new_tokens():
    assert R.parse_args(["--out", "x", "--task", "gsm8k"]).max_new_tokens == 1024
    assert R.parse_args(["--out", "x"]).max_new_tokens == 2048
    assert R.parse_args(["--out", "x", "--task", "gpqa"]).max_new_tokens == 8192


@pytest.mark.parametrize("task", ["gpqa", "aime25", "aime26", "hmmt"])
def test_vase_tasks_load_from_its_data_files(task):
    """The tasks shared with the VaSE harness read its committed files and normalize to problem/answer."""
    a = R.parse_args(["--out", "x", "--task", task])
    path = R.task_file(a)
    assert path and os.path.exists(path), path
    ds = R.load_task(a)
    ex = R.normalize_example(ds[0], 0, task)
    assert ex["problem"] and ex["answer"]
    if task == "gpqa":
        assert ex["answer"] in "ABCD" and "\\boxed" in ex["problem"]


@pytest.mark.parametrize("text,want", [
    (r"... so \boxed{C}", "C"),
    (r"\boxed{(b)}", "B"),
    (r"\boxed{\text{D}}", "D"),
    (r"\boxed{A. 10^-4 eV}", "A"),
    ("no box, but the answer is (B).", "B"),
    (r"\boxed{42}", None),
    ("nothing", None),
])
def test_gpqa_choice_letter(text, want):
    assert extract_answer(text, "gpqa") == want
    if want:
        assert is_equiv(extract_answer(text, "gpqa"), want)


def test_analyze_and_summarize_accept_rows(run_eval, tmp_path, capsys):
    run_eval("full.jsonl")
    run_eval("b32.jsonl", "--budget", "32")
    assert S.summarize(str(tmp_path / "b32.jsonl"))["n"] == 3
    assert A.main([str(tmp_path / "full.jsonl"), str(tmp_path / "b32.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "25% chance" not in out and "By level" in out and "By document" not in out
