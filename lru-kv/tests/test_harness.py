"""CPU tests for the stats harness, profiling, MATH grading and the summary."""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lru import harness, profiling                    # noqa: E402
from lru.cache import LRUConfig                       # noqa: E402
from lru.math_grade import grade, last_boxed, normalize  # noqa: E402
from lru.model import LRULM                           # noqa: E402
from test_lru_cache import FakeTok, tiny_model            # noqa: E402


def _load(name):
    """Import lru-kv/<name>.py by path: scissorhands-kv has files with the same
    names, and a bare import would pick whichever folder pytest loaded first."""
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(f"lru_kv_{name}", root / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    saved = sys.modules.pop("eval_longbench_v2", None)
    sys.path.insert(0, str(root))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(root))
        sys.modules.pop("eval_longbench_v2", None)
        if saved is not None:
            sys.modules["eval_longbench_v2"] = saved
    return mod


# ---------------------------------------------------------------- math500, aime26 and gpqa questions

def test_aime_and_gpqa_files_load_like_math(tmp_path):
    m = _load("eval_math500")
    f = tmp_path / "t.jsonl"
    f.write_text(json.dumps({"problem": "p", "answer": "277", "id": "1"}) + "\n"
                 + json.dumps({"question": "q", "answer": "A", "id": 2}) + "\n")
    rows = m.load_problems(str(f), None, None, None, task="aime26")
    assert rows[0]["_id"] == "aime26-1" and rows[0]["problem"] == "p"
    assert rows[0]["level"] is None and rows[0]["subject"] is None
    assert rows[1]["_id"] == "aime26-2" and rows[1]["problem"] == "q"       # gpqa: "question"
    g = tmp_path / "m.jsonl"                                                # math: unique_id stays the id
    g.write_text(json.dumps({"problem": "p", "answer": "1", "unique_id": "test/x/1.json",
                             "level": 3, "subject": "X"}) + "\n")
    assert m.load_problems(str(g), None, None, None)[0]["_id"] == "test/x/1.json"


def test_problem_files_with_unicode_line_separators_load(tmp_path):
    m = _load("eval_math500")
    f = tmp_path / "g.jsonl"
    rows = [{"question": "a\u2028b\x85c", "answer": "A", "id": 1}, {"question": "d", "answer": "B", "id": 2}]
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    got = m.load_problems(str(f), None, None, None, task="gpqa")
    assert [r["problem"] for r in got] == ["a\u2028b\x85c", "d"]


def test_gpqa_prompt_adds_no_instruction():
    m = _load("eval_math500")

    class Tok:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return messages[0]["content"]

    gpqa_q = "Q?\nA. 1\nB. 2\n\nPut your choice letter with \\boxed{}."
    assert m.build_prompt(Tok(), gpqa_q, "gpqa") == gpqa_q
    assert m.build_prompt(Tok(), "Q", "aime26").endswith(m.INSTRUCTION)
    assert m.build_prompt(Tok(), "Q").endswith(m.INSTRUCTION)


# ---------------------------------------------------------------- math grading

def test_last_boxed_nested_braces():
    text = r"so $x = \frac{1}{2}$ and the answer is \boxed{\frac{3}{\sqrt{2}}}. Done"
    assert last_boxed(text) == r"\frac{3}{\sqrt{2}}"
    assert last_boxed(r"\boxed{1} then \boxed{2}") == "2"
    assert last_boxed("no box here") is None


def test_normalize_equivalences():
    assert normalize(r"\dfrac{1}{2}") == normalize(r"\frac12")
    assert normalize(r"\left( 3, \frac{\pi}{2} \right)") == normalize(r"(3,\frac{\pi}{2})")
    assert normalize("x = 5") == "5"
    assert normalize(r"10\text{ cm}") == "10"
    assert normalize("3/4") == normalize(r"\frac{3}{4}")
    assert normalize("0.5") == normalize(r"\frac{1}{2}")


def test_grade_exact_path():
    g = grade(r"... so \boxed{\dfrac{14}{3}}", r"\frac{14}{3}", use_math_verify=False)
    assert g["correct"] == 1 and g["grader"] == "exact" and g["pred"] == r"\dfrac{14}{3}"
    g = grade(r"\boxed{5}", "6", use_math_verify=False)
    assert g["correct"] == 0
    g = grade("I give up", "6", use_math_verify=False)
    assert g["correct"] == 0 and g["pred"] == ""


def test_question_first_puts_question_before_document():
    build_prompt = _load("eval_longbench_v2").build_prompt

    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return type("E", (), {"input_ids": text.split()})()

        def decode(self, ids):
            return " ".join(ids)

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return messages[0]["content"]

    row = {"context": "HAYSTACK " * 5, "question": "What is the code?",
           "choice_A": "1", "choice_B": "2", "choice_C": "3", "choice_D": "4"}
    first, _ = build_prompt(Tok(), row, 32000, False, force=False, question_first=True)
    last, _ = build_prompt(Tok(), row, 32000, False, force=False, question_first=False)
    assert first.index("What is the code?") < first.index("HAYSTACK")
    assert last.index("What is the code?") > last.index("HAYSTACK")


# ---------------------------------------------------------------- profiling

def test_region_is_noop_when_off():
    profiling.ENABLED = False
    with profiling.region("x"):
        pass  # must not need a running profiler


def test_profile_writes_region_shares(tmp_path):
    lm = LRULM(tiny_model(), FakeTok())
    ids = torch.randint(0, 128, (1, 24))
    cfg = LRUConfig(budget=12, keep_first=2)
    summ = harness.profile(lm, ids, cfg, tmp_path / "p", max_new_tokens=8, prefill_chunk=8)
    assert summ is not None
    data = json.loads((tmp_path / "p.profile.json").read_text())
    assert data["new_tokens"] == 8
    for part in ("attention", "lru_track", "evict", "out_mlp", "qkv"):
        assert f"decode/{part}" in data["regions"], data["regions"].keys()
    shares = [v["share"] for k, v in data["regions"].items() if k.startswith("decode/")]
    assert abs(sum(shares) - 1) < 1e-6
    assert (tmp_path / "p.profile.txt").exists()
    assert profiling.ENABLED is False


def test_profile_decode_window(tmp_path):
    lm = LRULM(tiny_model(), FakeTok())
    ids = torch.randint(0, 128, (1, 10))
    cfg = LRUConfig(budget=16, keep_first=2)
    summ = harness.profile(lm, ids, cfg, tmp_path / "w", decode_skip=8, decode_active=5,
                           max_new_tokens=100, prefill_chunk=8, stop_ids=None)
    assert summ is not None, (tmp_path / "w.profile.json").read_text()
    assert summ["window"]["active_steps"] == 5
    assert summ["new_tokens"] == 8 + 2 + 5 + 1        # generation stops after the window
    assert "decode/evict" in summ["regions"]
    assert not any(k.startswith("prefill/") for k in summ["regions"])


# ---------------------------------------------------------------- measure / repeats

def test_measure_repeat_gives_means_and_identical_outputs():
    lm = LRULM(tiny_model(), FakeTok())
    ids = torch.randint(0, 128, (1, 20))
    runs = harness.measure(lm, ids, LRUConfig(budget=10, keep_first=2), meter=None,
                           repeat=3, max_new_tokens=6, prefill_chunk=8)
    assert len(runs) == 3
    row = harness.row_fields(runs)
    assert row["reps"] == 3 and row["outputs_identical"] is True
    assert row["new_tokens"] == 6 and len(row["rep_wall_s"]) == 3
    assert row["energy_total_j"] is None          # no GPU meter on CPU
    assert row["gpu_util_decode"] is None


# ---------------------------------------------------------------- summary

def test_summarize_math_rows(tmp_path):
    summarize = _load("summarize")
    run = {"task": "math500", "policy": "lru", "budget": "256", "ratio": None,
           "mode": "generate", "weights_mb": 6000.0}
    rows = []
    for i in range(10):
        rows.append({"_id": f"p{i}", "level": 1 + i % 5, "correct": int(i % 2 == 0),
                     "pred": "5" if i else "", "prompt_tokens": 100, "new_tokens": 300 + i,
                     "hit_cap": i == 9, "prefill_s": 0.1, "decode_s": 10.0,
                     "energy_total_j": 500.0, "energy_prefill_j": 20.0,
                     "energy_decode_j": 480.0, "gpu_util_decode": 90.0, "run": run})
    f = tmp_path / "lru_b256_math500_pl2_gen2048_sink4.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows))
    s = summarize.summarize(f)
    assert s["setting"] == "lru_b256"
    assert s["acc"] == 0.5 and s["J/correct"] == 1000.0
    assert s["groups"]["L1"] == (1, 2)            # rows 0 (right) and 5 (wrong)
    assert s["cap%"] == 0.1 and s["unparsed"] == 1 and s["out_max"] == 309
