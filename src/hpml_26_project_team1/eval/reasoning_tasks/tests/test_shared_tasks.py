"""The tasks shared with scissorhands-kv: gsm8k, longbench_v2 and planted (scripts/export_tasks.py)."""
import os
import sys

import pytest

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HARNESS)
sys.path.insert(0, os.path.join(HARNESS, "scripts"))
import export_tasks as E  # noqa: E402
from parallel_run_hf import choose_task_config  # noqa: E402
from vase import build_commands, parse_args  # noqa: E402


class CharTok:
    """One token per character."""
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


def long_doc(**kw):
    return {"_id": "x1", "context": "Some document. " * 3, "question": "Which?", "choice_A": "one",
            "choice_B": "two", "choice_C": "three", "choice_D": "four", "answer": "C", **kw}


@pytest.mark.parametrize("task,bs,n", [("gsm8k", 8, 1319), ("longbench_v2", 1, 503), ("planted", 1, 120)])
def test_task_config(task, bs, n):
    cfg = choose_task_config(model_size=None)[task]
    assert (cfg["bs"], cfg["total_run"], cfg["n_examples"]) == (bs, bs, n)


def test_vase_builds_commands_for_shared_tasks():
    cmds = build_commands(parse_args(["--model", "Qwen/Qwen3-0.6B", "--tasks", "gsm8k,longbench_v2,planted",
                                      "--methods", "dense,attn_rkv", "--budgets", "512,4096",
                                      "--max_tokens", "40960"]))
    assert len(cmds) == 3 * (1 + 2)
    tasks = [c[c.index("--tasks") + 1] for c in cmds]
    assert tasks.count("longbench_v2") == 3


def test_long_doc_rows_keep_fields_and_box_the_letter():
    rows = E.long_doc_rows([long_doc(depth=40, target_len=4000)], CharTok(), max_tokens=10_000)
    r = rows[0]
    assert r["answer"] == "C" and r["id"] == "x1" and r["idx"] == 0 and not r["truncated"]
    assert "(C) three" in r["question"] and "\\boxed{}" in r["question"]
    assert r["depth"] == 40 and r["target_len"] == 4000


def test_long_doc_rows_truncate_the_middle():
    ex = long_doc(context="a" * 5000)
    r = E.long_doc_rows([ex], CharTok(), max_tokens=200)[0]
    full = E.long_doc_prompt(ex)
    assert r["truncated"] and len(r["question"]) == 200
    assert r["question"].startswith(full[:100]) and r["question"].endswith(full[-100:])


def test_gsm8k_rows_take_the_number_after_hashes():
    rows = E.gsm8k_rows([{"question": " How many? ", "answer": "3 + 4 = 7\n#### 1,207"}])
    assert rows == [{"idx": 0, "question": "How many?", "answer": "1207"}]


def test_boxed_letter_is_graded_by_the_harness_grader():
    from Utils.grader import check_is_correct
    from Utils.parser import extract_answer
    assert check_is_correct(extract_answer("so the answer is \\boxed{C}"), "C")
    assert not check_is_correct(extract_answer("so the answer is \\boxed{B}"), "C")
