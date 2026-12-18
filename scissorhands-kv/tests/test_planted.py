#!/usr/bin/env python3
"""Planted facts (make_planted.py), --data_file in the eval, and analyze.py's depth breakdown and p(correct).
Offline: FakeTok is one token per character, so token positions are character positions."""
import collections
import json
import os
import re
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import analyze as A  # noqa: E402
import eval_longbench_v2 as E  # noqa: E402
import make_planted as P  # noqa: E402
from test_resume import FakeTok, read, run_eval, tiny_model  # noqa: E402,F401


def docs(n=6, chars=40_000):
    out = []
    for d in range(n):
        text, i = "", 0
        while len(text) < chars:
            text += f"Document {d} sentence {i} says nothing in particular. "
            i += 1
        out.append({"_id": f"doc{d}", "sub_domain": "Academic", "context": text})
    out.append({"_id": "code", "sub_domain": "Code repo QA", "context": "def f(): pass\n" * 4000})
    return out


ROWS = P.build(docs(), FakeTok(), seed=0)


def code_of(row):
    return re.search(r"is (\d{4})\.", row["context"][row["needle_token_pos"]:]).group(1)


def test_grid_and_fields():
    assert len(ROWS) == len(P.LENGTHS) * len(P.DEPTHS) * P.NEEDLES_PER_CELL == 120
    assert len({r["_id"] for r in ROWS}) == 120
    for r in ROWS:
        assert r["domain"] == "planted" and r["sub_domain"] == f"depth {r['depth']}%"
        assert r["source_id"] != "code"                       # prose haystacks only
        assert abs(len(r["context"]) - r["target_len"]) < 120  # haystack + one sentence


def test_needle_is_where_it_says_once_and_is_the_answer():
    for r in ROWS:
        L, pos = r["target_len"], r["needle_token_pos"]
        assert abs(pos - r["depth"] / 100 * L) <= max(0.02 * L, 60), (r["_id"], pos)
        code = code_of(r)
        assert r["context"].count(code) == 1                 # only the needle holds the answer
        assert r[f"choice_{r['answer']}"] == code
        assert len({r[f"choice_{c}"] for c in "ABCD"}) == 4
        assert r["question"].rstrip("?").split("code for the ")[1] in r["context"]


def test_letters_are_balanced_overall_and_unrelated_to_depth():
    assert collections.Counter(r["answer"] for r in ROWS) == {c: 30 for c in "ABCD"}
    for d in P.DEPTHS:
        assert len({r["answer"] for r in ROWS if r["depth"] == d}) > 1


def test_same_seed_same_file_other_seed_differs():
    assert P.build(docs(), FakeTok(), seed=0) == ROWS
    assert P.build(docs(), FakeTok(), seed=1) != ROWS


def test_eval_reads_a_data_file_and_records_it(run_eval, tmp_path, monkeypatch):
    rows = [{**ROWS[0], "_id": f"p{i}", "context": "Some text. The storage code for the Varga chapel is 4831. More.",
             "question": "What is the storage code for the Varga chapel?", "choice_A": "4831", "choice_B": "1111",
             "choice_C": "2222", "choice_D": "3333", "answer": "A", "depth": 50, "target_len": 64,
             "needle_token_pos": 11} for i in range(2)]
    data = tmp_path / "planted.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    from datasets import load_dataset
    monkeypatch.setattr(E, "load_dataset", load_dataset)      # the real JSON loader, not the fixture's fake
    out = read(run_eval("--budget", "none", "--data_file", str(data)))
    assert [r["_id"] for r in out] == ["p0", "p1"]
    assert all(r["depth"] == 50 and r["target_len"] == 64 and r["needle_token_pos"] == 11 for r in out)
    run = out[0]["run"]
    assert run["data_file"] == "planted.jsonl" and run["data_sha256"] == E.file_sha256(str(data))
    assert run["dataset_revision"] is None


def test_longbench_settings_are_unchanged_so_old_files_still_resume(run_eval):
    rows = read(run_eval("--budget", "none"))
    assert "data_file" not in rows[0]["run"] and "data_sha256" not in rows[0]["run"]
    assert "keep_first" not in rows[0]["run"]
    assert "depth" not in rows[0]


def row(i, judge_logits, answer="A", depth=None):
    pred = "ABCD"[max(range(4), key=lambda k: judge_logits[k])]
    r = {"_id": f"q{i}", "answer": answer, "pred": pred, "judge": pred == answer, "choice_logits": judge_logits,
         "domain": "planted", "sub_domain": "s", "difficulty": "easy", "length": "short", "truncated": False,
         "prompt_tokens": 100, "prefill_s": 1.0, "decode_s": 0.0}
    return {**r, **({"depth": depth} if depth is not None else {})}


def test_p_correct_scores_confidence_not_just_right_or_wrong():
    assert abs(A.p_correct(row(0, [10, 0, 0, 0])) - 1.0) < 1e-3
    assert abs(A.p_correct(row(0, [0, 0, 0, 0])) - 0.25) < 1e-9
    base = {f"q{i}": row(i, [9, 0, 0, 0]) for i in range(4)}
    cfg = {f"q{i}": row(i, [0.3, 0, 0, 0]) for i in range(4)}   # still right, far less sure
    assert A.compare(base, cfg)["delta"] == 0
    s = A.soft_compare(base, cfg)
    assert s["n"] == 4 and s["delta"] < -50


def test_depth_breakdown_only_when_rows_have_depth(tmp_path, capsys):
    def write(name, rows):
        p = tmp_path / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return str(p)
    planted = [row(i, [5, 0, 0, 0], depth=d) for i, d in enumerate([0, 0, 100, 100])]
    lb = [row(i, [5, 0, 0, 0]) for i in range(4)]
    A.main([write("x_full.jsonl", planted), write("x_r4.jsonl", planted), "--bootstraps", "100"])
    out = capsys.readouterr().out
    assert "By depth" in out and "Mean p(correct)" in out
    A.main([write("y_full.jsonl", lb), write("y_r4.jsonl", lb), "--bootstraps", "100"])
    out = capsys.readouterr().out
    assert "By depth" not in out and "By target_len" not in out and "By document" in out


def test_keep_first_is_recorded_when_set(run_eval):
    rows = read(run_eval("--ratio", "2", "--keep_first", "2"))
    assert rows[0]["run"]["keep_first"] == 2


def test_needle_positions_point_at_the_answer_code():
    import pytest
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("Qwen2.5-3B tokenizer not cached")
    ex = next(r for r in ROWS if r["target_len"] == P.LENGTHS[0] and r["depth"] == 40)
    ids, truncated = E.encode(tok, E.build_prompt(ex), 32000)
    pos = E.needle_positions(tok, ex, ids, truncated)
    assert pos and pos == list(range(pos[0], pos[-1] + 1))
    assert tok.decode(ids[0, pos]).strip() == code_of(ex)
    # the first occurrence is the needle, before the options that repeat the code
    assert pos[-1] < ids.shape[1] - 50
    assert E.needle_positions(tok, {**ex, "needle_token_pos": None}, ids, truncated) is None
    assert E.needle_positions(tok, ex, ids, True) is None


def test_question_first_is_recorded_only_when_set(run_eval):
    rows = read(run_eval("--ratio", "2", "--question_first"))
    assert rows[0]["run"]["question_first"] is True


def test_question_first_puts_question_and_options_on_both_sides_of_the_document():
    ex = next(r for r in ROWS if r["depth"] == 40)
    p = E.build_prompt(ex, question_first=True)
    doc = p.index("<text>")
    assert p.index(ex["question"].strip()) < doc < p.rindex(ex["question"].strip())
    assert p.index(code_of(ex)) < doc  # the options show the code before the document
    assert p.endswith(E.build_prompt(ex)[-200:])  # same ending as the default prompt
    assert E.build_prompt(ex) == E.build_prompt(ex, question_first=False)


def test_needle_positions_skip_the_options_before_the_document():
    import pytest
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("Qwen2.5-3B tokenizer not cached")
    ex = next(r for r in ROWS if r["target_len"] == P.LENGTHS[0] and r["depth"] == 40)
    ids, truncated = E.encode(tok, E.build_prompt(ex, True), 32000)
    pos = E.needle_positions(tok, ex, ids, truncated, True)
    assert tok.decode(ids[0, pos]).strip() == code_of(ex)
    # the needle inside the document, not the copy of the code in the options before it
    assert "<text>" in tok.decode(ids[0, :pos[0]]) and "</text>" not in tok.decode(ids[0, :pos[0]])


def test_needle_positions_are_none_without_a_document():
    """Closed book: the code is only in the options, which must not be reported as the needle."""
    import pytest
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("Qwen2.5-3B tokenizer not cached")
    ex = {**next(r for r in ROWS if r["depth"] == 40), "context": ""}
    for qfirst in (False, True):
        ids, truncated = E.encode(tok, E.build_prompt(ex, qfirst), 32000)
        assert E.needle_positions(tok, ex, ids, truncated, qfirst) is None


def test_question_positions_cover_the_first_question_only():
    """FakeTok is one token per character and has no chat template, so positions are prompt offsets."""
    ex = ROWS[0]
    p = E.build_prompt(ex, question_first=True)
    ids, _ = E.encode(FakeTok(), p, 10**6)
    pos = E.question_positions(FakeTok(), ex, ids)
    q = ex["question"].strip()
    assert pos == list(range(p.index(q), p.index(q) + len(q))) and pos[-1] < p.index("<text>")


def test_question_positions_fail_loudly():
    import pytest
    ex = ROWS[0]
    ids, _ = E.encode(FakeTok(), E.build_prompt(ex, question_first=True), 10**6)
    with pytest.raises(ValueError):
        E.question_positions(FakeTok(), {**ex, "question": "   "}, ids)
    with pytest.raises(ValueError):  # ids from a different prompt
        E.question_positions(FakeTok(), ex, E.encode(FakeTok(), E.build_prompt(ex), 10**6)[0])


def test_protect_question_is_recorded_and_needs_question_first(run_eval):
    import pytest
    rows = read(run_eval("--ratio", "2", "--question_first", "--protect_question"))
    assert rows[0]["run"]["protect_question"] is True
    assert all(r["protected_tokens"] == len(f"Q{i}?") for i, r in enumerate(rows))
    with pytest.raises(SystemExit):
        run_eval("--ratio", "2", "--protect_question")


def test_question_positions_with_the_real_tokenizer():
    import pytest
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("Qwen2.5-3B tokenizer not cached")
    for ex in (ROWS[0], next(r for r in ROWS if r["target_len"] == P.LENGTHS[-1])):
        ids, truncated = E.encode(tok, E.build_prompt(ex, True), 32000)
        pos = E.question_positions(tok, ex, ids)
        assert tok.decode(ids[0, pos]).strip() == ex["question"].strip()
        assert "<text>" not in tok.decode(ids[0, :pos[-1] + 1])


class BosTok(FakeTok):
    """No chat template, and like a base Llama tokenizer it prepends BOS when asked for special tokens."""
    BOS = 1

    def __call__(self, text, return_tensors="pt", add_special_tokens=True, return_offsets_mapping=False):
        ids = ([self.BOS] if add_special_tokens else []) + self.encode(text)
        if return_offsets_mapping:
            offsets = ([(0, 0)] if add_special_tokens else []) + [(i, i + 1) for i in range(len(text))]
            return {"input_ids": ids, "offset_mapping": offsets}
        return SimpleNamespace(input_ids=__import__("torch").tensor([ids]))


def test_question_positions_account_for_bos_without_a_chat_template():
    ex = ROWS[0]
    p = E.build_prompt(ex, question_first=True)
    ids, _ = E.encode(BosTok(), p, 10**6)
    assert ids[0, 0].item() == BosTok.BOS
    pos = E.question_positions(BosTok(), ex, ids)
    q = ex["question"].strip()
    assert pos == list(range(p.index(q) + 1, p.index(q) + len(q) + 1))


def test_fixed_budget_below_the_protected_floor_is_raised_not_a_crash(run_eval):
    # 17 passes the start-up check (10 recent tokens), but each question's 3 protected tokens need 23
    rows = read(run_eval("--budget", "17", "--question_first", "--protect_question"))
    assert len(rows) == 3 and all(r["budget"] == 23 and not r["error"] for r in rows)


def test_extract_answer_takes_the_final_answer_of_a_thinking_model():
    thinking = ("<think>Maybe the correct answer is (B)... no, the code was 4417, so the correct answer is (C)."
                "</think>\nThe correct answer is (C)")
    assert E.extract_answer(thinking) == "C"
    assert E.extract_answer("The correct answer is (A)") == "A"
    assert E.extract_answer("**The correct answer is D**") == "D"
    assert E.extract_answer("The correct answer is Also unclear") is None
