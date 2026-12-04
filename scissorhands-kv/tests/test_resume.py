#!/usr/bin/env python3
"""
Regression tests for result handling (offline: tiny random-weight model, fake tokenizer):
  * a line cut off by a kill breaks neither resume nor the summary
  * OOM rows are retried on resume, and reported rather than scored as wrong
  * KVx is based on peak tokens, not the final cache size
  * --ratio must be positive
"""
import json
import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import eval_longbench_v2 as E  # noqa: E402
import summarize as S  # noqa: E402
from scissorhands.model import ScissorhandsLM  # noqa: E402

VOCAB = 300


class FakeTok:
    chat_template = None
    eos_token_id = 299
    unk_token_id = None

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 299 for c in text]

    def decode(self, ids, **_):
        return "".join(chr(i) for i in ids)

    def convert_tokens_to_ids(self, _):
        return None

    def __call__(self, text, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=False):
        if return_offsets_mapping:  # one token per character
            return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}
        return SimpleNamespace(input_ids=torch.tensor([self.encode(text)]))


def tiny_model(*_, **__):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096)).eval()


def example(i):
    return dict(_id=f"id{i}", domain="d", sub_domain="s", difficulty="easy", length="short",
                question=f"Q{i}?", context="word " * 40, choice_A="a", choice_B="b",
                choice_C="c", choice_D="d", answer="ABCD"[i % 4])


@pytest.fixture
def run_eval(monkeypatch, tmp_path):
    from datasets import Dataset
    monkeypatch.setattr(E, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *_: FakeTok()))
    monkeypatch.setattr(E, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=tiny_model))
    data = Dataset.from_list([example(i) for i in range(3)])
    monkeypatch.setattr(E, "load_dataset", lambda *_, **__: data)
    monkeypatch.setattr(os, "system", lambda *_: 0)  # the summary step has its own tests
    out = str(tmp_path / "r.jsonl")

    def run(*args):
        args = args or ("--ratio", "4")
        monkeypatch.setattr(sys, "argv", ["eval", "--dtype", "float32", "--no_energy", "--mode", "choice",
                                          "--prefill_chunk", "32", "--out", out, *args])
        E.main()
        return out
    return run


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_resume_after_cut_off_line(run_eval):
    out = run_eval()
    with open(out, encoding="utf-8") as f:
        text = f.read()
    with open(out, "w", encoding="utf-8") as f:
        f.write(text[:-40])
    run_eval()
    rows = read(out)  # raises if the cut-off line was kept or a new row was appended onto it
    assert sorted(r["_id"] for r in rows) == ["id0", "id1", "id2"]


def test_oom_row_is_retried_on_resume(run_eval, monkeypatch):
    real, calls = ScissorhandsLM._forward, {"n": 0}

    def oom_once(self, ids, start, cache):
        calls["n"] += 1
        if calls["n"] == 1:
            raise torch.cuda.OutOfMemoryError("simulated")
        return real(self, ids, start, cache)

    monkeypatch.setattr(ScissorhandsLM, "_forward", oom_once)
    out = run_eval()
    assert sum(1 for r in read(out) if r["error"]) == 1
    run_eval()
    rows = read(out)
    assert not any(r["error"] for r in rows)
    assert sorted(r["_id"] for r in rows) == ["id0", "id1", "id2"]


def result_row(i, judge=True, **over):
    return {"_id": f"id{i}", "difficulty": "easy", "length": "short", "pred": "A" if judge else "B",
            "judge": judge, "error": None, "prompt_tokens": 1000, "new_tokens": 0, "final_kv_mb": 1.0,
            "full_kv_mb": 8.0, "peak_kv_tokens_per_head": 270, "prefill_s": 1.0, "decode_s": 0.0, **over}


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return str(path)


def test_summary_reports_errors_instead_of_scoring_them(tmp_path):
    oom = {"_id": "id1", "difficulty": "easy", "length": "short", "pred": None, "judge": False, "error": "OOM"}
    s = S.summarize(write_rows(tmp_path / "r.jsonl", [result_row(0), oom]))
    assert s["n"] == 1 and s["errors"] == 1
    assert s["overall"][0] == 100.0
    assert s["no_answer"] == 0


def test_summary_when_every_row_failed(tmp_path):
    oom = {"_id": "id0", "difficulty": "easy", "length": "short", "pred": None, "judge": False, "error": "OOM"}
    s = S.summarize(write_rows(tmp_path / "r.jsonl", [oom]))
    assert s["n"] == 0 and s["errors"] == 1


def test_summary_skips_cut_off_line(tmp_path):
    path = write_rows(tmp_path / "r.jsonl", [result_row(0), result_row(1)])
    with open(path, encoding="utf-8") as f:
        text = f.read()
    with open(path, "w", encoding="utf-8") as f:
        f.write(text[:-20])
    assert S.summarize(path)["n"] == 1


def test_kvx_uses_peak_tokens_not_final_size(tmp_path):
    s = S.summarize(write_rows(tmp_path / "r.jsonl", [result_row(0)]))
    assert s["kv_ratio"] == pytest.approx(1000 / 270)  # the final size would have said 8x


def test_kvx_counts_stored_queries_when_the_row_has_bytes(tmp_path):
    row = result_row(0, peak_cache_mb=4.0)  # full_kv_mb is 8
    s = S.summarize(write_rows(tmp_path / "r.jsonl", [row]))
    assert s["kv_ratio"] == pytest.approx(2.0)
    assert s["kv_mb"] == pytest.approx(4.0)


def test_kv_mb_is_peak_not_final_for_older_rows(tmp_path):
    s = S.summarize(write_rows(tmp_path / "r.jsonl", [result_row(0)]))
    assert s["kv_mb"] == pytest.approx(8.0 * 270 / 1000)  # final_kv_mb would have said 1.0


def test_expect_needs_every_file_to_have_all_usable_rows(tmp_path):
    whole = write_rows(tmp_path / "a.jsonl", [result_row(0), result_row(1)])
    oom = write_rows(tmp_path / "b.jsonl", [result_row(0), {**result_row(1), "error": "OOM"}])
    repeats = write_rows(tmp_path / "c.jsonl", [result_row(0), result_row(0)])
    missing = str(tmp_path / "none.jsonl")
    assert S.incomplete([whole], 2) == []
    assert S.incomplete([whole, oom, repeats, missing], 2) == [(oom, 1), (repeats, 1), (missing, 0)]


@pytest.mark.parametrize("args,code", [(["--expect", "2"], 0), (["--expect", "3"], 1)])
def test_expect_sets_the_exit_code(tmp_path, monkeypatch, args, code):
    path = write_rows(tmp_path / "a.jsonl", [result_row(0), result_row(1)])
    monkeypatch.setattr(sys, "argv", ["summarize", *args, path])
    assert S.main() == code


@pytest.mark.parametrize("ratio", ["0", "-2"])
def test_non_positive_ratio_rejected(monkeypatch, ratio):
    monkeypatch.setattr(sys, "argv", ["eval", f"--ratio={ratio}", "--out", "x.jsonl"])
    with pytest.raises(SystemExit):
        E.parse_args()


@pytest.mark.parametrize("budget", ["0", "12"])
def test_budget_that_breaks_the_recent_window_is_rejected_at_start_up(monkeypatch, budget):
    monkeypatch.setattr(sys, "argv", ["eval", "--budget", budget, "--out", "x.jsonl"])
    with pytest.raises(SystemExit):
        E.parse_args()


def test_closed_book_is_rejected_with_a_budget(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval", "--closed_book", "--ratio", "4", "--out", "x.jsonl"])
    with pytest.raises(SystemExit):
        E.parse_args()


def test_rows_store_logits_that_match_the_answer(run_eval):
    rows = read(run_eval())
    assert len(rows) == 3
    for r in rows:
        assert len(r["choice_logits"]) == 4
        assert "ABCD"[r["choice_logits"].index(max(r["choice_logits"]))] == r["pred"]


def test_rows_record_settings_and_diagnostics(run_eval):
    r = read(run_eval("--ratio", "4", "--policy", "recent", "--score_chunk", "8"))[0]
    assert r["run"]["policy"] == "recent" and r["run"]["score_chunk"] == 8 and r["run"]["ratio"] == 4.0
    assert r["run"]["gpu_name"] and "git_sha" in r
    assert r["truncated"] is False
    assert r["peak_cache_mb"] > 0 and "compress_s" in r and "kept_by_position" in r


def test_resume_refuses_rows_from_different_settings(run_eval):
    out = run_eval("--ratio", "4")
    with open(out, encoding="utf-8") as f:
        before = f.read()
    with pytest.raises(SystemExit, match="refusing to resume"):
        run_eval("--ratio", "2")
    with open(out, encoding="utf-8") as f:
        assert f.read() == before


def test_resume_refuses_rows_that_do_not_record_their_settings(run_eval):
    out = run_eval()
    rows = read(out)
    for r in rows:
        del r["run"]
    write_rows(out, rows)
    with pytest.raises(SystemExit, match="don't record their settings"):
        run_eval()


def test_resume_allows_asking_for_more_questions(run_eval):
    run_eval("--ratio", "4", "--limit", "2")
    assert len(read(run_eval("--ratio", "4"))) == 3


def test_ratio_on_a_short_prompt_still_gets_a_valid_budget(run_eval):
    assert all(r["budget"] == 17 for r in read(run_eval("--ratio", "1000")))  # min_budget(10, 0.5)


@pytest.fixture
def mixed_lengths(monkeypatch, run_eval):
    from datasets import Dataset
    rows = [example(i) for i in range(3)]
    rows[1]["context"] = "word " * 400
    data = Dataset.from_list(rows)
    monkeypatch.setattr(E, "load_dataset", lambda *_, **__: data)
    return run_eval


def test_only_untruncated_skips_prompts_over_max_len(mixed_lengths):
    rows = read(mixed_lengths("--budget", "none", "--max_len", "500", "--only_untruncated"))
    assert sorted(r["_id"] for r in rows) == ["id0", "id2"]
    assert not any(r["truncated"] for r in rows)


def test_without_the_flag_truncated_questions_run_and_are_marked(mixed_lengths):
    rows = {r["_id"]: r for r in read(mixed_lengths("--budget", "none", "--max_len", "500"))}
    assert len(rows) == 3
    assert rows["id1"]["truncated"] and not rows["id0"]["truncated"]


def test_closed_book_removes_the_document(run_eval, tmp_path):
    rows = read(run_eval("--budget", "none", "--closed_book"))
    assert len(rows) == 3
    # the 200-character document is gone (FakeTok is one token per character)
    with_doc = len(E.build_prompt(example(0)))
    assert all(r["prompt_tokens"] < with_doc - 150 for r in rows)
    assert rows[0]["run"]["closed_book"] is True


def test_shuffled_choices_keep_each_answer_with_its_text():
    ex = {**example(5), "choice_A": "alpha", "choice_B": "beta", "choice_C": "gamma", "choice_D": "delta", "answer": "C"}
    new = E.shuffled_choices(ex)
    assert new[f"choice_{new['answer']}"] == "gamma"
    assert sorted(new[f"choice_{c}"] for c in "ABCD") == ["alpha", "beta", "delta", "gamma"]
    assert sorted(new["choice_order"]) == list("ABCD")
    for shown, original in zip("ABCD", new["choice_order"]):
        assert new[f"choice_{shown}"] == ex[f"choice_{original}"]
    assert E.shuffled_choices(ex) == new  # the same order on every run


def test_shuffling_moves_answers_across_questions():
    orders = {E.shuffled_choices(example(i))["choice_order"] for i in range(20)}
    assert len(orders) > 3


def test_shuffle_run_scores_against_the_moved_answer(run_eval):
    for r in read(run_eval("--budget", "none", "--shuffle_choices")):
        assert sorted(r["choice_order"]) == list("ABCD")
        assert r["judge"] == (r["pred"] == r["answer"])
        original = "ABCD"[int(r["_id"][2:]) % 4]
        assert r["choice_order"]["ABCD".index(r["answer"])] == original
