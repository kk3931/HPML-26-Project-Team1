"""The combined sweep's shared task files: same questions, order and prompts as VaSE."""
import json
from types import SimpleNamespace

import pytest

from evaluation import adapters
from evaluation.runner import parse_args


def write(path, rows):
    # a Unicode line separator inside a question must not split the row
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return str(path)


def args(task_file, task, **over):
    return SimpleNamespace(task_file=task_file, task_name=task, sample_id=[], **over)


def test_math_rows_keep_file_order_and_get_vases_boxed_line(tmp_path):
    f = write(tmp_path / "aime26.jsonl", [{"problem": "  What is 1+1?  ", "answer": 2, "id": "0"},
                                          {"problem": "What is 2+2?", "answer": "4", "id": "1"}])
    samples = adapters.load_shared_samples(args(f, "aime26"))
    assert [s.sample_id for s in samples] == ["0", "1"]
    assert samples[0].dataset == "shared/aime26" and samples[0].reference_answer == "2"
    assert samples[0].prompt == "What is 1+1?" + adapters.SHARED_MATH_SUFFIX
    assert samples[0].dataset_revision.startswith("sha256:") and samples[0].metadata == {"id": "0"}


def test_choice_rows_use_the_question_as_written_and_their_idx(tmp_path):
    f = write(tmp_path / "planted.jsonl", [{"idx": 7, "question": "Doc... put the letter in \\boxed{}.",
                                            "answer": "c", "truncated": False}])
    (s,) = adapters.load_shared_samples(args(f, "planted"))
    assert s.sample_id == "7" and s.reference_answer == "C" and s.prompt.endswith("\\boxed{}.")
    assert adapters.score_response("shared/planted", "so \\boxed{C}", "C").correct is True
    assert adapters.score_response("shared/gpqa", "\\boxed{B}", "A").correct is False


def test_sample_id_selects_rows(tmp_path):
    f = write(tmp_path / "gpqa.jsonl", [{"question": f"q{i}", "answer": "A"} for i in range(3)])
    a = args(f, "gpqa")
    a.sample_id = ["2"]
    assert [s.sample_id for s in adapters.load_shared_samples(a)] == ["2"]


def test_unknown_task_and_missing_flags_are_rejected(tmp_path):
    f = write(tmp_path / "x.jsonl", [{"question": "q", "answer": "A"}])
    with pytest.raises(ValueError, match="no shared-task scorer"):
        adapters.load_shared_samples(args(f, "livecodebench"))
    with pytest.raises(SystemExit):
        parse_args(["--dataset", "shared", "--mode", "h2o", "--out", str(tmp_path / "o.jsonl")])
