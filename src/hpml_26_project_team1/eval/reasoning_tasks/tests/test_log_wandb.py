import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from log_wandb import run_spec, session_name  # noqa: E402
from plot import load_results  # noqa: E402
from test_plot import write_config  # noqa: E402


def args(results, session=None):
    return SimpleNamespace(results=str(results), session=session)


def test_session_is_the_results_folder_name_except_plain_results(tmp_path):
    assert session_name(args(tmp_path / "results")) is None
    assert session_name(args(tmp_path / "results" / "postreboot")) == "postreboot"
    assert session_name(args(tmp_path / "results", session="final")) == "final"
    assert session_name(args(tmp_path / "results" / "postreboot", session="")) is None


def test_session_separates_groups_and_results_paths(tmp_path):
    write_config(str(tmp_path), "range_sink_sample_attn", budget=512)
    (record,) = load_results(str(tmp_path))

    plain = run_spec(record, str(tmp_path))
    new = run_spec(record, str(tmp_path), "postreboot")

    assert new["group"] == "postreboot/" + plain["group"]
    assert new["config"]["results_path"] == "postreboot/" + plain["config"]["results_path"]  # never skipped as an old upload
    assert "session:postreboot" in new["tags"] and new["config"]["session"] == "postreboot"
    assert plain["config"]["session"] is None and not any(t.startswith("session:") for t in plain["tags"])
