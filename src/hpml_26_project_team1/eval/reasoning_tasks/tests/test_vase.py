import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vase import build_commands, parse_args  # noqa: E402


def commands(*argv):
    return build_commands(parse_args(["--model", "Qwen/Qwen3-0.6B", *argv]))


def flag(cmd, name):
    return cmd[cmd.index(name) + 1] if name in cmd else None


def test_defaults_run_dense_and_vase_at_vase_budget():
    cmds = commands()

    assert [flag(c, "--sparsity_method") for c in cmds] == ["dense", "eviction"]
    vase = cmds[1]
    assert flag(vase, "--eviction_mode") == "range_sink_sample_attn"
    assert flag(vase, "--token_budget") == "1024"   # VaSE's math budget
    assert flag(vase, "--n_large") == "256"         # budget // 4
    assert "--smooth" in vase
    assert flag(vase, "--max_tokens") == "32768"


def test_output_dir_is_task_model_method():
    dense, vase = commands("--output_root", "/tmp/r")

    assert flag(dense, "--output_dir") == "/tmp/r/math/Qwen3-0.6B/dense"
    assert flag(vase, "--output_dir") == "/tmp/r/math/Qwen3-0.6B/range_sink_sample_attn"


def test_budget_sweep_one_command_per_budget_with_budget_scaled_n_large():
    cmds = commands("--methods", "range_sink_sample_attn", "--budgets", "512,2048")

    assert [(flag(c, "--token_budget"), flag(c, "--n_large")) for c in cmds] == [("512", "128"), ("2048", "512")]


def test_dense_ignores_budgets():
    cmds = commands("--methods", "dense", "--budgets", "512,1024")

    assert len(cmds) == 1 and flag(cmds[0], "--token_budget") is None


def test_per_task_default_budgets_across_tasks():
    cmds = commands("--tasks", "math,gpqa,aime25", "--methods", "range_sink_sample_attn")

    assert [(flag(c, "--tasks"), flag(c, "--token_budget")) for c in cmds] == [
        ("math", "1024"), ("gpqa", "2048"), ("aime25", "4096")]


def test_mode_specific_flags():
    rkv, cur = commands("--methods", "attn_rkv,cur_fixed_gauss")

    assert flag(rkv, "--rkv_lambda") == "0.5" and "--smooth" in rkv and "--n_large" not in rkv
    assert "--smooth" not in cur and "--n_large" not in cur and "--rkv_lambda" not in cur


def test_n_examples_passed_through_only_when_set():
    assert all(flag(c, "--n_examples") == "4" for c in commands("--n_examples", "4"))
    assert all("--n_examples" not in c for c in commands())


@pytest.mark.parametrize("argv, message", [
    (["--budgets", "32768"], "never trigger"),
    (["--budgets", "1000"], "multiple of residual_length"),
    (["--budgets", "64"], "multiple of residual_length"),
    (["--budgets", "512", "--n_large", "448"], "n_large"),
    (["--tasks", "gsm8k"], "unknown task"),
    (["--methods", "h2o"], "unknown method"),
])
def test_invalid_configs_fail_before_running(argv, message):
    with pytest.raises(ValueError, match=message):
        commands(*argv)


def test_zeus_passed_through_only_when_set():
    assert all("--zeus" in c for c in commands("--zeus"))
    assert all("--zeus" not in c for c in commands())
