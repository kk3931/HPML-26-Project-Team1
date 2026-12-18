import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vase import build_commands, parse_args  # noqa: E402


def commands(*argv):
    return build_commands(parse_args(["--model", "Qwen/Qwen3-0.6B", *argv]))


def flag(cmd, name):
    return cmd[cmd.index(name) + 1] if name in cmd else None


def test_defaults_run_dense_and_both_vase_variants_at_vase_budget():
    cmds = commands()

    assert [(flag(c, "--sparsity_method"), flag(c, "--eviction_mode")) for c in cmds] == [
        ("dense", None), ("eviction", "range_sink_sample_attn"), ("eviction", "cur_resample_gauss")]
    attnv, dkv = cmds[1], cmds[2]
    assert flag(attnv, "--token_budget") == flag(dkv, "--token_budget") == "1024"   # VaSE's math budget
    assert flag(attnv, "--n_large") == "256" and "--smooth" in attnv                # VASE-ATTNV settings
    assert "--n_large" not in dkv and "--smooth" not in dkv                         # VASE-DKV settings
    assert all(flag(c, "--max_tokens") == "32768" for c in cmds)


def test_output_dir_is_task_model_max_tokens_questions_method():
    dense, attnv, _ = commands("--output_root", "/tmp/r", "--max_tokens", "8192", "--n_examples", "10")

    assert flag(dense, "--output_dir") == "/tmp/r/math/Qwen3-0.6B/max_tokens_8192/n_10/cudagraph/dense"
    assert flag(attnv, "--output_dir") == "/tmp/r/math/Qwen3-0.6B/max_tokens_8192/n_10/cudagraph/range_sink_sample_attn"


def test_full_dataset_dir_uses_task_size_and_caps_n_examples():
    full = {flag(c, "--output_dir") for c in commands("--tasks", "math,gpqa")}
    capped = {flag(c, "--output_dir") for c in commands("--tasks", "gpqa", "--n_examples", "5000")}

    assert {d.split("/")[-4] + "/" + d.split("/")[-3] for d in full} == {"max_tokens_32768/n_500", "max_tokens_32768/n_198"}
    assert {d.split("/")[-3] for d in capped} == {"n_198"}  # parallel_run_hf caps at the task size


def test_different_question_counts_never_share_directories():
    a = {flag(c, "--output_dir") for c in commands("--n_examples", "10")}
    b = {flag(c, "--output_dir") for c in commands("--n_examples", "100")}

    assert a.isdisjoint(b)


def test_different_max_tokens_never_share_directories():
    a = {flag(c, "--output_dir") for c in commands("--max_tokens", "4096")}
    b = {flag(c, "--output_dir") for c in commands("--max_tokens", "8192")}

    assert a.isdisjoint(b)


def test_budget_sweep_one_command_per_budget_with_budget_scaled_n_large():
    cmds = commands("--methods", "range_sink_sample_attn", "--budgets", "512,2048")

    assert [(flag(c, "--token_budget"), flag(c, "--n_large")) for c in cmds] == [("512", "128"), ("2048", "512")]


def test_budget_equal_to_max_tokens_is_the_no_eviction_control():
    (cmd,) = commands("--methods", "range_sink_sample_attn", "--budgets", "4096", "--max_tokens", "4096")

    assert flag(cmd, "--token_budget") == "4096" and flag(cmd, "--max_tokens") == "4096"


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
    (["--budgets", "32832"], "no-eviction control"),
    (["--budgets", "1000"], "multiple of residual_length"),
    (["--budgets", "64"], "multiple of residual_length"),
    (["--budgets", "512", "--n_large", "448"], "n_large"),
    (["--tasks", "svamp"], "unknown task"),  # gsm8k is a task now (shared with scissorhands-kv)
    (["--methods", "h2o"], "unknown method"),
])
def test_invalid_configs_fail_before_running(argv, message):
    with pytest.raises(ValueError, match=message):
        commands(*argv)


def test_zeus_passed_through_only_when_set():
    assert all("--zeus" in c for c in commands("--zeus"))
    assert all("--zeus" not in c for c in commands())


def test_impl_is_a_path_level_and_passed_through():
    base = commands("--n_examples", "10", "--impl", "baseline")
    opt = commands("--n_examples", "10", "--impl", "nosync")

    assert all(flag(c, "--impl") == "baseline" for c in base) and all(flag(c, "--impl") == "nosync" for c in opt)
    assert {flag(c, "--output_dir").split("/")[-2] for c in opt} == {"nosync"}
    assert {flag(c, "--output_dir") for c in base}.isdisjoint(flag(c, "--output_dir") for c in opt)


def test_default_impl_is_the_fastest():
    assert {flag(c, "--impl") for c in commands()} == {"cudagraph"}


def test_unknown_impl_rejected():
    with pytest.raises(SystemExit):
        commands("--impl", "fast")


def test_rollouts_and_greedy_are_passed_through_only_when_given():
    assert all("--rollouts" not in c and "--greedy" not in c for c in commands())
    cmds = commands("--rollouts", "1", "--greedy")
    assert all(flag(c, "--rollouts") == "1" and "--greedy" in c for c in cmds)
