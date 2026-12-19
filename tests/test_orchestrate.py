"""Offline tests for orchestrate.py (job grid, done checks, scheduler) and combine_results.py."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import combine_results as C  # noqa: E402
import orchestrate as O  # noqa: E402

SMALL = """
results_root = "{root}"
gpus = [1, 2]
retries = 1
n_examples = 0
harnesses = ["scissorhands", "vase"]
models = ["Qwen/Qwen3-0.6B"]
tasks = ["math500", "planted"]
budgets = [512]
dtype = "bfloat16"
max_new_tokens = 8192
long_doc_prompt_tokens = 32000
[scissorhands]
methods = ["full", "scissorhands", "random", "recent"]
long_doc_mode = "choice"
planted_file = "data/planted_qwen3.jsonl"
[vase]
methods = ["dense", "attn"]
control = true
impl = "cudagraph"
zeus = true
long_doc_max_tokens = 40960
"""


@pytest.fixture
def cfg_path(tmp_path):
    p = tmp_path / "small.toml"
    p.write_text(SMALL.format(root=(tmp_path / "res").as_posix()))
    return str(p)


def flag(cmd, name):
    return cmd[cmd.index(name) + 1] if name in cmd else None


def jobs_by_id(cfg_path, **over):
    return {j.id: j for j in O.build_jobs(O.load_config(cfg_path, over))}


# ------------------------------------------------------------------ job grid
def test_grid_size_and_harness_split(cfg_path):
    jobs = jobs_by_id(cfg_path)
    # per task: scissorhands full + 3 policies x 1 budget; vase dense + attn x (512, control)
    assert len(jobs) == 2 * (4 + 3)
    assert sum(j.harness == "vase" for j in jobs.values()) == 6


def test_scissorhands_cuda_graph_flag(cfg_path, tmp_path):
    sh = [j for j in O.build_jobs(O.load_config(cfg_path)) if j.harness == "scissorhands"]
    assert sh and not any("--cuda_graph" in j.cmd for j in sh)
    p = tmp_path / "graph.toml"
    p.write_text(open(cfg_path).read().replace('long_doc_mode = "choice"', 'long_doc_mode = "choice"\ncuda_graph = true'))
    sh = [j for j in O.build_jobs(O.load_config(str(p))) if j.harness == "scissorhands"]
    assert sh and all("--cuda_graph" in j.cmd for j in sh)
    for cfg in ("qwen3_0.6b.toml", "full.toml"):  # the sweeps graph every harness's decode
        assert O.load_config(os.path.join(ROOT, "configs", cfg))["scissorhands"]["cuda_graph"] is True


def test_scissorhands_commands(cfg_path):
    jobs = jobs_by_id(cfg_path)
    full = jobs["scissorhands__Qwen3-0.6B__math500__full__full"]
    assert full.cmd[1] == "eval_reasoning.py" and full.cwd == O.SH_DIR and full.baseline
    assert flag(full.cmd, "--budget") == "none" and flag(full.cmd, "--policy") == "scissorhands"
    assert flag(full.cmd, "--max_new_tokens") == "8192" and flag(full.cmd, "--dtype") == "bfloat16"
    assert "--limit" not in full.cmd
    rnd = jobs["scissorhands__Qwen3-0.6B__planted__random__512"]
    assert rnd.cmd[1] == "eval_longbench_v2.py" and flag(rnd.cmd, "--mode") == "choice"
    assert flag(rnd.cmd, "--data_file").endswith(os.path.join("data", "planted_qwen3.jsonl"))
    assert flag(rnd.cmd, "--budget") == "512" and flag(rnd.cmd, "--policy") == "random"
    assert flag(rnd.cmd, "--out") == rnd.out and rnd.out.endswith(os.path.join("planted", "random_b512.jsonl"))
    assert rnd.n_questions == 120
    assert "--max_new_tokens" not in rnd.cmd                       # choice mode: one forced step


def test_long_doc_generate_mode_gets_vases_answer_room(tmp_path):
    p = tmp_path / "gen.toml"
    p.write_text(SMALL.format(root="r").replace('long_doc_mode = "choice"', 'long_doc_mode = "generate"'))
    jobs = {j.id: j for j in O.build_jobs(O.load_config(str(p)))}
    j = jobs["scissorhands__Qwen3-0.6B__planted__full__full"]
    assert flag(j.cmd, "--mode") == "generate" and flag(j.cmd, "--max_new_tokens") == str(40960 - 32000)
    for cfg in ("full.toml", "qwen3_0.6b.toml"):  # the shipped sweeps generate, like VaSE
        assert O.load_config(os.path.join(ROOT, "configs", cfg))["scissorhands"]["long_doc_mode"] == "generate"


def test_vase_commands(cfg_path):
    jobs = jobs_by_id(cfg_path)
    dense = jobs["vase__Qwen3-0.6B__math500__dense__dense"]
    assert dense.cmd[1] == "vase.py" and dense.cwd == O.VASE_DIR
    assert flag(dense.cmd, "--tasks") == "math" and flag(dense.cmd, "--methods") == "dense"
    assert flag(dense.cmd, "--max_tokens") == "8192" and "--zeus" in dense.cmd and "--budgets" not in dense.cmd
    assert dense.out.endswith(os.path.join("math", "Qwen3-0.6B", "max_tokens_8192", "n_500", "cudagraph", "dense"))
    ctrl = jobs["vase__Qwen3-0.6B__planted__attn__control"]
    assert flag(ctrl.cmd, "--budgets") == "40960" == flag(ctrl.cmd, "--max_tokens") == ctrl.budget



def test_vase_rollouts_and_greedy_are_passed_only_when_configured(tmp_path):
    plain = tmp_path / "plain.toml"
    plain.write_text(SMALL.format(root=tmp_path / "r"))
    assert all("--rollouts" not in j.cmd and "--greedy" not in j.cmd
               for j in O.build_jobs(O.load_config(str(plain))) if j.harness == "vase")
    one = tmp_path / "one.toml"
    one.write_text(SMALL.format(root=tmp_path / "r").replace('[vase]\n', '[vase]\nrollouts = 1\ngreedy = true\n'))
    jobs = {j.id: j for j in O.build_jobs(O.load_config(str(one)))}
    v = jobs["vase__Qwen3-0.6B__math500__attn__512"]
    assert flag(v.cmd, "--rollouts") == "1" and "--greedy" in v.cmd
    sampled = {j.id: j for j in O.build_jobs(O.load_config(str(plain)))}["vase__Qwen3-0.6B__math500__attn__512"]
    assert v.est_hours == pytest.approx(sampled.est_hours / 8)  # math500 samples 8 by default

def test_n_examples_caps_and_is_passed(cfg_path):
    jobs = jobs_by_id(cfg_path, n_examples=200)
    sh = jobs["scissorhands__Qwen3-0.6B__planted__full__full"]
    assert sh.n_questions == 120 and flag(sh.cmd, "--limit") == "120"
    v = jobs["vase__Qwen3-0.6B__math500__attn__512"]
    assert v.n_questions == 200 and flag(v.cmd, "--n_examples") == "200" and f"{os.sep}n_200{os.sep}" in v.out


def test_filter(cfg_path):
    jobs = O.build_jobs(O.load_config(cfg_path))
    got = O.apply_filter(jobs, "harness=vase,task=planted,budget=512|dense")
    assert sorted(j.id for j in got) == ["vase__Qwen3-0.6B__planted__attn__512", "vase__Qwen3-0.6B__planted__dense__dense"]
    assert len(O.apply_filter(jobs, "model=Qwen3-0.6B")) == len(jobs)
    with pytest.raises(SystemExit):
        O.apply_filter(jobs, "gpu=1")


def test_bad_config_rejected(tmp_path):
    p = tmp_path / "bad.toml"
    p.write_text(SMALL.format(root="r").replace('"math500"', '"math"'))
    with pytest.raises(SystemExit, match="unknown tasks"):
        O.load_config(str(p))


def test_task_tables_agree_with_vase():
    """vase.py names its output dir after min(n_examples, task size): the done check must use the same."""
    sys.path.insert(0, O.VASE_DIR)
    from parallel_run_hf import choose_task_config
    vase_cfg = choose_task_config(model_size=None)
    for task, size in O.TASK_SIZE.items():
        v = vase_cfg[O.VASE_TASK.get(task, task)]
        assert (v["n_examples"], v["total_run"]) == (size, O.VASE_ROLLOUTS[task]), task


def test_trimmed_config():
    cfg = O.load_config(os.path.join(ROOT, "configs", "qwen3_0.6b.toml"))
    jobs = O.build_jobs(cfg)
    # per task: scissorhands 13, vase 26, H2O 5 (dense + 4 budgets), LRU 9 (full + 2 methods x 4 budgets)
    assert {j.model for j in jobs} == {"Qwen/Qwen3-0.6B"} and len(jobs) == 4 * (13 + 26 + 5 + 9)
    assert {j.task for j in jobs if j.harness == "h2o"} == {"planted", "math500", "gpqa", "aime26"}
    assert {j.task for j in jobs if j.harness == "lru"} == {"planted", "math500", "gpqa", "aime26"}
    assert {j.task for j in jobs} == {"planted", "math500", "gpqa", "aime26"}


H2O_SECTION = """
[h2o]
methods = ["dense", "h2o"]
observation_window = 0
prompt_reserve = 4096
"""


def h2o_cfg(tmp_path, tasks='["math500", "planted", "longbench_v2"]'):
    p = tmp_path / "h2o.toml"
    p.write_text(SMALL.format(root=(tmp_path / "res").as_posix())
                 .replace('harnesses = ["scissorhands", "vase"]', 'harnesses = ["h2o"]')
                 .replace('tasks = ["math500", "planted"]', f"tasks = {tasks}") + H2O_SECTION)
    return str(p)


def test_h2o_commands(tmp_path):
    jobs = jobs_by_id(h2o_cfg(tmp_path))
    # dense + h2o x 1 budget on every task
    assert len(jobs) == 3 * 2 and {j.task for j in jobs.values()} == {"math500", "planted", "longbench_v2"}
    dense = jobs["h2o__Qwen3-0.6B__math500__dense__dense"]
    assert dense.cmd[0] == O.h2o_python() and dense.cmd[1] == "evaluate.py" and dense.cwd == O.H2O_DIR
    assert dense.baseline and flag(dense.cmd, "--mode") == "dense" and "--h2o-budget-tokens" not in dense.cmd
    # the same question file as VaSE (and scissorhands-kv)
    assert flag(dense.cmd, "--dataset") == "shared" and flag(dense.cmd, "--task-name") == "math"
    assert flag(dense.cmd, "--task-file") == os.path.join(O.VASE_DIR, "data", "math", "test.jsonl")
    assert flag(dense.cmd, "--model") == "Qwen/Qwen3-0.6B"
    assert flag(dense.cmd, "--max-new-tokens") == "8192" and flag(dense.cmd, "--max-model-len") == str(8192 + 4096)
    assert "--overwrite" in dense.cmd and "--limit" not in dense.cmd
    assert dense.out.endswith(os.path.join("h2o", "Qwen3-0.6B", "math500", "dense_bdense.jsonl"))
    assert flag(dense.cmd, "--out") == dense.out
    lb = jobs["h2o__Qwen3-0.6B__longbench_v2__h2o__512"]
    assert flag(lb.cmd, "--mode") == "h2o" and flag(lb.cmd, "--h2o-budget-tokens") == "512"
    assert flag(lb.cmd, "--task-name") == "longbench_v2"
    assert flag(lb.cmd, "--task-file") == os.path.join(O.VASE_DIR, "data", "longbench_v2", "test.jsonl")
    assert flag(lb.cmd, "--max-model-len") == "40960"
    assert flag(lb.cmd, "--max-new-tokens") == str(40960 - 32000 - O.H2O_TEMPLATE_ROOM)
    assert flag(jobs["h2o__Qwen3-0.6B__planted__h2o__512"].cmd, "--task-name") == "planted"
    small = jobs_by_id(h2o_cfg(tmp_path), n_examples=3)["h2o__Qwen3-0.6B__math500__h2o__512"]
    assert flag(small.cmd, "--limit") == "3" and small.n_questions == 3


def test_h2o_needs_its_section_and_known_methods(tmp_path):
    p = tmp_path / "bad.toml"
    p.write_text(SMALL.format(root="r").replace('harnesses = ["scissorhands", "vase"]', 'harnesses = ["h2o"]'))
    with pytest.raises(SystemExit, match=r"\[h2o\] section"):
        O.load_config(str(p))
    p.write_text(p.read_text() + H2O_SECTION.replace('"h2o"]', '"snapkv"]'))
    with pytest.raises(SystemExit, match="unknown methods"):
        O.load_config(str(p))


def write_h2o(path, samples, failed=0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(json.dumps({"record_type": "run"}) + "\n")
        for r in samples:
            f.write(json.dumps({"record_type": "sample", **r}) + "\n")
        if failed is not None:
            f.write(json.dumps({"record_type": "summary", "failed_samples": failed,
                                "excluded_samples": sum(r.get("status") == "excluded" for r in samples)}) + "\n")


def test_h2o_done_needs_the_summary_and_no_failures(tmp_path):
    path = str(tmp_path / "h2o_b512.jsonl")
    assert not O.h2o_done(path)
    write_h2o(path, [{"status": "completed"}], failed=None)      # no summary line: cut short
    assert not O.h2o_done(path)
    write_h2o(path, [{"status": "completed"}, {"status": "failed"}], failed=1)
    assert not O.h2o_done(path)
    write_h2o(path, [{"status": "completed"}, {"status": "excluded"}], failed=0)
    assert O.h2o_done(path)


def test_model_factor_reads_the_size():
    assert [O.model_factor(m) for m in ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-4B", "Qwen/Qwen3-14B")] == [1.0, 2.5, 6.0]


def test_longest_jobs_first():
    cfg = O.load_config(O.DEFAULT_CONFIG)
    jobs = O.build_jobs(cfg)
    assert [j.est_hours for j in jobs] == sorted((j.est_hours for j in jobs), reverse=True)
    assert jobs[0].model == "Qwen/Qwen3-14B"
    # + LRU: full + 2 methods x 4 budgets on the 5 tasks it has a runner for
    assert len(jobs) == 3 * 8 * (13 + 26 + 5) + 3 * 5 * 9


# ------------------------------------------------------------------ done checks
def write_rows(path, ids, error_ids=()):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps({"_id": i, "judge": True, "error": "OOM" if i in error_ids else None}) + "\n")
        f.write('{"_id": "cut off')


def test_scissorhands_done_needs_every_question_without_errors(tmp_path):
    p = str(tmp_path / "a.jsonl")
    assert not O.sh_done(p, 2)
    write_rows(p, ["q1", "q2"], error_ids={"q2"})
    assert not O.sh_done(p, 2)
    write_rows(p, ["q1", "q2"])
    assert O.sh_done(p, 2)


def test_vase_done_matches_its_config_dir(tmp_path):
    d = tmp_path / "attn"
    (d / "math_bs8_budget=512_attn_smooth").mkdir(parents=True)
    assert not O.vase_done(str(d), "math", "512")             # no metrics.json yet
    (d / "math_bs8_budget=512_attn_smooth" / "metrics.json").write_text("{}")
    assert O.vase_done(str(d), "math", "512")
    assert not O.vase_done(str(d), "math", "5120") and not O.vase_done(str(d), "math", "51")
    (tmp_path / "dense" / "math_bs8_dense").mkdir(parents=True)
    (tmp_path / "dense" / "math_bs8_dense" / "metrics.json").write_text("{}")
    assert O.vase_done(str(tmp_path / "dense"), "math", "dense")


def test_scissorhands_done_and_stale_follow_cuda_graph(tmp_path):
    p = str(tmp_path / "a.jsonl")
    assert O.sh_stale(p, True) is None                            # nothing there yet
    with open(p, "w", encoding="utf-8") as f:
        for i in ("q1", "q2"):
            f.write(json.dumps({"_id": i, "judge": True, "run": {"budget": 512}}) + "\n")
    assert O.sh_done(p, 2) and O.sh_stale(p) is None
    assert not O.sh_done(p, 2, cuda_graph=True)                   # eager rows don't finish a graphed job
    assert "2 rows decoded without CUDA graphs" in O.sh_stale(p, True)
    with open(p, "w", encoding="utf-8") as f:
        for i in ("q1", "q2"):
            f.write(json.dumps({"_id": i, "run": {"budget": 512, "cuda_graph": True}}) + "\n")
        f.write(json.dumps({"_id": "q3", "error": "OOM"}) + "\n")  # retried on resume, whatever its settings
    assert O.sh_done(p, 2, cuda_graph=True) and O.sh_stale(p, True) is None
    assert "2 rows decoded with CUDA graphs" in O.sh_stale(p, False)


def test_vase_done_and_stale_follow_rollouts_and_greedy(tmp_path):
    d = tmp_path / "attn"
    old = d / "math_bs8_budget=512_attn_smooth"                   # an earlier sweep's: 8 sampled rollouts
    old.mkdir(parents=True)
    (old / "metrics.json").write_text("{}")
    (old / "config.json").write_text(json.dumps({"params": {"bs": 8}}))
    assert O.vase_done(str(d), "math", "512", 8, False) and O.vase_stale(str(d), "math", "512", 8, False) is None
    assert not O.vase_done(str(d), "math", "512", 1, True)
    why = O.vase_stale(str(d), "math", "512", 1, True)
    assert "math_bs8_budget=512_attn_smooth (8 rollouts, sampled)" in why and "1 rollouts, greedy" in why
    assert O.vase_stale(str(d), "math", "1024", 1, True) is None  # another budget's job
    new = d / "math_bs1_budget=512_attn_smooth"
    new.mkdir()
    (new / "config.json").write_text(json.dumps({"params": {"bs": 1, "greedy": True}}))
    assert not O.vase_done(str(d), "math", "512", 1, True)        # no metrics.json yet
    (new / "metrics.json").write_text("{}")
    assert O.vase_done(str(d), "math", "512", 1, True)
    # same rollouts, other decoding: the job's own dir, whose config.json VaSE refuses to resume
    assert "math_bs1_budget=512_attn_smooth (1 rollouts, greedy)" in O.vase_stale(str(d), "math", "512", 1, False)


# ------------------------------------------------------------------ scheduler
FAKE = r"""
import json, os, sys, time
out, n, fail_first = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
marker = out + ".tried"
gpu = os.environ["CUDA_VISIBLE_DEVICES"]
with open(os.path.join(os.path.dirname(out), "spans.jsonl"), "a") as f:
    f.write(json.dumps({"gpu": gpu, "t0": time.time()}) + "\n")
time.sleep(0.3)
end = time.time()
with open(os.path.join(os.path.dirname(out), "spans.jsonl"), "a") as f:
    f.write(json.dumps({"gpu": gpu, "t1": end}) + "\n")
if fail_first and not os.path.exists(marker):
    open(marker, "w").close()
    sys.exit(3)
with open(out, "w") as f:
    for i in range(n):
        f.write(json.dumps({"_id": f"q{i}"}) + "\n")
"""


def fake_job(tmp_path, name, fail_first=False, always_fail=False):
    script = tmp_path / "fake.py"
    script.write_text(FAKE)
    out = str(tmp_path / f"{name}.jsonl")
    n = 3
    cmd = [sys.executable, str(script), out, str(n), "1" if fail_first else "0"]
    if always_fail:
        cmd = [sys.executable, "-c", "import sys; sys.exit(5)"]
    return O.Job(name, "scissorhands", "m", "math500", "full", "full", cmd, str(tmp_path), out, n, 1.0)


def test_sweep_runs_retries_and_gives_up(tmp_path):
    jobs = [fake_job(tmp_path, f"j{i}") for i in range(4)]
    jobs += [fake_job(tmp_path, "flaky", fail_first=True), fake_job(tmp_path, "broken", always_fail=True)]
    sweep = O.Sweep(jobs, [5, 6], str(tmp_path / "root"), retries=1, poll_s=0.02)
    finished, failed = sweep.run()

    assert sorted(j.id for j in finished) == ["flaky", "j0", "j1", "j2", "j3"]
    assert [j.id for j in failed] == ["broken"]
    with open(tmp_path / "root" / "state.jsonl") as f:
        state = [json.loads(line) for line in f]
    assert [s["attempt"] for s in state if s["job"] == "flaky"] == [1, 2]
    assert [s["attempt"] for s in state if s["job"] == "broken"] == [1, 2]
    assert {s["gpu"] for s in state} <= {5, 6}
    assert os.path.exists(tmp_path / "root" / "logs" / "broken.log")


def test_sweep_never_puts_two_jobs_on_one_gpu(tmp_path):
    jobs = [fake_job(tmp_path, f"j{i}") for i in range(5)]
    O.Sweep(jobs, [0, 1], str(tmp_path / "root"), retries=0, poll_s=0.02).run()
    spans = {}
    with open(tmp_path / "spans.jsonl") as f:
        events = [json.loads(line) for line in f]
    for gpu in ("0", "1"):
        starts = sorted(e["t0"] for e in events if e["gpu"] == gpu and "t0" in e)
        ends = sorted(e["t1"] for e in events if e["gpu"] == gpu and "t1" in e)
        spans[gpu] = len(starts)
        for nxt, prev_end in zip(starts[1:], ends):
            assert nxt >= prev_end  # the next job on a GPU starts after the previous one ended
    assert sum(spans.values()) == 5


def job(name, harness="vase", task="math500"):
    return O.Job(name, harness, "Qwen/Qwen3-0.6B", task, "m", "512", [], ".", name, 1, 1.0)


def test_sweep_keeps_a_group_on_its_gpu_and_never_idles(tmp_path):
    a1, a2, b1, c1, a3 = job("a1"), job("a2"), job("b1", task="gpqa"), job("c1", "h2o"), job("a3")
    sweep = O.Sweep([a1, a2, b1, c1, a3], [0, 1], str(tmp_path), retries=0)
    assert sweep.pick(0) is a1                     # binds group a to GPU 0
    assert sweep.pick(1) is b1                     # GPU 1 starts a group not bound yet
    assert sweep.pick(0) is a2                     # GPU 0 keeps to its group
    assert sweep.pick(1) is c1                     # another unbound group
    assert sweep.pick(1) is a3                     # nothing else left: GPU 1 takes group a's job
    assert sweep.bound == {a1.group: 0, b1.group: 1, c1.group: 1}


def test_main_resumes_skipping_done_jobs(cfg_path, tmp_path, monkeypatch, capsys):
    # Every job already complete: main runs nothing and still writes the combined table.
    cfg = O.load_config(cfg_path)
    for j in O.build_jobs(cfg):
        if j.harness == "scissorhands":
            write_rows(j.out, [f"q{i}" for i in range(j.n_questions)])
        else:
            name = (f"{O.VASE_TASK.get(j.task, j.task)}_bs{O.VASE_ROLLOUTS[j.task]}_"
                    + ("dense" if j.budget == "dense" else f"budget={j.budget}_attn"))
            os.makedirs(os.path.join(j.out, name), exist_ok=True)
            with open(os.path.join(j.out, name, "metrics.json"), "w") as f:
                json.dump({"n_examples": j.n_questions, "total_run": 8, "acc_mean": 0.5, "energy": None}, f)
    monkeypatch.setattr(O, "aggregate", lambda root: print("aggregated", root))
    assert O.main(["--config", cfg_path]) == 0
    out = capsys.readouterr().out
    assert "14 already done, 0 to run" in out and "aggregated" in out
    assert not os.path.exists(os.path.join(cfg["results_root"], "orchestrate.lock"))


def test_main_refuses_results_made_with_other_settings(cfg_path, capsys):
    cfg = O.load_config(cfg_path)
    j = next(j for j in O.build_jobs(cfg) if j.harness == "scissorhands")
    os.makedirs(os.path.dirname(j.out))
    with open(j.out, "w", encoding="utf-8") as f:                 # this sweep decodes eagerly
        f.write(json.dumps({"_id": "q0", "run": {"cuda_graph": True}}) + "\n")
    assert O.main(["--config", cfg_path, "--dry_run"]) == 0
    out = capsys.readouterr().out
    assert "stale" in out and "1 jobs have results made with other settings" in out
    with pytest.raises(SystemExit, match="refusing to mix"):
        O.main(["--config", cfg_path])
    out = capsys.readouterr().out
    assert j.id in out and "1 rows decoded with CUDA graphs" in out
    assert not os.path.exists(os.path.join(cfg["results_root"], "sweep_config.json"))  # nothing written


# ------------------------------------------------------------------ idle power
def test_measure_idle_once_per_gpu(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(O, "IDLE_CODE", "import json, os\n"
                        "g = os.environ['CUDA_VISIBLE_DEVICES']\n"
                        "print(json.dumps({'idle_w': None if g == '3' else 50.0 + int(g)}))\n")
    idle = O.measure_idle([1, 2, 3], str(tmp_path), 1)
    assert {k: v["idle_w"] for k, v in idle.items()} == {"1": 51.0, "2": 52.0}
    assert "GPU 3: idle power unavailable" in capsys.readouterr().out
    monkeypatch.setattr(O, "IDLE_CODE", "raise SystemExit('must not run again')")
    assert O.measure_idle([1, 2], str(tmp_path), 1) == idle      # already measured: kept, not re-measured
    assert O.measure_idle([4], str(tmp_path), 0) == idle         # idle_seconds 0: skipped


# ------------------------------------------------------------------ combine_results
def test_combine_gives_both_harnesses_the_same_columns(tmp_path):
    root = tmp_path / "res"
    sh = root / "scissorhands" / "Qwen3-0.6B" / "math500" / "random_b512.jsonl"
    sh.parent.mkdir(parents=True)
    rows = [{"_id": "a", "judge": True, "energy_total_j": 10.0, "energy_dynamic_j": 6.0, "gpu_idle_w": 50.0,
             "prompt_tokens": 100, "new_tokens": 100, "prefill_s": 1, "decode_s": 3,
             "peak_kv_tokens_per_head": 100, "final_kv_tokens_per_head": 50,
             "energy_prefill_j": 4.0, "energy_decode_j": 6.0, "hit_max_tokens": False, "peak_gpu_mb": 1000.0, "compressions": 56, "compress_s": 0.5,
             "needle_seen": 1.0, "needle_seen_end": 0.5, "kept_by_position": [0.2] * 9 + [1.0]},
            {"_id": "b", "judge": False, "energy_total_j": 30.0, "energy_dynamic_j": 14.0, "gpu_idle_w": 50.0,
             "prompt_tokens": 100, "new_tokens": 300, "prefill_s": 1, "decode_s": 5,
             "peak_kv_tokens_per_head": 100, "final_kv_tokens_per_head": 50,
             "energy_prefill_j": 4.0, "energy_decode_j": 26.0, "hit_max_tokens": True, "peak_gpu_mb": 1500.0, "compressions": 112, "compress_s": 1.5,
             "needle_seen": 0.5, "needle_seen_end": 0.0, "kept_by_position": [0.4] * 9 + [1.0]},
            {"_id": "c", "error": "OOM"}]
    sh.write_text("".join(json.dumps(r) + "\n" for r in rows))
    # the no-eviction baseline answered c too, so the question sets differ
    (sh.parent / "full_bfull.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (
        {"_id": "a", "judge": True, "energy_dynamic_j": 10.0}, {"_id": "b", "judge": True, "energy_dynamic_j": 20.0},
        {"_id": "c", "judge": False, "energy_dynamic_j": 30.0})))
    with open(root / "state.jsonl", "w") as f:
        f.write(json.dumps({"job": "x", "done": True, "gpu": 3, "out": str(sh)}) + "\n")
    (root / "gpu_idle.json").write_text(json.dumps({"4": {"idle_w": 40.0}}))
    v = root / "vase" / "math" / "Qwen3-0.6B" / "max_tokens_8192" / "n_2" / "cudagraph" / "attn"
    for name, acc, budget in (("math_bs8_budget=512_attn_smooth", 0.25, 512),
                              ("math_bs8_budget=8192_attn_smooth", 0.5, 8192)):
        (v / name).mkdir(parents=True)
        (v / name / "metrics.json").write_text(json.dumps({
            "n_examples": 2, "total_run": 8, "acc_mean": acc, "avg_generate_len": 1000.0, "total_time_s": 160.0,
            "energy": {"total_energy_j": 1600.0, "time_s": 20.0, "j_per_token": 0.1, "j_per_correct": 400.0},
            "cache": {"evictions_per_answer": 9.0, "eviction_s_per_answer": 0.01, "needle_seen_prefill": None,
                      "needle_seen_end": None, "kept_by_position": [0.5] * 10, "peak_gpu_mb": 2000.0,
                      "n_answers_with_stats": 16}}))
        (v / name / "config.json").write_text(json.dumps({
            "params": {"cli_params": ["--token_budget", str(budget), "--residual_length", "64"]},
            "provenance": {"gpu_index": "4"}}))
        # 2 questions x 8 rollouts; prompt 100 tokens (prefill_tokens / rollouts); every rollout 1,000 tokens
        with open(v / name / "per_question.jsonl", "w") as f:
            for q in range(2):
                f.write(json.dumps({"question": q, "run_group": 0, "correct": [True] * 8 if q == 0 else [True, False] * 4,
                                    "generate_len": [1000] * 8,
                                    "energy": {"prefill_tokens": 800, "time_s": 10.0, "gpu_energy_j": 800.0,
                                               "prefill": {"time_s": 1.0, "gpu_energy_j": 80.0},
                                               "decode": {"time_s": 9.0, "gpu_energy_j": 720.0}}}) + "\n")
    # VaSE's baseline: all right; question 1's rollouts all reach max_tokens (100 + 8,092 = 8,192)
    d = v.parent / "dense" / "math_bs8_dense"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"n_examples": 2, "total_run": 8, "acc_mean": 1.0}))
    with open(d / "per_question.jsonl", "w") as f:
        for q in range(2):
            f.write(json.dumps({"question": q, "run_group": 0, "correct": [True] * 8,
                                "generate_len": [1000 if q == 0 else 8092] * 8,
                                "energy": {"prefill_tokens": 800, "time_s": 10.0, "gpu_energy_j": 1600.0,
                                           "prefill": {"time_s": 1.0, "gpu_energy_j": 80.0},
                                           "decode": {"time_s": 9.0, "gpu_energy_j": 1520.0}}}) + "\n")
    (d / "config.json").write_text(json.dumps({"params": {}, "provenance": {"gpu_index": "4"}}))

    got = {(r["harness"], r["method"], r["budget"]): r for r in C.combine(str(root))}

    s = got[("scissorhands", "random", "512")]
    va = got[("vase", "attn", "512")]
    assert set(s) == set(va) == set(C.COLUMNS) and len(C.COLUMNS) == 47
    # decode path: VaSE graphs its eviction cache under impl cudagraph, never dense; these rows predate
    # scissorhands-kv's --cuda_graph
    assert va["decode"] == "cudagraph" and got[("vase", "dense", "dense")]["decode"] == "eager"
    assert s["decode"] == "eager" and s["graph_captures"] is None and s["idle_w_job"] == 50
    # against attn's control, which here has the same per-question scores and energy
    assert va["acc_delta_vs_control"] == 0 and va["dyn_energy_saved_vs_control_pct"] == 0
    assert va["same_questions_as_control"] is True and va["same_gpu_as_control"] is True
    assert got[("vase", "attn", "control")]["acc_delta_vs_control"] is None
    assert s["acc_delta_vs_control"] is None and s["dyn_energy_saved_vs_control_pct"] is None
    # time by phase; peak KV MB = peak tokens x Qwen3-0.6B's 2 x 28 layers x 8 KV heads x 128 x 2 bytes
    assert s["prefill_s_per_answer"] == 1 and s["decode_s_per_answer"] == 4
    assert s["peak_kv_mb_per_answer"] == pytest.approx(100 * 2 * 28 * 8 * 128 * 2 / 2 ** 20)
    assert s["same_gpu_as_baseline"] is None  # the baseline's GPU isn't in state.jsonl
    assert va["prefill_s_per_answer"] == 2 / 16 and va["decode_s_per_answer"] == 18 / 16
    assert va["same_gpu_as_baseline"] is True and va["gpu_energy_factor"] is None
    assert s["task"] == "math500" and s["n_questions"] == 2 and s["accuracy"] == 0.5 and s["errors"] == 1
    assert s["j_per_answer"] == 20
    assert s["dyn_j_per_answer"] == 10 and s["dyn_j_per_correct"] == 20 and s["idle_w"] == 50
    assert s["s_per_answer"] == 5 and s["gpu_index"] == 3
    assert s["tokens_seen_per_answer"] == 300 and s["peak_kv_tokens_per_head"] == 100
    assert s["evicted_pct"] == pytest.approx(100 * 500 / 600)
    # the seven metrics shared with VaSE
    assert s["accuracy_se"] == pytest.approx(0.5)
    assert s["dyn_prefill_j_per_answer"] == (8 - 50 * 2) / 2 and s["dyn_decode_j_per_answer"] == (32 - 50 * 8) / 2
    assert s["eviction_s_per_answer"] == 1
    assert s["needle_seen_end"] == 0.25
    assert s["kept_by_position"] == [0.3] * 9 + [1.0]
    # against full, on questions a and b: differences 0 and -1
    assert s["acc_delta"] == -0.5 and s["acc_delta_se"] == pytest.approx(0.5)
    assert s["dyn_energy_saved_pct"] == pytest.approx(100 * (1 - 20 / 30))
    assert s["same_questions_as_baseline"] is False and s["truncated_pct"] == 50
    # ratio 20/30 = 2/3; residuals 6 - 2/3 x 10 and 14 - 2/3 x 20 = -2/3, 2/3:
    # SE = sqrt((8/9) / (2 x 1)) / mean(10, 20) = (2/3) / 15
    assert s["dyn_energy_saved_se"] == pytest.approx(100 * (2 / 3) / 15)
    assert s["peak_gpu_mb"] == 1500
    full = got[("scissorhands", "full", "full")]
    assert full["acc_delta"] == 0 and full["same_questions_as_baseline"] is True

    assert va["task"] == "math500" and va["answers_per_question"] == 8 and va["j_per_answer"] == 100
    assert va["s_per_answer"] == 10 and va["gpu_index"] == "4" and va["idle_w"] == 40
    assert va["dyn_j_per_answer"] == (1600 - 40 * 20) / 16 and va["dyn_j_per_correct"] == 800 / 4
    assert va["tokens_seen_per_answer"] == 1100
    # 1,099 cache entries (the last token is never written), budget 512: peaks at 512 + 64, and evicts
    # 64 entries 9 times ((1099 - 512) // 64)
    assert va["peak_kv_tokens_per_head"] == 576 and va["evicted_pct"] == pytest.approx(100 * 576 / 1099)
    # per-question scores 1 and 0.5: se = std([1, .5], ddof=1) / sqrt(2)
    assert va["accuracy_se"] == pytest.approx(0.25)
    assert va["dyn_prefill_j_per_answer"] == (160 - 40 * 2) / 16 and va["dyn_decode_j_per_answer"] == (1440 - 40 * 18) / 16
    assert va["kept_by_position"] == [0.5] * 10 and va["needle_seen_end"] is None
    # against dense: question scores 1, 0.5 vs 1, 1; dynamic J per answer (800 - 400) / 8 vs (1600 - 400) / 8
    assert va["acc_delta"] == -0.25 and va["acc_delta_se"] == pytest.approx(0.25)
    assert va["dyn_energy_saved_pct"] == pytest.approx(100 * (1 - 50 / 150))
    assert va["same_questions_as_baseline"] is True and va["truncated_pct"] == 0
    assert va["dyn_energy_saved_se"] == 0 and va["peak_gpu_mb"] == 2000  # every question saves the same share
    assert got[("vase", "dense", "dense")]["truncated_pct"] == 50
    ctrl = got[("vase", "attn", "control")]
    assert ctrl["accuracy"] == 0.5 and ctrl["evicted_pct"] == 0
    md = (root / "combined.md").read_text(encoding="utf-8")
    assert "## Qwen3-0.6B / math500" in md and "| scissorhands | random | 512 |" in md and "dyn J/correct" in md
    assert all(c not in md for c in ("J/prompt tok", "needle prefill", "| compression |", "evictions/ans"))
    assert "| 50.0% ± 50.0 | -50.0 ± 50.0 * | 33.3 ± 4.4 | 50 |" in md and "0.30 / 1.00" in md
    lines = (root / "combined.csv").read_text().splitlines()
    assert lines[0].startswith("model,task,harness") and '"[0.3, 0.3' in "".join(lines)


def test_combine_scissorhands_uses_the_sweeps_idle_power_and_records_graphs(tmp_path):
    root = tmp_path / "res"
    d = root / "scissorhands" / "Qwen3-0.6B" / "math500"
    d.mkdir(parents=True)
    graph = {"cuda_graph": True}
    # own idle 50 W: dynamic 6 of 10 J means a 0.08 s window; the sweep read 25 W on this GPU: 10 - 2 = 8 J
    rows = [{"_id": "a", "judge": True, "energy_total_j": 10.0, "energy_dynamic_j": 6.0, "gpu_idle_w": 50.0,
             "prefill_s": 0.01, "decode_s": 0.06, "energy_prefill_j": 2.0, "energy_decode_j": 8.0,
             "graph_captures": 1, "run": graph},
            {"_id": "b", "judge": True, "energy_total_j": 20.0, "energy_dynamic_j": 10.0, "gpu_idle_w": 50.0,
             "prefill_s": 0.02, "decode_s": 0.17, "energy_prefill_j": 2.0, "energy_decode_j": 18.0,
             "graph_captures": 3, "run": graph}]
    (d / "full_bfull.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "random_b512.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with open(root / "state.jsonl", "w") as f:
        for name in ("full_bfull.jsonl", "random_b512.jsonl"):
            f.write(json.dumps({"job": name, "done": True, "gpu": 3, "out": str(d / name)}) + "\n")
    (root / "gpu_idle.json").write_text(json.dumps({"3": {"idle_w": 25.0}}))
    got = {r["method"]: r for r in C.combine(str(root))}
    s = got["random"]
    assert s["decode"] == "cudagraph" and s["graph_captures"] == 2
    assert s["idle_w"] == 25 and s["idle_w_job"] == 50
    assert s["dyn_j_per_answer"] == pytest.approx((8 + 15) / 2)  # 20 - 25 x 0.2 = 15
    assert s["dyn_prefill_j_per_answer"] == pytest.approx((4 - 25 * 0.03) / 2)
    assert s["dyn_energy_saved_pct"] == pytest.approx(0)
    md = (root / "combined.md").read_text(encoding="utf-8")
    assert "| scissorhands | random | 512 | cudagraph | 2 |" in md


def test_combine_choice_mode_decodes_nothing_and_a_task_reads_idle_power_one_way(tmp_path):
    root = tmp_path / "res"
    d = root / "scissorhands" / "Qwen3-0.6B" / "planted"
    d.mkdir(parents=True)
    # choice mode, run with cuda_graph on: the answer is read from the prefill's logits
    row = {"_id": "a", "judge": True, "energy_total_j": 10.0, "energy_dynamic_j": 6.0, "gpu_idle_w": 50.0,
           "prefill_s": 0.08, "decode_s": 0.0, "new_tokens": 0, "run": {"mode": "choice", "cuda_graph": True}}
    (d / "full_bfull.jsonl").write_text(json.dumps(row) + "\n")
    (d / "random_b512.jsonl").write_text(json.dumps(row) + "\n")
    # the sweep read the baseline's GPU, but state.jsonl doesn't say where the random job ran
    (root / "state.jsonl").write_text(json.dumps({"job": "x", "done": True, "gpu": 3,
                                                  "out": str(d / "full_bfull.jsonl")}) + "\n")
    (root / "gpu_idle.json").write_text(json.dumps({"3": {"idle_w": 25.0}}))
    got = {r["method"]: r for r in C.combine(str(root))}
    assert got["random"]["decode"] == got["full"]["decode"] == "none" and got["random"]["graph_captures"] is None
    # both subtract their jobs' own 50 W: 25 W on one side and 50 W on the other would make the same
    # answer look 25% cheaper (6 J against 10 - 25 x 0.08 = 8 J)
    assert got["full"]["idle_w"] == got["random"]["idle_w"] == 50
    assert got["random"]["dyn_energy_saved_pct"] == pytest.approx(0)
    assert "| scissorhands | random | 512 | none |" in (root / "combined.md").read_text(encoding="utf-8")


def write_vase_config(method_dir, name, gpu, questions, bs=8, greedy=False):
    """A finished VaSE config dir: every question half right, 100 J and 1 s per batch of rollouts."""
    (method_dir / name).mkdir(parents=True)
    (method_dir / name / "metrics.json").write_text(json.dumps({"n_examples": len(questions), "total_run": bs,
                                                                "acc_mean": 0.5}))
    (method_dir / name / "config.json").write_text(json.dumps({"params": {"greedy": greedy},
                                                               "provenance": {"gpu_index": gpu}}))
    with open(method_dir / name / "per_question.jsonl", "w") as f:
        for q in questions:
            f.write(json.dumps({"question": q, "run_group": 0, "correct": ([True, False] * bs)[:bs],
                                "generate_len": [100] * bs,
                                "energy": {"prefill_tokens": 10 * bs, "time_s": 1.0, "gpu_energy_j": 100.0,
                                           "prefill": {"time_s": 0.1, "gpu_energy_j": 10.0},
                                           "decode": {"time_s": 0.9, "gpu_energy_j": 90.0}}}) + "\n")


def test_combine_marks_control_comparisons_and_pairs_vase_by_rollouts(tmp_path):
    root = tmp_path / "res"
    v = root / "vase" / "math" / "Qwen3-0.6B" / "max_tokens_8192" / "n_2" / "cudagraph"
    write_vase_config(v / "attn", "math_bs8_budget=512_attn_smooth", "4", [0, 1])
    write_vase_config(v / "attn", "math_bs8_budget=8192_attn_smooth", "5", [0])  # control: other GPU, one question
    write_vase_config(v / "dense", "math_bs8_dense", "4", [0, 1])
    # another sweep's config in the same root, one greedy answer per question: no reference of its own
    write_vase_config(v / "attn", "math_bs1_budget=512_attn_smooth", "4", [0, 1], bs=1, greedy=True)
    (root / "gpu_idle.json").write_text(json.dumps({"4": {"idle_w": 40.0}, "5": {"idle_w": 40.0}}))
    got = {(r["method"], r["budget"], r["answers_per_question"]): r for r in C.combine(str(root))}
    a8, a1 = got[("attn", "512", 8)], got[("attn", "512", 1)]
    assert a8["acc_delta"] == 0 and a8["acc_delta_vs_control"] == 0
    assert a8["same_questions_as_control"] is False and a8["same_gpu_as_control"] is False
    assert a1["acc_delta"] is None and a1["acc_delta_vs_control"] is None
    md = (root / "combined.md").read_text(encoding="utf-8")
    cells = next(c for c in ([x.strip() for x in line.strip("|").split("|")] for line in md.splitlines()
                             if line.startswith("| vase | attn | 512 |")) if c[6] == "8")
    assert cells[11].endswith(" *") and cells[12].endswith(" †")   # Δacc and dyn saved vs control


def test_combine_h2o_rows_against_dense(tmp_path):
    root = tmp_path / "res"
    d = root / "h2o" / "Qwen3-0.6B" / "math500"

    def q(sid, correct, j, s, out=100, capped=False, **extra):
        return {"status": "output-capped" if capped else "completed", "sample_id": sid, "correct": correct,
                "gpu_energy_joules": j, "latency_seconds": s, "input_tokens": 50, "output_tokens": out,
                "hit_output_token_limit": capped, "peak_allocated_gpu_memory_bytes": 2 ** 30, **extra}

    def cache(peak, evicted, evict_s, pre_j, pre_s, dec_j, dec_s):
        return {"peak_kv_tokens_per_head": peak, "evicted_tokens_per_head": evicted, "eviction_seconds": evict_s,
                "prefill_gpu_energy_joules": pre_j, "prefill_window_seconds": pre_s,
                "decode_gpu_energy_joules": dec_j, "decode_window_seconds": dec_s}

    # dense never compacts: peak None (every token held), nothing evicted
    write_h2o(str(d / "dense_bdense.jsonl"), [q("a", True, 300.0, 2.0, **cache(None, 0.0, 0.0, 30.0, 0.2, 270.0, 1.8)),
                                             q("b", True, 500.0, 4.0, **cache(None, 0.0, 0.0, 50.0, 0.4, 450.0, 3.6))])
    write_h2o(str(d / "h2o_b512.jsonl"), [q("a", True, 200.0, 2.0, **cache(140, 10.0, 0.1, 20.0, 0.2, 180.0, 1.8)),
                                         q("b", False, 400.0, 4.0, out=300, capped=True,
                                           **cache(300, 50.0, 0.3, 40.0, 0.4, 360.0, 3.6)),
                                         {"status": "excluded", "sample_id": "c"}])
    # a file from before the runner recorded its cache: those columns stay blank
    write_h2o(str(d / "h2o_b1024.jsonl"), [q("a", True, 200.0, 2.0)])
    with open(root / "state.jsonl", "w") as f:
        for name in ("dense_bdense.jsonl", "h2o_b512.jsonl"):
            f.write(json.dumps({"job": name, "done": True, "gpu": 2, "out": str(d / name)}) + "\n")
    (root / "gpu_idle.json").write_text(json.dumps({"2": {"idle_w": 50.0}}))

    got = {(r["harness"], r["method"], r["budget"]): r for r in C.combine(str(root))}
    h, base = got[("h2o", "h2o", "512")], got[("h2o", "dense", "dense")]
    assert set(h) == set(C.COLUMNS) and h["decode"] == "cudagraph"
    assert h["task"] == "math500" and h["n_questions"] == 2 and h["accuracy"] == 0.5 and h["errors"] == 1
    assert h["j_per_answer"] == 300 and h["idle_w"] == 50 and h["gpu_index"] == 2
    # dynamic: 200 - 50 x 2 = 100 and 400 - 50 x 4 = 200, against the baseline's 200 and 300
    assert h["dyn_j_per_answer"] == 150 and h["dyn_j_per_correct"] == 300
    assert h["dyn_energy_saved_pct"] == pytest.approx(100 * (1 - 300 / 500))
    assert h["acc_delta"] == -0.5 and h["same_questions_as_baseline"] is True
    assert h["s_per_answer"] == 3 and h["avg_generated_tokens"] == 200 and h["tokens_seen_per_answer"] == 250
    assert h["truncated_pct"] == 50 and h["peak_gpu_mb"] == 1024
    # measured cache: peaks 140 and 300; evicted (10 + 50) of (150 + 350) tokens per head
    assert h["peak_kv_tokens_per_head"] == 220 and h["evicted_pct"] == pytest.approx(12)
    assert h["eviction_s_per_answer"] == pytest.approx(0.2)
    # phases: prefill (20 + 40) J over 0.6 s, decode (180 + 360) J over 5.4 s, idle 50 W, 2 answers
    assert h["dyn_prefill_j_per_answer"] == pytest.approx((60 - 50 * 0.6) / 2)
    assert h["dyn_decode_j_per_answer"] == pytest.approx((540 - 50 * 5.4) / 2)
    assert h["needle_seen_end"] is None and h["kept_by_position"] is None
    assert base["acc_delta"] == 0 and base["errors"] == 0
    assert base["peak_kv_tokens_per_head"] == 150 and base["evicted_pct"] == 0 and base["eviction_s_per_answer"] == 0
    old = got[("h2o", "h2o", "1024")]
    assert old["peak_kv_tokens_per_head"] is None and old["evicted_pct"] is None
    assert old["eviction_s_per_answer"] is None and old["dyn_prefill_j_per_answer"] is None
    md = (root / "combined.md").read_text(encoding="utf-8")
    assert "| h2o | dense | dense |" in md and "| h2o | h2o | 512 |" in md


def test_energy_saved_is_corrected_when_the_baseline_ran_on_another_gpu(tmp_path):
    root = tmp_path / "res"
    d = root / "h2o" / "Qwen3-0.6B" / "math500"

    def q(sid, j, s):
        return {"status": "completed", "sample_id": sid, "correct": True, "gpu_energy_joules": j,
                "latency_seconds": s, "input_tokens": 50, "output_tokens": 100}

    write_h2o(str(d / "dense_bdense.jsonl"), [q("a", 300.0, 2.0), q("b", 500.0, 4.0)])
    write_h2o(str(d / "h2o_b512.jsonl"), [q("a", 200.0, 2.0), q("b", 400.0, 4.0)])
    with open(root / "state.jsonl", "w") as f:
        for name, gpu in (("dense_bdense.jsonl", 2), ("h2o_b512.jsonl", 3)):
            f.write(json.dumps({"job": name, "done": True, "gpu": gpu, "out": str(d / name)}) + "\n")
    # dynamic reference work: GPU 2 550 J, GPU 3 1,100 J; median 825, so factors 2/3 and 4/3
    (root / "gpu_idle.json").write_text(json.dumps({
        "2": {"idle_w": 50.0, "work_j": 1050.0, "work_s": 10.0},
        "3": {"idle_w": 50.0, "work_j": 1600.0, "work_s": 10.0}}))
    got = {(r["method"], r["budget"]): r for r in C.combine(str(root))}
    h, base = got[("h2o", "512")], got[("dense", "dense")]
    assert h["same_gpu_as_baseline"] is False and base["same_gpu_as_baseline"] is True
    assert h["gpu_energy_factor"] == pytest.approx(4 / 3) and base["gpu_energy_factor"] == pytest.approx(2 / 3)
    # dynamic J: 100 + 200 on GPU 3 against 200 + 300 on GPU 2 -> 40% as measured, 70% corrected
    assert h["dyn_j_per_answer"] == 150
    assert h["dyn_energy_saved_pct"] == pytest.approx(100 * (1 - (300 / (4 / 3)) / (500 / (2 / 3))))
    md = (root / "combined.md").read_text(encoding="utf-8")
    assert "70 ±" in md and "†" in md


# ------------------------------------------------------------------ LRU (lru-kv)
LRU_SECTION = """
[lru]
methods = ["full", "lru", "lru_pq", "recent"]
keep_first = 4
pool = 7
question_share = 0.5
long_doc_mode = "generate"
cuda_graph = true
"""


def lru_cfg(tmp_path, tasks='["math500", "planted", "gpqa"]'):
    p = tmp_path / "lru.toml"
    p.write_text(SMALL.format(root=(tmp_path / "res").as_posix())
                 .replace('harnesses = ["scissorhands", "vase"]', 'harnesses = ["scissorhands", "vase", "lru"]')
                 .replace('tasks = ["math500", "planted"]', f"tasks = {tasks}") + LRU_SECTION)
    return str(p)


def test_lru_commands(tmp_path):
    jobs = {j.id: j for j in O.build_jobs(O.load_config(lru_cfg(tmp_path))) if j.harness == "lru"}
    # full + 3 methods x 1 budget, on math500, planted and gpqa
    assert len(jobs) == 3 * 4
    full = jobs["lru__Qwen3-0.6B__math500__full__full"]
    assert full.cmd[1] == "eval_math500.py" and full.cwd == O.LRU_DIR and full.baseline
    assert flag(full.cmd, "--data_file") == O.task_file("math500")       # the shared questions
    assert flag(full.cmd, "--budget") == "none" and flag(full.cmd, "--policy") == "lru"
    assert flag(full.cmd, "--max_new_tokens") == "8192" and flag(full.cmd, "--dtype") == "bfloat16"
    assert "--cuda_graph" in full.cmd and flag(full.cmd, "--profile_n") == "0"
    assert flag(full.cmd, "--task") == "math500"
    gpqa = jobs["lru__Qwen3-0.6B__gpqa__lru__512"]                        # same runner, gpqa's questions
    assert gpqa.cmd[1] == "eval_math500.py" and flag(gpqa.cmd, "--task") == "gpqa"
    assert flag(gpqa.cmd, "--data_file") == O.task_file("gpqa")
    pq = jobs["lru__Qwen3-0.6B__math500__lru_pq__512"]
    assert flag(pq.cmd, "--pool") == "7" and "--question_share" not in pq.cmd   # no document to question
    assert flag(jobs["lru__Qwen3-0.6B__math500__recent__512"].cmd, "--policy") == "recent"
    ppq = jobs["lru__Qwen3-0.6B__planted__lru_pq__512"]
    assert ppq.cmd[1] == "eval_longbench_v2.py" and flag(ppq.cmd, "--question_share") == "0.5"
    assert flag(ppq.cmd, "--data_file").endswith(os.path.join("data", "planted_qwen3.jsonl"))
    assert flag(ppq.cmd, "--mode") == "generate" and "--no_force" in ppq.cmd
    assert flag(ppq.cmd, "--max_new_tokens") == str(40960 - 32000)
    assert ppq.out.endswith(os.path.join("lru", "Qwen3-0.6B", "planted", "lru_pq_b512.jsonl"))
    assert ppq.settings == {"cuda_graph": True}


def test_lru_has_no_jobs_for_tasks_without_a_runner(tmp_path):
    jobs = O.build_jobs(O.load_config(lru_cfg(tmp_path, '["math500", "hmmt"]')))
    assert {j.task for j in jobs if j.harness == "lru"} == {"math500"}
    assert any(j.task == "hmmt" for j in jobs if j.harness != "lru")


def test_lru_needs_its_section_and_known_methods(tmp_path):
    p = lru_cfg(tmp_path)
    text = open(p).read()
    open(p, "w").write(text.replace("[lru]", "[lru_off]"))
    with pytest.raises(SystemExit, match=r"\[lru\] section"):
        O.load_config(p)
    open(p, "w").write(text.replace('"lru_pq", "recent"', '"lru_pq", "h2o"'))
    with pytest.raises(SystemExit, match="unknown methods"):
        O.load_config(p)


def test_lru_done_follows_cuda_graph(tmp_path):
    job = [j for j in O.build_jobs(O.load_config(lru_cfg(tmp_path, '["planted"]')))
           if j.harness == "lru"][0]
    os.makedirs(os.path.dirname(job.out), exist_ok=True)
    with open(job.out, "w", encoding="utf-8") as f:
        for i in range(120):
            f.write(json.dumps({"_id": f"q{i}", "correct": 1, "run": {"cuda_graph": False}}) + "\n")
    assert not job.done() and "120 rows decoded without CUDA graphs" in job.stale()
    with open(job.out, "w", encoding="utf-8") as f:
        for i in range(120):
            f.write(json.dumps({"_id": f"q{i}", "correct": 1, "run": {"cuda_graph": True}}) + "\n")
    assert job.done() and job.stale() is None


def test_combine_lru_rows(tmp_path):
    root = tmp_path / "res"
    d = root / "lru" / "Qwen3-0.6B" / "planted"
    d.mkdir(parents=True)

    def row(i, correct, joules, evicted):
        return {"_id": f"q{i}", "correct": correct, "energy_total_j": joules, "energy_dynamic_j": joules / 2,
                "gpu_idle_w": 50.0, "prefill_s": 0.5 * joules / 100, "decode_s": 0.5 * joules / 100,
                "energy_prefill_j": joules / 2, "energy_decode_j": joules / 2, "prompt_tokens": 900,
                "new_tokens": 100, "peak_kv_tokens": 600 if evicted else 1000, "evicted": evicted,
                "hit_cap": False, "kept_by_position": [1.0] * 10, "peak_gpu_mb": 2000.0,
                "run": {"mode": "generate", "cuda_graph": True}}
    # Qwen3-0.6B: 28 layers x 8 KV heads = 224 heads; 224 x 500 evicted = 500 per head of 1000 seen
    (d / "full_bfull.jsonl").write_text("".join(json.dumps(row(i, 1, 100.0, 0)) + "\n" for i in range(2)))
    (d / "lru_pq_b512.jsonl").write_text("".join(json.dumps(row(i, i, 50.0, 224 * 500)) + "\n"
                                                 for i in range(2)))
    got = {r["method"]: r for r in C.combine(str(root)) if r["harness"] == "lru"}
    pq = got["lru_pq"]
    assert pq["accuracy"] == 0.5 and got["full"]["accuracy"] == 1.0
    assert pq["decode"] == "cudagraph" and pq["peak_kv_tokens_per_head"] == 600
    assert pq["evicted_pct"] == pytest.approx(50) and got["full"]["evicted_pct"] == pytest.approx(0)
    assert pq["acc_delta"] == pytest.approx(-0.5) and pq["dyn_energy_saved_pct"] == pytest.approx(50)
    assert pq["truncated_pct"] == 0 and pq["kept_by_position"] == [1.0] * 10
    md = (root / "combined.md").read_text(encoding="utf-8")
    assert "| lru | lru_pq | 512 | cudagraph |" in md and "lru: 1 greedy answer per question" in md
