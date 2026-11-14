#!/usr/bin/env python3
"""
deploy/run_sweep.sh and deploy/gcp_watchdog.sh, with fake uv, tmux, sudo, sleep and gcloud on PATH.
The fake gcloud runs each SSH command in a local bash, so the real quoting and state logic are exercised;
the fake VM's "home" is a temp folder holding the real run_sweep.sh and summarize.py.
"""
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def find_bash():
    git = shutil.which("git")
    if os.name == "nt" and git:  # not System32\bash.exe, which is WSL
        candidate = Path(git).resolve().parent.parent / "bin" / "bash.exe"
        if candidate.exists():
            return str(candidate)
    found = shutil.which("bash")
    return None if os.name == "nt" and (not found or "system32" in found.lower()) else found


BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")

FAKE_UV = r'''#!/usr/bin/env bash
# uv run --frozen python X ...: fake the eval, run anything else for real
shift 3
if [ "$1" = eval_longbench_v2.py ]; then
  echo "$*" >> "$FAKE_STATE/eval_calls"
  out=""; prev=""
  for a in "$@"; do [ "$prev" = --out ] && out="$a"; prev="$a"; done
  "$REAL_PY" "$FAKE_STATE/fake_eval.py" "$out"
  exit $?
fi
exec "$REAL_PY" "$@"
'''

FAKE_EVAL = r'''
import json, os, sys
out, state = sys.argv[1], os.environ["FAKE_STATE"]
expect = int(os.environ.get("FAKE_ROWS", "4"))
crash_path = os.path.join(state, "crash_runs")
crashes = int(open(crash_path).read()) if os.path.exists(crash_path) else 0
stop = 1 if crashes > 0 else expect  # a crashing run writes one row
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f:
    for i in range(stop):
        f.write(json.dumps({"_id": f"id{i}", "difficulty": "easy", "length": "short", "pred": "A", "judge": True,
                            "error": None, "prompt_tokens": 100, "new_tokens": 0, "final_kv_mb": 1.0, "full_kv_mb": 8.0,
                            "peak_kv_tokens_per_head": 50, "prefill_s": 1.0, "decode_s": 0.0}) + "\n")
if crashes > 0:
    with open(crash_path, "w") as f:
        f.write(str(crashes - 1))
    if os.path.exists(os.path.join(state, "reclaim_on_crash")):
        with open(os.path.join(state, "vm_state"), "w") as f:
            f.write("TERMINATED")
    sys.exit(1)
'''

FAKE_TMUX = r'''#!/usr/bin/env bash
# Sessions finish instantly: "new" runs a sweep to the end, so has-session never finds one still running,
# unless the test created $FAKE_STATE/sweep_running.
case "$1" in
  has-session)
    [ "$3" = sweep ] && [ -e "$FAKE_STATE/sweep_running" ] && exit 0
    [ "$3" = autostop ] && [ -e "$FAKE_STATE/autostop_running" ] && exit 0
    exit 1 ;;
  new)
    if [ "$4" = autostop ]; then touch "$FAKE_STATE/autostop_running"; exit 0; fi
    echo "$5" >> "$FAKE_STATE/sweep_commands"
    bash -c "$5" >/dev/null 2>&1
    exit 0 ;;
esac
'''

FAKE_GCLOUD = r'''#!/usr/bin/env bash
echo "$*" >> "$FAKE_STATE/gcloud_calls"
case "$*" in
  *"instances describe"*)
    if [ -e "$FAKE_STATE/auth_expired" ]; then echo "ERROR: Reauthentication failed. cannot prompt"; exit 1; fi
    cat "$FAKE_STATE/vm_state" ;;
  *"instances start"*)
    if [ -e "$FAKE_STATE/no_capacity" ]; then
      rm "$FAKE_STATE/no_capacity"; echo "ZONE_RESOURCE_POOL_EXHAUSTED" >&2; exit 1
    fi
    if [ -e "$FAKE_STATE/start_denied" ]; then echo "PERMISSION_DENIED: start" >&2; exit 1; fi
    printf RUNNING > "$FAKE_STATE/vm_state" ;;
  *"instances stop"*) printf TERMINATED > "$FAKE_STATE/vm_state"; touch "$FAKE_STATE/stopped" ;;
  *"compute scp"*)
    if [ -e "$FAKE_STATE/scp_fails" ]; then echo "scp failed" >&2; exit 1; fi
    touch "$FAKE_STATE/copied" ;;
  *"compute ssh"*)
    if [ -e "$FAKE_STATE/ssh_fails" ]; then echo "Permission denied (publickey)" >&2; exit 255; fi
    for a in "$@"; do last="$a"; done
    HOME="$FAKE_HOME" bash -c "$last" ;;
esac
'''


class Env:
    def __init__(self, tmp):
        self.state = tmp / "state"
        self.bin = tmp / "bin"
        self.home = tmp / "vm_home"
        self.repo = self.home / "scissorhands-kv"
        self.local = tmp / "local_repo"
        for d in (self.state, self.bin, self.repo / "deploy", self.local / "deploy"):
            d.mkdir(parents=True)
        for name, text in {"uv": FAKE_UV, "tmux": FAKE_TMUX, "gcloud": FAKE_GCLOUD, "sudo": 'touch "$FAKE_STATE/shutdown"\n',
                           "sleep": "exit 0\n"}.items():
            path = self.bin / name
            path.write_text(text if text.startswith("#!") else "#!/usr/bin/env bash\n" + text, newline="\n")
            path.chmod(path.stat().st_mode | stat.S_IEXEC)
        (self.state / "fake_eval.py").write_text(FAKE_EVAL)
        (self.state / "vm_state").write_text("RUNNING")
        for f in ("deploy/run_sweep.sh", "deploy/vm_autostop.sh", "summarize.py"):
            self.copy(f, self.repo)
        for f in ("deploy/gcp_watchdog.sh", "deploy/gcp_fetch_and_stop.sh"):
            self.copy(f, self.local)

    @staticmethod
    def copy(rel, root):
        (root / rel).write_bytes((REPO / rel).read_bytes().replace(b"\r\n", b"\n"))
        (root / rel).chmod((root / rel).stat().st_mode | stat.S_IEXEC)

    def env(self, **over):
        env = {**os.environ, "PATH": str(self.bin) + os.pathsep + os.environ["PATH"], "FAKE_STATE": str(self.state),
               "FAKE_HOME": str(self.home), "REAL_PY": sys.executable, "PROJECT": "p", "ZONE": "z", "VM": "v"}
        return {**env, **{k: str(v) for k, v in over.items()}}

    def run_sweep(self, *args, **over):
        over.setdefault("HOME", self.home)
        return subprocess.run([BASH, str(self.repo / "deploy/run_sweep.sh"), *args], env=self.env(**over),
                              capture_output=True, text=True, timeout=120)

    def watchdog(self, **over):
        over.setdefault("LIMIT", 4)
        return subprocess.run([BASH, str(self.local / "deploy/gcp_watchdog.sh")], env=self.env(**over),
                              capture_output=True, text=True, timeout=120)

    def flag(self, name, content=""):
        (self.state / name).write_text(content)

    def has(self, name):
        return (self.state / name).exists()

    def read(self, name):
        return (self.state / name).read_text()

    def results(self):
        return sorted(p.name for p in (self.repo / "results").iterdir())


@pytest.fixture
def e(tmp_path):
    return Env(tmp_path)


# ---------------------------------------------------------------- run_sweep.sh
def test_finished_sweep_writes_summary_and_check_passes(e):
    assert e.run_sweep("--check", LIMIT=4, MODE="choice").returncode != 0
    r = e.run_sweep(LIMIT=4, MODE="choice")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Qwen2.5-3B-Instruct_32000_choice_limit4_summary.txt" in e.results()
    assert e.run_sweep("--check", LIMIT=4, MODE="choice").returncode == 0


def test_crash_means_no_summary_and_exit_1(e):
    e.flag("crash_runs", "1")
    r = e.run_sweep(LIMIT=4, MODE="choice")
    assert r.returncode == 1
    assert "SWEEP NOT FINISHED" in r.stderr
    assert not [f for f in e.results() if f.endswith("summary.txt")]
    assert e.run_sweep("--check", LIMIT=4, MODE="choice").returncode != 0


def test_leftover_summary_does_not_count_as_finished(e):
    (e.repo / "results").mkdir()
    summary = e.repo / "results/Qwen2.5-3B-Instruct_32000_choice_limit4_summary.txt"
    summary.write_text("old")
    assert e.run_sweep("--check", LIMIT=4, MODE="choice").returncode != 0
    e.flag("crash_runs", "1")
    assert e.run_sweep(LIMIT=4, MODE="choice").returncode == 1
    assert not summary.exists()


def test_failed_rows_do_not_count_as_finished(e):
    assert e.run_sweep(LIMIT=4, MODE="choice").returncode == 0
    path = e.repo / "results/Qwen2.5-3B-Instruct_32000_choice_limit4_r2.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["error"] = "OOM"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert e.run_sweep("--check", LIMIT=4, MODE="choice").returncode != 0


def test_limit_ratios_and_options_get_their_own_files(e):
    r = e.run_sweep(LIMIT=4, MODE="choice", RATIOS="4 10", LOAD_IN_4BIT=1, MODEL="Qwen/Qwen2.5-7B-Instruct")
    assert r.returncode == 0, r.stdout + r.stderr
    tag = "Qwen2.5-7B-Instruct_32000_choice_4bit_limit4"
    assert e.results() == sorted([f"{tag}_full.jsonl", f"{tag}_r4.jsonl", f"{tag}_r10.jsonl", f"{tag}_r4-10_summary.txt"])
    calls = e.read("eval_calls").splitlines()
    assert len(calls) == 3
    assert all("--load_in_4bit" in c and "--limit 4" in c and "--mode choice" in c for c in calls)
    assert "--budget none" in calls[0] and "--ratio 10" in calls[2]


def test_default_full_sweep_keeps_its_old_filenames(e):
    r = e.run_sweep(MODE="choice", FAKE_ROWS=503)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Qwen2.5-3B-Instruct_32000_choice_summary.txt" in e.results()
    assert "Qwen2.5-3B-Instruct_32000_choice_r5.jsonl" in e.results()


def test_only_untruncated_needs_expect_and_is_passed_on(e):
    assert e.run_sweep(MODE="choice", ONLY_UNTRUNCATED=1).returncode == 2
    r = e.run_sweep(MODE="choice", ONLY_UNTRUNCATED=1, EXPECT=4, RATIOS="4")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "--only_untruncated" in e.read("eval_calls")
    assert "Qwen2.5-3B-Instruct_32000_choice_whole_full.jsonl" in e.results()


def test_budgets_and_policy_without_full_get_their_own_files(e):
    r = e.run_sweep(LIMIT=4, MODE="choice", RATIOS="none", BUDGETS="2000 8000", POLICY="random", FULL=0)
    assert r.returncode == 0, r.stdout + r.stderr
    tag = "Qwen2.5-3B-Instruct_32000_choice_limit4"
    assert e.results() == sorted([f"{tag}_b2000_random.jsonl", f"{tag}_b8000_random.jsonl",
                                  f"{tag}_nofull_b2000-8000_random_summary.txt"])
    calls = e.read("eval_calls").splitlines()
    assert len(calls) == 2 and all("--policy random" in c for c in calls)
    assert "--budget 2000" in calls[0] and "--budget 8000" in calls[1]
    assert e.run_sweep("--check", LIMIT=4, MODE="choice", RATIOS="none", BUDGETS="2000 8000",
                       POLICY="random", FULL=0).returncode == 0


def test_shuffle_is_passed_on_and_gets_its_own_files(e):
    r = e.run_sweep(LIMIT=4, MODE="choice", RATIOS="10 50", SHUFFLE=1)
    assert r.returncode == 0, r.stdout + r.stderr
    tag = "Qwen2.5-3B-Instruct_32000_choice_shuf_limit4"
    assert e.results() == sorted([f"{tag}_full.jsonl", f"{tag}_r10.jsonl", f"{tag}_r50.jsonl", f"{tag}_r10-50_summary.txt"])
    calls = e.read("eval_calls").splitlines()
    assert len(calls) == 3 and all("--shuffle_choices" in c for c in calls)


def test_watchdog_passes_shuffle_through(e):
    r = e.watchdog(MODE="choice", RATIOS="10", SHUFFLE=1)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Qwen2.5-3B-Instruct_32000_choice_shuf_limit4_r10.jsonl" in e.results()


def planted(e, rows=4):
    (e.repo / "data").mkdir(exist_ok=True)
    (e.repo / "data/planted_v1.jsonl").write_text("{}\n" * rows)


def test_data_file_and_closed_book_get_their_own_files_and_expect_the_files_rows(e):
    assert e.run_sweep(MODE="choice", RATIOS="none", DATA_FILE="data/planted_v1.jsonl").returncode == 2  # missing
    planted(e)
    r = e.run_sweep(MODE="choice", RATIOS="none", DATA_FILE="data/planted_v1.jsonl", CLOSED_BOOK=1)
    assert r.returncode == 0, r.stdout + r.stderr                   # 4 rows each satisfies EXPECT = 4 lines
    tag = "Qwen2.5-3B-Instruct_32000_choice_planted_v1"
    assert e.results() == sorted([f"{tag}_full.jsonl", f"{tag}_closedbook.jsonl", f"{tag}_fullonly_cb_summary.txt"])
    calls = e.read("eval_calls").splitlines()
    assert len(calls) == 2 and all("--data_file data/planted_v1.jsonl" in c for c in calls)
    assert "--closed_book" not in calls[0] and "--closed_book" in calls[1]
    planted(e, rows=5)                                              # a longer file: the runs are no longer complete
    assert e.run_sweep("--check", MODE="choice", RATIOS="none", DATA_FILE="data/planted_v1.jsonl",
                       CLOSED_BOOK=1).returncode != 0


def test_watchdog_passes_data_file_and_closed_book_through(e):
    planted(e)
    r = e.watchdog(MODE="choice", RATIOS="5", POLICY="random", DATA_FILE="data/planted_v1.jsonl", CLOSED_BOOK=1, LIMIT="")
    assert r.returncode == 0, r.stdout + r.stderr
    tag = "Qwen2.5-3B-Instruct_32000_choice_planted_v1"
    assert e.results() == sorted([f"{tag}_full.jsonl", f"{tag}_closedbook.jsonl", f"{tag}_r5_random.jsonl",
                                  f"{tag}_r5_random_cb_summary.txt"])


def test_full_zero_with_nothing_else_is_refused(e):
    assert e.run_sweep(LIMIT=4, MODE="choice", RATIOS="none", FULL=0).returncode == 2


# ---------------------------------------------------------------- gcp_watchdog.sh
def test_watchdog_normal_finish(e):
    r = e.watchdog(MODE="choice")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "sweep finished" in r.stdout
    assert e.has("copied") and e.has("stopped")
    assert e.has("autostop_running")


def test_watchdog_passes_settings_through_with_spaces_in_ratios(e):
    r = e.watchdog(MODE="choice", RATIOS="4 10", LOAD_IN_4BIT=1, MODEL="Qwen/Qwen2.5-7B-Instruct")
    assert r.returncode == 0, r.stdout + r.stderr
    tag = "Qwen2.5-7B-Instruct_32000_choice_4bit_limit4"
    assert f"{tag}_r10.jsonl" in e.results() and f"{tag}_r4-10_summary.txt" in e.results()
    assert "r5" not in " ".join(e.results())


def test_watchdog_passes_budgets_policy_and_full_through(e):
    r = e.watchdog(MODE="choice", RATIOS="none", BUDGETS="8000", POLICY="random", FULL=0)
    assert r.returncode == 0, r.stdout + r.stderr
    tag = "Qwen2.5-3B-Instruct_32000_choice_limit4"
    assert e.results() == sorted([f"{tag}_b8000_random.jsonl", f"{tag}_nofull_b8000_random_summary.txt"])


def test_watchdog_crash_then_resume(e):
    e.flag("crash_runs", "1")
    r = e.watchdog(MODE="choice")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "try 2" in r.stdout
    assert "sweep finished" in r.stdout


def test_watchdog_gives_up_on_repeated_crashes_and_still_copies_and_stops(e):
    e.flag("crash_runs", "1000")
    r = e.watchdog(MODE="choice", MAX_FAILS=2)
    assert r.returncode == 1
    assert "giving up" in r.stdout
    assert r.stdout.count("starting sweep") == 2
    assert e.has("copied") and e.has("stopped")


def test_watchdog_does_not_count_reclaims_as_failures(e):
    e.flag("reclaim_on_crash")
    e.flag("crash_runs", "15")  # each try runs 5 evals, so 3 tries end in a reclaim
    r = e.watchdog(MODE="choice", MAX_FAILS=1)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "VM was stopped: restarted it" in r.stdout
    assert "sweep finished" in r.stdout


def test_watchdog_reports_ssh_failure_and_gives_up(e):
    e.flag("ssh_fails")
    r = e.watchdog(MODE="choice", FAIL_LIMIT=0)
    assert r.returncode == 1
    assert "Permission denied" in r.stdout
    assert "GIVING UP" in r.stdout and "STILL BE RUNNING" in r.stdout


def test_watchdog_reports_expired_login_and_gives_up(e):
    e.flag("auth_expired")
    r = e.watchdog(MODE="choice", FAIL_LIMIT=0)
    assert r.returncode == 1
    assert "Reauthentication failed" in r.stdout
    assert "GIVING UP" in r.stdout


def test_watchdog_missing_repo_stops_the_vm(e):
    shutil.rmtree(e.repo)
    r = e.watchdog(MODE="choice")
    assert r.returncode == 1
    assert "gcp_push_and_setup.sh" in r.stdout
    assert e.has("stopped")


def test_watchdog_waits_out_no_capacity_but_reports_other_start_errors(e):
    (e.state / "vm_state").write_text("TERMINATED")
    e.flag("no_capacity")
    r = e.watchdog(MODE="choice")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "no capacity" in r.stdout

    (e.state / "vm_state").write_text("TERMINATED")
    e.flag("start_denied")
    r = e.watchdog(MODE="choice", FAIL_LIMIT=0)
    assert r.returncode == 1
    assert "PERMISSION_DENIED" in r.stdout


def test_watchdog_exits_non_zero_if_the_copy_failed(e):
    e.flag("scp_fails")
    r = e.watchdog(MODE="choice")
    assert r.returncode == 1
    assert "RESULTS NOT COPIED" in r.stdout
    assert e.has("stopped")


# ---------------------------------------------------------------- vm_autostop.sh
def run_autostop(e, **over):
    return subprocess.run([BASH, str(e.repo / "deploy/vm_autostop.sh")], env=e.env(AUTOSTOP_IDLE_S=120, **over),
                          capture_output=True, text=True, timeout=30)


def test_autostop_stops_the_vm_with_no_sweep_even_if_it_did_not_finish(e):
    assert run_autostop(e).returncode == 0
    assert e.has("shutdown")


def test_autostop_waits_while_a_sweep_is_running(e):
    e.flag("sweep_running")
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run([BASH, str(e.repo / "deploy/vm_autostop.sh")], env=e.env(AUTOSTOP_IDLE_S=120),
                       capture_output=True, text=True, timeout=3)
    assert not e.has("shutdown")


def test_keep_first_adds_a_sink_suffix_and_the_flag_to_compressed_runs_only(e):
    r = e.run_sweep(LIMIT=4, MODE="choice", RATIOS="5", POLICY="recent", KEEP_FIRST=4)
    assert r.returncode == 0, r.stdout + r.stderr
    tag = "Qwen2.5-3B-Instruct_32000_choice_limit4"
    assert e.results() == sorted([f"{tag}_full.jsonl", f"{tag}_r5_recent_sink4.jsonl",
                                  f"{tag}_r5_recent_sink4_summary.txt"])
    calls = e.read("eval_calls").splitlines()
    assert "--keep_first" not in calls[0] and "--keep_first 4" in calls[1] and "--policy recent" in calls[1]


def test_watchdog_passes_keep_first_through(e):
    r = e.watchdog(MODE="choice", RATIOS="5", FULL=0, KEEP_FIRST=4)
    assert r.returncode == 0, r.stdout + r.stderr
    tag = "Qwen2.5-3B-Instruct_32000_choice_limit4"
    assert e.results() == sorted([f"{tag}_r5_sink4.jsonl", f"{tag}_nofull_r5_sink4_summary.txt"])


def test_question_first_tags_every_run_and_passes_the_flag(e):
    r = e.run_sweep(LIMIT=4, MODE="choice", RATIOS="5", QUESTION_FIRST=1, KEEP_FIRST=4)
    assert r.returncode == 0, r.stdout + r.stderr
    tag = "Qwen2.5-3B-Instruct_32000_choice_qfirst_limit4"
    assert e.results() == sorted([f"{tag}_full.jsonl", f"{tag}_r5_sink4.jsonl", f"{tag}_r5_sink4_summary.txt"])
    calls = e.read("eval_calls").splitlines()
    assert all("--question_first" in c for c in calls)


def test_watchdog_passes_question_first_through(e):
    r = e.watchdog(MODE="choice", RATIOS="5", FULL=0, QUESTION_FIRST=1)
    assert r.returncode == 0, r.stdout + r.stderr
    tag = "Qwen2.5-3B-Instruct_32000_choice_qfirst_limit4"
    assert e.results() == sorted([f"{tag}_r5.jsonl", f"{tag}_nofull_r5_summary.txt"])


def test_protect_question_adds_a_suffix_and_the_flag_to_compressed_runs_only(e):
    r = e.run_sweep(LIMIT=4, MODE="choice", RATIOS="5", QUESTION_FIRST=1, KEEP_FIRST=4, PROTECT_QUESTION=1)
    assert r.returncode == 0, r.stdout + r.stderr
    tag = "Qwen2.5-3B-Instruct_32000_choice_qfirst_limit4"
    assert e.results() == sorted([f"{tag}_full.jsonl", f"{tag}_r5_sink4_protq.jsonl",
                                  f"{tag}_r5_sink4_protq_summary.txt"])
    calls = e.read("eval_calls").splitlines()
    assert "--protect_question" not in calls[0] and "--protect_question" in calls[1]


def test_protect_question_needs_question_first(e):
    r = e.run_sweep(LIMIT=4, MODE="choice", RATIOS="5", PROTECT_QUESTION=1)
    assert r.returncode == 2 and "QUESTION_FIRST" in r.stderr


def test_watchdog_passes_protect_question_through(e):
    r = e.watchdog(MODE="choice", RATIOS="5", FULL=0, QUESTION_FIRST=1, PROTECT_QUESTION=1)
    assert r.returncode == 0, r.stdout + r.stderr
    tag = "Qwen2.5-3B-Instruct_32000_choice_qfirst_limit4"
    assert e.results() == sorted([f"{tag}_r5_protq.jsonl", f"{tag}_nofull_r5_protq_summary.txt"])


def test_prefill_chunk_adds_a_suffix_and_the_flag_to_compressed_runs_only(e):
    r = e.run_sweep(LIMIT=4, MODE="choice", RATIOS="1.75", PREFILL_CHUNK=128)
    assert r.returncode == 0, r.stdout + r.stderr
    tag = "Qwen2.5-3B-Instruct_32000_choice_limit4"
    assert e.results() == sorted([f"{tag}_full.jsonl", f"{tag}_r1.75_pc128.jsonl", f"{tag}_r1.75_pc128_summary.txt"])
    calls = e.read("eval_calls").splitlines()
    assert "--prefill_chunk" not in calls[0] and "--prefill_chunk 128" in calls[1]


def test_default_prefill_chunk_keeps_the_old_file_names(e):
    r = e.run_sweep(LIMIT=4, MODE="choice", RATIOS="5", FULL=0, PREFILL_CHUNK=512)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Qwen2.5-3B-Instruct_32000_choice_limit4_r5.jsonl" in e.results()


def test_watchdog_passes_prefill_chunk_through(e):
    r = e.watchdog(MODE="choice", RATIOS="5", FULL=0, PREFILL_CHUNK=128)
    assert r.returncode == 0, r.stdout + r.stderr
    tag = "Qwen2.5-3B-Instruct_32000_choice_limit4"
    assert e.results() == sorted([f"{tag}_r5_pc128.jsonl", f"{tag}_nofull_r5_pc128_summary.txt"])
