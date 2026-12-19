"""deploy/ (the combined sweep on a GCP VM), with fake gcloud, uv, tmux, nvidia-smi and sleep on PATH.
The fake gcloud runs each SSH command in a local bash whose home is a temp folder holding the real
vm_run_sweep.sh, so the watchdog's quoting and state logic run for real."""
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = ["gcp_create_vm.sh", "gcp_push_and_setup.sh", "vm_setup.sh", "vm_run_sweep.sh", "gcp_watchdog.sh",
           "gcp_fetch_and_stop.sh"]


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

FAKES = {
    # uv run --frozen python orchestrate.py ARGS: --dry_run reports the jobs left; a run records its
    # arguments and finishes them (unless the test made runs fail)
    "uv": r'''shift 4
if [[ " $* " == *" --dry_run "* ]]; then
  echo "10 jobs (scissorhands 4, vase 6); $((10 - $(cat "$FAKE_STATE/left"))) done, $(cat "$FAKE_STATE/left") to run"
  exit 0
fi
echo "$*" >> "$FAKE_STATE/runs"
[ -e "$FAKE_STATE/runs_fail" ] && exit 1
echo 0 > "$FAKE_STATE/left"
''',
    "nvidia-smi": 'printf "0\\n1\\n"\n',
    "sleep": "exit 0\n",
    "tmux": r'''case "$1" in
  has-session) exit 1 ;;
  new) [ "$4" = autostop ] && exit 0; echo "$5" >> "$FAKE_STATE/sweep_commands"; bash -c "$5" >/dev/null 2>&1; exit 0 ;;
esac
''',
    "gcloud": r'''echo "$*" >> "$FAKE_STATE/gcloud_calls"
case "$*" in
  *"instances describe"*) cat "$FAKE_STATE/vm_state" ;;
  *"instances start"*) printf RUNNING > "$FAKE_STATE/vm_state" ;;
  *"instances stop"*) printf TERMINATED > "$FAKE_STATE/vm_state"; touch "$FAKE_STATE/stopped" ;;
  *"instances delete"*) touch "$FAKE_STATE/deleted" ;;
  *"compute scp"*) [ -e "$FAKE_STATE/scp_fails" ] && exit 1; touch "$FAKE_STATE/copied" ;;
  *"compute ssh"*) for a in "$@"; do last="$a"; done; HOME="$FAKE_HOME" bash -c "$last" ;;
esac
''',
}


class Env:
    def __init__(self, tmp):
        self.state, self.bin, self.home, self.local = tmp / "state", tmp / "bin", tmp / "vm_home", tmp / "local"
        for d in (self.state, self.bin, self.home / "hpml" / "deploy", self.local / "deploy"):
            d.mkdir(parents=True)
        for name, text in FAKES.items():
            p = self.bin / name
            p.write_text("#!/usr/bin/env bash\n" + text, newline="\n")
            p.chmod(p.stat().st_mode | stat.S_IEXEC)
        (self.state / "vm_state").write_text("RUNNING")
        (self.state / "left").write_text("3")
        self.copy("vm_run_sweep.sh", self.home / "hpml" / "deploy")
        for f in ("gcp_watchdog.sh", "gcp_fetch_and_stop.sh"):
            self.copy(f, self.local / "deploy")

    @staticmethod
    def copy(name, to):
        (to / name).write_bytes((REPO / "deploy" / name).read_bytes().replace(b"\r\n", b"\n"))

    def env(self, **over):
        env = {**os.environ, "PATH": str(self.bin) + os.pathsep + os.environ["PATH"], "FAKE_STATE": str(self.state),
               "FAKE_HOME": str(self.home), "PROJECT": "p", "ZONE": "z", "VM": "v"}
        return {**env, **{k: str(v) for k, v in over.items()}}

    def run(self, script, *args, **over):
        return subprocess.run([BASH, str(script), *args], env=self.env(**over), capture_output=True, text=True,
                              timeout=120)

    def watchdog(self, **over):
        return self.run(self.local / "deploy" / "gcp_watchdog.sh", **over)

    def has(self, name):
        return (self.state / name).exists()

    def read(self, name):
        return (self.state / name).read_text() if self.has(name) else ""


@pytest.fixture
def e(tmp_path):
    return Env(tmp_path)


def test_scripts_parse():
    for name in SCRIPTS:
        r = subprocess.run([BASH, "-n", str(REPO / "deploy" / name)], capture_output=True, text=True)
        assert r.returncode == 0, (name, r.stderr)


# ---------------------------------------------------------------- gcp_create_vm.sh
@pytest.mark.parametrize("gpu_type,gpus,machine", [("a100", 1, "a2-highgpu-1g"), ("a100", 8, "a2-highgpu-8g"),
                                                   ("a100", 16, "a2-megagpu-16g"), ("a100-80gb", 2, "a2-ultragpu-2g"),
                                                   ("l4", 1, "g2-standard-8"), ("l4", 4, "g2-standard-48")])
def test_create_vm_picks_the_machine_with_the_gpus_built_in(e, gpu_type, gpus, machine):
    r = e.run(REPO / "deploy" / "gcp_create_vm.sh", GPU_TYPE=gpu_type, GPUS=gpus, DRY_RUN=1, VM="")
    assert r.returncode == 0, r.stderr
    assert f"--machine-type={machine}" in r.stdout and "--accelerator" not in r.stdout
    assert "--provisioning-model=SPOT" in r.stdout and "--instance-termination-action=STOP" in r.stdout
    assert f"hpml-{gpu_type}x{gpus}-spot" in r.stdout


def test_create_vm_on_demand_and_unsupported_counts(e):
    r = e.run(REPO / "deploy" / "gcp_create_vm.sh", SPOT=0, DRY_RUN=1, VM="")
    assert "SPOT" not in r.stdout and "hpml-a100x1 " in r.stdout
    r = e.run(REPO / "deploy" / "gcp_create_vm.sh", GPUS=3, DRY_RUN=1)
    assert r.returncode == 2 and "unsupported" in r.stderr
    assert not e.has("gcloud_calls")  # nothing was created


# ---------------------------------------------------------------- vm_run_sweep.sh
def test_run_sweep_uses_every_gpu_of_the_vm_and_clears_a_stale_lock(e):
    lock = e.home / "hpml" / "sweep_results" / "qwen3_0.6b" / "orchestrate.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text("1")
    r = e.run(e.home / "hpml" / "deploy" / "vm_run_sweep.sh", "--n_examples", "2", HOME=e.home)
    assert r.returncode == 0, r.stdout + r.stderr
    assert e.read("runs").split() == ["--config", "configs/qwen3_0.6b.toml", "--gpus", "0,1", "--n_examples", "2"]
    assert not lock.exists()


def test_run_sweep_gpus_override_and_check(e):
    script = e.home / "hpml" / "deploy" / "vm_run_sweep.sh"
    r = e.run(script, "--check", HOME=e.home, GPUS="1")
    assert r.returncode != 0 and "jobs left: 3" in r.stdout
    e.run(script, HOME=e.home, GPUS="1", CONFIG="configs/full.toml")
    assert "--config configs/full.toml --gpus 1" in e.read("runs")
    assert e.run(script, "--check", HOME=e.home).returncode == 0


# ---------------------------------------------------------------- gcp_watchdog.sh
def test_watchdog_runs_the_sweep_then_copies_and_stops(e):
    r = e.watchdog(ARGS="--n_examples 2")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "sweep finished" in r.stdout
    assert "vm_run_sweep.sh --n_examples 2" in e.read("sweep_commands")
    assert "--gpus 0,1 --n_examples 2" in e.read("runs")
    assert e.has("copied") and e.has("stopped") and not e.has("deleted")


def test_watchdog_restarts_a_reclaimed_vm(e):
    (e.state / "vm_state").write_text("TERMINATED")
    r = e.watchdog()
    assert r.returncode == 0 and "restarted it" in r.stdout
    assert "instances start" in e.read("gcloud_calls")


def test_watchdog_gives_up_on_a_failing_sweep_but_still_copies_and_stops(e):
    (e.state / "runs_fail").write_text("")
    r = e.watchdog(MAX_FAILS=2)
    assert r.returncode == 1 and "giving up" in r.stdout
    assert e.read("runs").count("--config") == 2
    assert e.has("copied") and e.has("stopped")


def test_watchdog_without_the_repo_on_the_vm_stops_it(e):
    (e.home / "hpml" / "deploy" / "vm_run_sweep.sh").unlink()
    r = e.watchdog()
    assert r.returncode == 1 and "gcp_push_and_setup.sh first" in r.stdout
    assert e.has("stopped") and not e.has("runs")


def test_watchdog_exits_non_zero_if_the_copy_failed(e):
    (e.state / "scp_fails").write_text("")
    r = e.watchdog()
    assert r.returncode == 1 and e.has("stopped")
