#!/usr/bin/env bash
# Runs ON YOUR MACHINE, after gcp_push_and_setup.sh has finished. Starts the combined sweep
# (deploy/vm_run_sweep.sh -> orchestrate.py on every GPU of the VM), restarts the VM and the sweep after
# any Spot reclaim (orchestrate.py resumes: finished jobs are skipped, and each harness resumes inside a
# job), then copies the results back and stops the VM. If this script dies, reclaims aren't handled,
# results aren't copied, and only the VM's own backup (vm_autostop.sh) stops it, 30 minutes after the
# sweep ends. Rerun it to pick up where it left off.
#   PROJECT=my-proj ZONE=us-central1-a VM=hpml-a100x1-spot ./deploy/gcp_watchdog.sh
# CONFIG: the sweep config (default configs/qwen3_0.6b.toml). ARGS: extra orchestrate.py arguments, e.g.
# ARGS="--n_examples 2" for a smoke pass. GPUS: a comma list to use only some of the VM's GPUs.
# Exits 0 only if every job finished and the results were copied.
set -uo pipefail
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"
VM="${VM:-hpml-a100x1-spot}"
CONFIG="${CONFIG:-configs/qwen3_0.6b.toml}"
ARGS="${ARGS:-}"
GPUS="${GPUS:-}"
MAX_FAILS="${MAX_FAILS:-3}"      # sweep exits with jobs left, in a row (orchestrate.py already retries each job)
FAIL_LIMIT="${FAIL_LIMIT:-3600}" # seconds of SSH or gcloud errors before giving up
POLL_S="${POLL_S:-300}"
export PROJECT ZONE VM
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN="CONFIG=$CONFIG ${GPUS:+GPUS=$GPUS }bash ~/hpml/deploy/vm_run_sweep.sh"
AUTOSTOP="tmux has-session -t autostop 2>/dev/null || tmux new -d -s autostop 'bash ~/hpml/scissorhands-kv/deploy/vm_autostop.sh'"
ERR="$(mktemp)"
trap 'rm -f "$ERR"' EXIT
fails=0
failing_since=""
result=0

log() { echo "$(date +%T) $*"; }
status() { gcloud compute instances describe "$VM" --zone="$ZONE" --project="$PROJECT" --format="value(status)" 2>&1; }
remote() { gcloud compute ssh "$VM" --zone="$ZONE" --project="$PROJECT" --tunnel-through-iap --quiet --command "$1" </dev/null 2>"$ERR"; }
last_error() { grep -v -e '^$' -e 'External IP address was not found' "$ERR" | tail -n 3 | tr -s ' \r\n' ' ' | cut -c1-500; }

# SSH and gcloud errors can be temporary, but a VM nobody can reach is still billing, so don't wait forever.
failure() {
  log "$1"
  [ -n "$failing_since" ] || failing_since=$SECONDS
  if [ $((SECONDS - failing_since)) -ge "$FAIL_LIMIT" ]; then
    log "GIVING UP after $FAIL_LIMIT s of errors. THE VM MAY STILL BE RUNNING AND BILLING: check it, fix the error above, then rerun this script."
    exit 1
  fi
  sleep 30
}

while true; do
  S=$(status)
  case "$S" in
    RUNNING) ;;
    TERMINATED)
      fails=0   # a reclaim, not the sweep's fault
      if gcloud compute instances start "$VM" --zone="$ZONE" --project="$PROJECT" >/dev/null 2>"$ERR"; then
        failing_since=""
        log "VM was stopped: restarted it"; sleep 60
      elif grep -q -E 'ZONE_RESOURCE_POOL_EXHAUSTED|does not have enough resources|stockout' "$ERR"; then
        failing_since=""
        log "VM is stopped and $ZONE has no capacity: retrying in 5 min"; sleep 300
      else
        failure "VM won't start: $(last_error)"
      fi
      continue ;;
    STOPPING|SUSPENDING|PROVISIONING|STAGING|REPAIRING) failing_since=""; log "VM is $S: waiting"; sleep 30; continue ;;
    *) failure "can't read the VM's state: $(echo "$S" | tr -s ' \r\n' ' ' | cut -c1-500)"; continue ;;
  esac

  T=$(remote "if [ ! -f ~/hpml/deploy/vm_run_sweep.sh ]; then echo STATE=NOREPO; elif tmux has-session -t sweep 2>/dev/null; then echo STATE=RUNNING; elif $RUN --check $ARGS >/dev/null 2>&1; then echo STATE=DONE; else echo STATE=IDLE; fi" | tr -d '\r' | sed -n 's/^STATE=//p')
  case "$T" in
    DONE) log "sweep finished"; break ;;
    NOREPO) log "~/hpml/deploy/vm_run_sweep.sh isn't on the VM: run deploy/gcp_push_and_setup.sh first"; result=1; break ;;
    RUNNING)
      failing_since=""
      # A reclaim kills this session, so it is re-created here whenever it's missing.
      remote "$AUTOSTOP"
      log "running: $(remote "tail -n 1 ~/hpml/sweep.log 2>/dev/null" | tr -d '\r' | cut -c1-200)"
      sleep "$POLL_S" ;;
    IDLE)
      failing_since=""
      if [ "$fails" -ge "$MAX_FAILS" ]; then log "sweep exited $fails times in a row with jobs left: giving up (see ~/hpml/sweep.log on the VM)"; result=1; break; fi
      fails=$((fails+1)); log "starting sweep (try $fails of $MAX_FAILS since the last reclaim)"
      remote "$AUTOSTOP; tmux new -d -s sweep '$RUN $ARGS 2>&1 | tee -a ~/hpml/sweep.log'"
      sleep 60 ;;
    *) failure "SSH failed: $(last_error)" ;;
  esac
done

if ! "$ROOT/deploy/gcp_fetch_and_stop.sh"; then
  log "RESULTS NOT COPIED"
  result=1
fi
exit "$result"
