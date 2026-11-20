#!/usr/bin/env bash
# Runs ON YOUR MACHINE, after gcp_push_and_setup.sh has finished. Starts the sweep, restarts the VM and
# the sweep after any Spot reclaim, then copies the results back and stops the VM. If it dies, reclaims
# aren't handled, results aren't copied, and only the VM's own backup stops it, 30 minutes after the
# sweep ends. Rerun it to pick up where it left off.
#   PROJECT=my-proj ZONE=us-west1-b VM=scissorhands-t4-spot MODE=choice ./deploy/gcp_watchdog.sh
# Sweep settings, passed on to run_sweep.sh: MODEL, MAX_LEN, MODE, RATIOS, BUDGETS, POLICY, FULL, LIMIT, LOAD_IN_4BIT,
# ONLY_UNTRUNCATED, EXPECT, SHUFFLE, DATA_FILE, CLOSED_BOOK, KEEP_FIRST, QUESTION_FIRST,
# PROTECT_QUESTION, PREFILL_CHUNK, NORMALIZE_SCORES
# SWEEP_SCRIPT=run_reasoning_sweep.sh runs the MATH-500 / GSM8K sweep instead (also passes TASK and MAX_NEW).
# Exits 0 only if the sweep finished and its results were copied.
set -uo pipefail
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"
VM="${VM:-scissorhands-t4}"
MODE="${MODE:-choice}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
MAX_LEN="${MAX_LEN:-32000}"
RATIOS="${RATIOS:-2 3 4 5}"
LIMIT="${LIMIT:-}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-}"
ONLY_UNTRUNCATED="${ONLY_UNTRUNCATED:-}"
SHUFFLE="${SHUFFLE:-}"
EXPECT="${EXPECT:-}"
BUDGETS="${BUDGETS:-}"
POLICY="${POLICY:-scissorhands}"
KEEP_FIRST="${KEEP_FIRST:-}"
QUESTION_FIRST="${QUESTION_FIRST:-}"
PROTECT_QUESTION="${PROTECT_QUESTION:-}"
PREFILL_CHUNK="${PREFILL_CHUNK:-}"
NORMALIZE_SCORES="${NORMALIZE_SCORES:-}"
FULL="${FULL:-1}"
DATA_FILE="${DATA_FILE:-}"
CLOSED_BOOK="${CLOSED_BOOK:-}"
SWEEP_SCRIPT="${SWEEP_SCRIPT:-run_sweep.sh}"
TASK="${TASK:-}"
MAX_NEW="${MAX_NEW:-}"
MAX_FAILS="${MAX_FAILS:-5}"                    # sweep exits without finishing, in a row, before giving up
FAIL_LIMIT="${FAIL_LIMIT:-3600}"               # seconds of SSH or gcloud errors before giving up
export PROJECT ZONE VM
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SWEEP_ENV="MODEL=$MODEL MAX_LEN=$MAX_LEN MODE=$MODE RATIOS=\"$RATIOS\" BUDGETS=\"$BUDGETS\" POLICY=$POLICY FULL=$FULL LIMIT=$LIMIT LOAD_IN_4BIT=$LOAD_IN_4BIT ONLY_UNTRUNCATED=$ONLY_UNTRUNCATED SHUFFLE=$SHUFFLE EXPECT=$EXPECT DATA_FILE=$DATA_FILE CLOSED_BOOK=$CLOSED_BOOK KEEP_FIRST=$KEEP_FIRST QUESTION_FIRST=$QUESTION_FIRST PROTECT_QUESTION=$PROTECT_QUESTION PREFILL_CHUNK=$PREFILL_CHUNK NORMALIZE_SCORES=$NORMALIZE_SCORES"
if [ "$SWEEP_SCRIPT" != run_sweep.sh ]; then SWEEP_ENV+=" TASK=$TASK MAX_NEW=$MAX_NEW"; fi
AUTOSTOP="tmux has-session -t autostop 2>/dev/null || tmux new -d -s autostop 'bash ~/scissorhands-kv/deploy/vm_autostop.sh'"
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

  T=$(remote "if [ ! -x ~/scissorhands-kv/deploy/$SWEEP_SCRIPT ]; then echo STATE=NOREPO; elif tmux has-session -t sweep 2>/dev/null; then echo STATE=RUNNING; elif cd ~/scissorhands-kv && $SWEEP_ENV ./deploy/$SWEEP_SCRIPT --check >/dev/null 2>&1; then echo STATE=DONE; else echo STATE=IDLE; fi" | tr -d '\r' | sed -n 's/^STATE=//p')
  case "$T" in
    DONE) log "sweep finished"; break ;;
    NOREPO) log "~/scissorhands-kv/deploy/$SWEEP_SCRIPT isn't on the VM: run gcp_push_and_setup.sh first"; result=1; break ;;
    RUNNING)
      failing_since=""
      # A reclaim kills this session, so it is re-created here whenever it's missing.
      remote "$AUTOSTOP"
      log "running:$(remote 'cd ~/scissorhands-kv/results && wc -l *.jsonl | tr -s " " | tr "\n" ";"' | tr -d '\r')"
      sleep 300 ;;
    IDLE)
      failing_since=""
      if [ "$fails" -ge "$MAX_FAILS" ]; then log "sweep exited $fails times in a row without finishing: giving up"; result=1; break; fi
      fails=$((fails+1)); log "starting sweep (try $fails of $MAX_FAILS since the last reclaim)"
      remote "$AUTOSTOP; cd ~/scissorhands-kv && tmux new -d -s sweep '$SWEEP_ENV ./deploy/$SWEEP_SCRIPT'"
      sleep 60 ;;
    *) failure "SSH failed: $(last_error)" ;;
  esac
done

if ! "$ROOT/deploy/gcp_fetch_and_stop.sh"; then
  log "RESULTS NOT COPIED"
  result=1
fi
exit "$result"
