#!/usr/bin/env bash
# Runs on YOUR computer. Grabs a GPU wherever one is free, holds it with a
# reservation, runs a job on it, copies the results back, and stops the VM.
#
#   ./deploy/queue_run.sh                       smoke test (5 planted prompts, full + lru r5)
#   JOB='DATA_FILE=data/planted_v1.jsonl KEEP_FIRST=4 CLOSED_BOOK=1 POLICIES="lru recent random" RATIOS="2 3 5 20" ./deploy/run_sweep.sh' \
#     VM_HOURS=11 ./deploy/queue_run.sh         the full sweep, reusing the held GPU
#
# How it gets a GPU: each pass tries every T4 zone in US/Canada/Europe, then
# every L4 zone. In each zone it first creates a RESERVATION (one GPU held for
# you), and only then the VM inside it. A reservation is capacity Google cannot
# give away, so once one exists, later runs start in that zone without waiting.
#
# Cost guards, none of which need this script to stay alive:
#   - The reservation deletes itself HOLD_HOURS after it is made (default 14h).
#     It bills like a running VM the whole time, used or not:
#     ~$0.73/h for T4 (n1-standard-8), ~$0.85/h for L4 (g2-standard-8).
#     Delete it early with the command printed at the end.
#   - Google stops the VM VM_HOURS after it boots (max-run-duration).
#   - vm_autostop.sh on the VM stops it 30 min after the job's tmux session ends.
#   - This script stops the VM as soon as the results are copied back.
# It gives up after WAIT_HOURS without reserving anything.
#
# Your computer must stay awake while it waits. Ctrl-C is safe at any point.
set -uo pipefail
cd "$(dirname "$0")/.."

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
WAIT_HOURS="${WAIT_HOURS:-12}"    # stop searching after this long
EVERY="${EVERY:-60}"              # pause between full passes over all zones
VM_HOURS="${VM_HOURS:-2}"         # hard cap on VM run time once it starts
HOLD_HOURS="${HOLD_HOURS:-14}"    # reservation lifetime: smoke test + full sweep + slack
GPUS="${GPUS:-t4 l4}"             # order to try; GPUS=t4 to never use an L4
REGIONS_RE="${REGIONS_RE:-^(us-|northamerica-|europe-)}"
RES="${RES:-lru-hold}"            # reservation name
PARALLEL="${PARALLEL:-8}"         # zones asked at once
CLEANUP="${CLEANUP:-1}"           # 1 = delete VM + reservation once results are copied back
RESERVE="${RESERVE:-1}"           # 0 = create the VM directly, no reservation: once the VM stops
                                  #     nothing holds the GPU or bills for it, laptop awake or not
JOB="${JOB:-LIMIT=5 DATA_FILE=data/planted_v1.jsonl KEEP_FIRST=4 POLICIES=lru RATIOS=5 ./deploy/run_sweep.sh}"
TUNNEL="${TUNNEL:-1}"

stamp() { date +%H:%M:%S; }
gpu_spec() {   # gpu_spec t4|l4 -> "accelerator machine"
  case "$1" in
    t4) echo "nvidia-tesla-t4 n1-standard-8" ;;
    l4) echo "nvidia-l4 g2-standard-8" ;;
  esac
}
zones_for() {  # zones offering this accelerator: us-central1, other US, Canada, Europe
  gcloud compute accelerator-types list --filter="name=$1" --format="value(zone)" 2>/dev/null \
    | grep -E "$REGIONS_RE" \
    | awk '{k = /^us-central1/ ? 0 : /^us-/ ? 1 : /^northamerica/ ? 2 : 3; print k, $0}' \
    | sort | cut -d' ' -f2
}
capacity_err() { grep -qiE "enough resources|RESOURCE_POOL_EXHAUSTED|STOCKOUT|does not have enough|currently unavailable" <<<"$1"; }

echo "$(stamp) job: $JOB"
echo "$(stamp) GPUs: $GPUS | VM cap ${VM_HOURS}h | reservation lives ${HOLD_HOURS}h | search up to ${WAIT_HOURS}h"

# ---- 1. find or make a reservation
ZONE="" GPU=""
existing=""
[[ "$RESERVE" == "1" ]] && existing=$(gcloud compute reservations list --filter="name=$RES" --format="value(zone.basename())" 2>/dev/null | head -1)
# No reservation: a stopped run VM left from before is tried first, since
# starting it keeps its disk and needs no new VM.
if [[ "$RESERVE" != "1" ]]; then
  for gpu in $GPUS; do
    while read -r name zone; do
      [[ -z "$name" ]] && continue
      if gcloud compute instances start "$name" --zone="$zone" --project="$PROJECT" >/dev/null 2>&1; then
        ZONE="$zone" GPU="$gpu"
        echo "$(stamp) restarted the stopped VM $name in $zone"
        break 2
      fi
      echo "$(stamp) $name in $zone could not start (no T4 free there now); searching instead"
    done < <(gcloud compute instances list --filter="name~^lru-$gpu- AND status=TERMINATED" \
               --format="value(name,zone.basename())" 2>/dev/null | tr -d '\r')   # gcloud on Windows ends lines with \r
  done
fi
if [[ -n "$existing" ]]; then
  ZONE="$existing"
  acc=$(gcloud compute reservations describe "$RES" --zone="$ZONE" \
          --format="value(specificReservation.instanceProperties.guestAccelerators[0].acceleratorType)")
  [[ "$acc" == *l4* ]] && GPU=l4 || GPU=t4
  echo "$(stamp) reusing reservation $RES in $ZONE ($GPU)"
else
  deadline=$(( $(date +%s) + WAIT_HOURS * 3600 ))
  pass=0
  while [[ -z "$ZONE" ]]; do
    (( $(date +%s) > deadline )) && { echo "$(stamp) nothing free after ${WAIT_HOURS}h, giving up. Nothing reserved."; exit 1; }
    pass=$((pass+1))
    for gpu in $GPUS; do
      read -r acc machine <<<"$(gpu_spec "$gpu")"
      zones=$(zones_for "$acc")
      echo "$(stamp) pass $pass: trying $gpu in $(wc -w <<<"$zones") zones, $PARALLEL at a time"
      # A refused request can take minutes to come back, so ask several zones at
      # once. GPU quota caps how many can win; any extra winner is deleted.
      zarr=($zones)
      for ((i = 0; i < ${#zarr[@]}; i += PARALLEL)); do
        batch=("${zarr[@]:i:PARALLEL}")
        tmp=$(mktemp -d)
        for z in "${batch[@]}"; do
          if [[ "$RESERVE" == "1" ]]; then
            ( gcloud beta compute reservations create "$RES" --zone="$z" --project="$PROJECT" \
                --vm-count=1 --machine-type="$machine" --accelerator="count=1,type=$acc" \
                --require-specific-reservation --delete-after-duration="${HOLD_HOURS}h" \
                >"$tmp/$z.out" 2>&1; echo $? >"$tmp/$z.rc" ) &
          else
            ( PROJECT="$PROJECT" ZONE="$z" VM="lru-$gpu-$z" MACHINE="$machine" ACCEL="$acc" SPOT=0 \
                MAX_HOURS="$VM_HOURS" RESERVATION="" ./deploy/gcp_create_vm.sh \
                >"$tmp/$z.out" 2>&1; echo $? >"$tmp/$z.rc" ) &
          fi
        done
        wait
        won=""
        for z in "${batch[@]}"; do
          if [[ "$(cat "$tmp/$z.rc" 2>/dev/null)" == "0" ]]; then
            if [[ -z "$won" ]]; then
              won="$z"
            else
              echo; echo "$(stamp) extra win in $z, deleting it"
              if [[ "$RESERVE" == "1" ]]; then
                gcloud compute reservations delete "$RES" --zone="$z" --project="$PROJECT" --quiet >/dev/null 2>&1
              else
                gcloud compute instances delete "lru-$gpu-$z" --zone="$z" --project="$PROJECT" --quiet >/dev/null 2>&1
              fi
            fi
          elif capacity_err "$(cat "$tmp/$z.out")"; then
            printf '.'
          else
            echo; echo "$(stamp) $z: $(grep -iE 'error|denied|quota|invalid' "$tmp/$z.out" | head -1)"
          fi
        done
        rm -rf "$tmp"
        if [[ -n "$won" ]]; then
          ZONE="$won" GPU="$gpu"
          if [[ "$RESERVE" == "1" ]]; then
            echo; echo "$(stamp) RESERVED one $gpu in $won, held for ${HOLD_HOURS}h"
          else
            echo; echo "$(stamp) CREATED VM lru-$gpu-$won (no reservation; it stops itself when done)"
          fi
          break 2
        fi
      done
      echo
    done
    [[ -z "$ZONE" ]] && sleep "$EVERY"
  done
fi

read -r ACC MACHINE <<<"$(gpu_spec "$GPU")"
REGION="${ZONE%-*}"
VM="lru-$GPU-$ZONE"
g=(--zone="$ZONE" --project="$PROJECT")
ssh_flags=("${g[@]}")
[[ "$TUNNEL" == "1" ]] && ssh_flags+=(--tunnel-through-iap)
vm_ssh() { gcloud compute ssh "$VM" "${ssh_flags[@]}" --command="$1"; }
status() { gcloud compute instances describe "$VM" "${g[@]}" --format='value(status)' 2>/dev/null; }

# ---- 2. network: no public IP, so the region needs Cloud NAT for downloads
if ! gcloud compute routers nats describe nat-config --router=nat-router --region="$REGION" --project="$PROJECT" &>/dev/null; then
  echo "$(stamp) setting up Cloud NAT in $REGION"
  PROJECT="$PROJECT" REGION="$REGION" ./deploy/gcp_setup_network.sh >/dev/null || { echo "network setup failed"; exit 1; }
fi

# ---- 3. start the VM inside the reservation
if [[ -n "$(status)" ]]; then
  # a VM still shutting down from a previous run refuses to start
  while [[ "$(status)" == STOPPING || "$(status)" == SUSPENDING ]]; do
    echo "$(stamp) $VM is still stopping, waiting"; sleep 20
  done
  gcloud compute instances set-scheduling "$VM" "${g[@]}" \
    --max-run-duration="${VM_HOURS}h" --instance-termination-action=STOP >/dev/null 2>&1 || true
  # the boot script arms its own shutdown timer; it was written with the hours
  # the VM was created with, so rewrite it or an old short cap kills the run
  gcloud compute instances add-metadata "$VM" "${g[@]}" --metadata=startup-script="#!/bin/bash
shutdown -h +$((VM_HOURS * 60)) 'automatic stop after ${VM_HOURS}h' || true" >/dev/null \
    || { echo "could not update the boot shutdown timer"; exit 1; }
  echo "$(stamp) starting $VM"
  gcloud compute instances start "$VM" "${g[@]}" >/dev/null || { echo "start failed"; exit 1; }
else
  echo "$(stamp) creating $VM ($MACHINE + $ACC)"
  PROJECT="$PROJECT" ZONE="$ZONE" VM="$VM" MACHINE="$MACHINE" ACCEL="$ACC" SPOT=0 \
    MAX_HOURS="$VM_HOURS" RESERVATION="$RES" ./deploy/gcp_create_vm.sh >/dev/null \
    || { echo "$(stamp) VM create failed; the reservation is kept (auto-deletes in ${HOLD_HOURS}h)"; exit 1; }
fi
echo "$(stamp) $VM is $(status) (cap ${VM_HOURS}h)"

COPIED=0
cleanup() {
  if [[ "$COPIED" == "1" && "$CLEANUP" == "1" ]]; then
    # results are safe on this computer: release everything that bills
    echo "$(stamp) results copied; deleting $VM and its disk, and reservation $RES"
    gcloud compute instances delete "$VM" "${g[@]}" --quiet >/dev/null 2>&1 \
      && echo "$(stamp) VM deleted" || echo "$(stamp) VM delete FAILED, delete it by hand: gcloud compute instances delete $VM --zone $ZONE"
    if [[ "$RESERVE" == "1" ]]; then
      gcloud compute reservations delete "$RES" "${g[@]}" --quiet >/dev/null 2>&1 \
        && echo "$(stamp) reservation deleted, nothing left billing" \
        || echo "$(stamp) reservation delete FAILED: gcloud compute reservations delete $RES --zone $ZONE --quiet"
    fi
    return
  fi
  echo "$(stamp) stopping $VM"
  gcloud compute instances stop "$VM" "${g[@]}" --async >/dev/null 2>&1 || true
  echo
  echo "Results were NOT copied back, so the VM (stopped, holding them) is kept."
  if [[ "$RESERVE" == "1" ]]; then
    echo "The reservation $RES in $ZONE bills until it expires ($(date -d "+${HOLD_HOURS} hours" +%H:%M 2>/dev/null || echo "${HOLD_HOURS}h after it was made"))."
  else
    echo "No reservation: a stopped VM only bills for its disk (cents a day)."
  fi
  echo "Copy the results and release everything with:"
  echo "  CLEANUP=1 ./deploy/fetch_results.sh"
}
trap cleanup EXIT

# ---- 4. wait for SSH and the GPU driver (first boot installs it, a few minutes)
echo "$(stamp) waiting for SSH and the NVIDIA driver"
for i in $(seq 60); do
  vm_ssh "nvidia-smi -L" 2>/dev/null | grep -q GPU && break
  (( i == 60 )) && { echo "$(stamp) GPU never showed up"; exit 1; }
  sleep 15
done

# ---- 5. save results already on this VM (setup wipes ~/hpml)
if vm_ssh "ls ~/hpml/lru-kv/results/*.jsonl" >/dev/null 2>&1; then
  backup="results_vm_backup/$VM-$(date +%Y%m%d_%H%M%S)"
  echo "$(stamp) backing up old VM results to $backup"
  mkdir -p "$backup"
  vm_ssh "tar -C ~/hpml/lru-kv -czf ~/old_results.tgz results" \
    && gcloud compute scp "$VM":old_results.tgz "$backup/" "${ssh_flags[@]}" \
    && tar -xzf "$backup/old_results.tgz" -C "$backup" \
    || { echo "$(stamp) backup failed, stopping so nothing is lost"; exit 1; }
  # A new job starts empty: old files with the same names would make it skip
  # everything as "already done". RESUME=1 keeps them, to continue the same job.
  if [[ "${RESUME:-}" != "1" ]]; then
    vm_ssh "mkdir -p ~/old_results && mv ~/hpml/lru-kv/results ~/old_results/\$(date +%Y%m%d_%H%M%S) &&
            { [ ! -d ~/results_keep ] || mv ~/results_keep ~/old_results/keep_\$(date +%Y%m%d_%H%M%S); }" \
      && echo "$(stamp) old VM results moved aside (backed up above); RESUME=1 would have kept them"
  fi
fi

# ---- 6. push code and set up
echo "$(stamp) pushing code and setting up"
# The IAP tunnel sometimes drops mid-session; setup is safe to repeat, so retry.
for attempt in 1 2 3; do
  PROJECT="$PROJECT" ZONE="$ZONE" VM="$VM" TUNNEL="$TUNNEL" ./deploy/gcp_push_and_setup.sh && break
  (( attempt == 3 )) && { echo "$(stamp) setup failed 3 times"; exit 1; }
  echo "$(stamp) setup attempt $attempt failed, retrying in 20s"; sleep 20
done

# ---- 7. run the job in tmux, with the idle auto-stop as a backup
echo "$(stamp) starting job in tmux session 'sweep' on $VM"
vm_ssh "cd ~/hpml/lru-kv && export PATH=\$HOME/.local/bin:\$PATH && mkdir -p results && rm -f results/SWEEP_DONE &&
  (tmux has-session -t autostop 2>/dev/null || tmux new -d -s autostop 'bash deploy/vm_autostop.sh') &&
  tmux new -d -s sweep 'export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; $JOB 2>&1 | tee -a results/sweep.log'"

# Every check must get an explicit answer from the VM. A dropped SSH connection
# (the IAP tunnel does this) means "unknown, ask again", never "the job died".
echo "$(stamp) running. Progress every 60s:"
misses=0
while true; do
  sleep 60
  # an expired gcloud login makes every check fail quietly: say so loudly
  if ! gcloud auth print-access-token >/dev/null 2>&1; then
    misses=$((misses+1))
    echo "$(stamp) !!! gcloud LOGIN EXPIRED: the run continues on the VM, but nothing can be"
    echo "$(stamp) !!! checked or copied. Run 'gcloud auth login' in another terminal (check $misses)"
    continue
  fi
  s=$(status)   # empty = the API call failed, which says nothing about the VM
  [[ -n "$s" && "$s" != "RUNNING" ]] && { echo "$(stamp) VM is $s (cap or auto-stop)"; break; }
  state=$(vm_ssh "cd ~/hpml/lru-kv/results;
    if [ -f SWEEP_DONE ]; then echo STATE=DONE; elif tmux has-session -t sweep 2>/dev/null; then echo STATE=RUNNING; else echo STATE=GONE; fi;
    for f in *.jsonl; do echo \"  \$f \$(wc -l < \$f)\"; done | tail -n 2" 2>/dev/null)
  case "$state" in
    *STATE=DONE*)    echo "$(stamp) job finished"; break ;;
    *STATE=GONE*)    echo "$(stamp) job exited before finishing, see results/sweep.log"; break ;;
    *STATE=RUNNING*) grep -v STATE= <<<"$state" | sed "s/^/$(stamp) /" ;;
    *)               echo "$(stamp) (no answer from VM this time, will ask again)" ;;
  esac
done

# ---- 8. copy results back
if [[ "$(status)" == "RUNNING" ]]; then
  out="results_vm/$GPU-$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$out"
  vm_ssh "tar -C ~/hpml/lru-kv -czf ~/results.tgz results" \
    && gcloud compute scp "$VM":results.tgz "$out/" "${ssh_flags[@]}" \
    && tar -xzf "$out/results.tgz" -C "$out" \
    && echo "$(stamp) results in lru-kv/$out/results" \
    && ls "$out"/results/*.jsonl >/dev/null 2>&1 \
    && COPIED=1
  uv run python summarize.py "$out"/results/*.jsonl || true
fi
