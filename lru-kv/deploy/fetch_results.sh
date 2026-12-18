#!/usr/bin/env bash
# Runs on YOUR computer. Copies results back from a run VM, starting it first
# if it already stopped itself, then stops it again. Use it when queue_run.sh
# could not copy the results (computer asleep, terminal closed).
#
#   ./deploy/fetch_results.sh                    finds the lru-* VM
#   VM=lru-t4-europe-west4-c ZONE=europe-west4-c ./deploy/fetch_results.sh
set -uo pipefail
cd "$(dirname "$0")/.."

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
TUNNEL="${TUNNEL:-1}"
if [[ -z "${VM:-}" || -z "${ZONE:-}" ]]; then
  read -r VM ZONE <<<"$(gcloud compute instances list --filter="name~^lru-" \
    --format="value(name,zone.basename())" --sort-by=~creationTimestamp | head -1)"
fi
[[ -z "$VM" ]] && { echo "no lru-* VM found"; exit 1; }
g=(--zone="$ZONE" --project="$PROJECT")
ssh_flags=("${g[@]}")
[[ "$TUNNEL" == "1" ]] && ssh_flags+=(--tunnel-through-iap)
vm_ssh() { gcloud compute ssh "$VM" "${ssh_flags[@]}" --command="$1"; }
status() { gcloud compute instances describe "$VM" "${g[@]}" --format='value(status)' 2>/dev/null; }

echo "$VM in $ZONE is $(status)"
started=0
if [[ "$(status)" != "RUNNING" ]]; then
  while [[ "$(status)" == STOPPING ]]; do sleep 10; done
  echo "starting it to read the disk (stops again afterwards)"
  gcloud compute instances start "$VM" "${g[@]}" >/dev/null || {
    echo "start failed (no GPU free?). The results are safe on the VM's disk; retry later."; exit 1; }
  started=1
fi
trap 'echo "stopping $VM"; gcloud compute instances stop "$VM" "${g[@]}" --async >/dev/null 2>&1' EXIT

for i in $(seq 40); do vm_ssh "true" 2>/dev/null && break; sleep 10; done
# don't stop a VM whose sweep is still going
if vm_ssh "tmux has-session -t sweep 2>/dev/null" 2>/dev/null; then
  echo "the sweep is still running; copying what is done so far and leaving the VM on"
  trap - EXIT
fi
gpu=$(sed -E 's/^lru-([a-z0-9]+)-.*/\1/' <<<"$VM")
out="results_vm/$gpu-$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
vm_ssh "tar -C ~/hpml/lru-kv -czf ~/results.tgz results" \
  && gcloud compute scp "$VM":results.tgz "$out/" "${ssh_flags[@]}" \
  && tar -xzf "$out/results.tgz" -C "$out" \
  && echo "results in lru-kv/$out/results" \
  && uv run python summarize.py "$out"/results/*.jsonl \
  && if [[ "${CLEANUP:-0}" == "1" ]] && ! vm_ssh "tmux has-session -t sweep 2>/dev/null" 2>/dev/null; then
       trap - EXIT
       echo "deleting $VM and its disk, and any lru-hold reservation in $ZONE"
       gcloud compute instances delete "$VM" "${g[@]}" --quiet
       gcloud compute reservations delete "${RES:-lru-hold}" "${g[@]}" --quiet 2>/dev/null || true
     fi
