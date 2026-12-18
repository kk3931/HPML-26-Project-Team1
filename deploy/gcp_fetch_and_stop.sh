#!/usr/bin/env bash
# Copy the sweep results (~/hpml/sweep_results, with combined.csv/.md and the logs) back into this repo's
# sweep_results/, then stop (or delete) the VM so it stops billing.
#   PROJECT=my-proj ZONE=us-central1-a VM=hpml-a100x1-spot ./deploy/gcp_fetch_and_stop.sh [--delete]
set -euo pipefail
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"
VM="${VM:-hpml-a100x1-spot}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
scp_ok=1
gcloud compute scp --recurse "$VM":hpml/sweep_results "$REPO/" --zone="$ZONE" --project="$PROJECT" || scp_ok=0
gcloud compute scp "$VM":hpml/sweep.log "$REPO/sweep_results/" --zone="$ZONE" --project="$PROJECT" 2>/dev/null || true
# Always stop billing, but never delete the VM's disk if the results didn't copy.
if [[ "${1:-}" == "--delete" && "$scp_ok" == 1 ]]; then
  gcloud compute instances delete "$VM" --zone="$ZONE" --project="$PROJECT" --quiet
else
  gcloud compute instances stop "$VM" --zone="$ZONE" --project="$PROJECT"
fi
if [[ "$scp_ok" != 1 ]]; then
  echo "RESULTS NOT COPIED: VM stopped, disk kept. Start it again to retry the copy." >&2
  exit 1
fi
