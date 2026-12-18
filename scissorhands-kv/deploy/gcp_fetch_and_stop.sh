#!/usr/bin/env bash
# Pull results back and stop (or delete) the VM so it stops billing.
#   PROJECT=my-proj ZONE=us-central1-a VM=scissorhands-t4 ./deploy/gcp_fetch_and_stop.sh [--delete]
set -euo pipefail
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"
VM="${VM:-scissorhands-t4}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/results"
scp_ok=1
gcloud compute scp --recurse "$VM":scissorhands-kv/results "$ROOT/" --zone="$ZONE" --project="$PROJECT" || scp_ok=0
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
