#!/usr/bin/env bash
# Copy this repo to the VM and install Python deps there.
#   PROJECT=my-proj ZONE=us-central1-a VM=scissorhands-t4 ./deploy/gcp_push_and_setup.sh
set -euo pipefail
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"
VM="${VM:-scissorhands-t4}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

tar -C "$ROOT/.." -czf /tmp/scissorhands-kv.tgz --exclude='results' --exclude='logs' --exclude='.venv' --exclude='__pycache__' "$(basename "$ROOT")"
# Explicit relative names, and no script on stdin: on Windows, gcloud uses PuTTY, which
# takes "~" as a literal file name and has its stdin replaced by gcloud's host-key "y".
gcloud compute scp /tmp/scissorhands-kv.tgz "$ROOT/deploy/vm_setup.sh" "$VM":. --zone="$ZONE" --project="$PROJECT"
gcloud compute ssh "$VM" --zone="$ZONE" --project="$PROJECT" --command='bash vm_setup.sh'
