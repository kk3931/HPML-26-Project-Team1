#!/usr/bin/env bash
# Copy this repo to the VM and install Python deps there.
#   PROJECT=my-proj ZONE=us-central1-a VM=scissorhands-t4 ./deploy/gcp_push_and_setup.sh
set -euo pipefail
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"
VM="${VM:-scissorhands-t4}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# The uv project (pyproject.toml, uv.lock) and .git live in the outer repo, one level up.
REPO="$(cd "$ROOT/.." && pwd)"

# The top folder is renamed to "hpml" so the VM path doesn't depend on the local folder name.
tar -C "$REPO/.." -czf /tmp/hpml.tgz --exclude='results' --exclude='logs*' --exclude='.venv' --exclude='__pycache__' --exclude='.pytest_cache' \
  --transform="s|^$(basename "$REPO")|hpml|" "$(basename "$REPO")"
# Explicit relative names, and no script on stdin: on Windows, gcloud uses PuTTY, which
# takes "~" as a literal file name and has its stdin replaced by gcloud's host-key "y".
gcloud compute scp /tmp/hpml.tgz "$ROOT/deploy/vm_setup.sh" "$VM":. --zone="$ZONE" --project="$PROJECT"
gcloud compute ssh "$VM" --zone="$ZONE" --project="$PROJECT" --command='bash vm_setup.sh'
