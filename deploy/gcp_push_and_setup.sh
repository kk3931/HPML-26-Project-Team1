#!/usr/bin/env bash
# Copy this repo to the VM and set it up there (deploy/vm_setup.sh): uv env with flash-attn, the
# models and datasets of the sweep config, and checks of the GPU, flash-attn and Zeus.
#   PROJECT=my-proj ZONE=us-central1-a VM=hpml-a100x1-spot ./deploy/gcp_push_and_setup.sh
# CONFIG (default configs/qwen3_0.6b.toml) is the sweep config whose models and data are downloaded.
# Rerun it after changing the code: it replaces the code and keeps the VM's results and env.
set -euo pipefail
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"
VM="${VM:-hpml-a100x1-spot}"
CONFIG="${CONFIG:-configs/qwen3_0.6b.toml}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TGZ="$(mktemp -d)/hpml.tgz"

# The top folder is renamed to "hpml" so the VM path doesn't depend on the local folder name.
# Results, environments and caches stay behind (the VM has its own).
tar -C "$REPO/.." -czf "$TGZ" \
  --exclude='sweep_results' --exclude='results' --exclude='logs*' --exclude='.venv' --exclude='__pycache__' \
  --exclude='.pytest_cache' --exclude='*.pyc' \
  --transform="s|^$(basename "$REPO")|hpml|" "$(basename "$REPO")"
# Explicit relative names, and no script on stdin: on Windows, gcloud uses PuTTY, which
# takes "~" as a literal file name and has its stdin replaced by gcloud's host-key "y".
gcloud compute scp "$TGZ" "$REPO/deploy/vm_setup.sh" "$VM":. --zone="$ZONE" --project="$PROJECT"
gcloud compute ssh "$VM" --zone="$ZONE" --project="$PROJECT" --command="CONFIG=$CONFIG bash vm_setup.sh"
rm -f "$TGZ"
