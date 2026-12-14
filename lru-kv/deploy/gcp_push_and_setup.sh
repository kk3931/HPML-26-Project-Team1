#!/usr/bin/env bash
# Copy the repo to the VM and set it up there.
#   PROJECT=my-proj ZONE=us-central1-a VM=lru-t4 ./deploy/gcp_push_and_setup.sh
set -euo pipefail

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"
VM="${VM:-lru-t4}"

HERE="$(cd "$(dirname "$0")/.." && pwd)"      # this folder, wherever it lives

# Walk up to the repo root, the directory holding pyproject.toml and uv.lock.
REPO="$HERE"
while [[ "$REPO" != "/" && ! -f "$REPO/pyproject.toml" ]]; do
  REPO="$(dirname "$REPO")"
done
[[ -f "$REPO/pyproject.toml" ]] || { echo "no pyproject.toml above $HERE"; exit 1; }

REL="${HERE#"$REPO"/}"                        # e.g. src/lru-kv
echo "repo root: $REPO"
echo "this folder: $REL"

# Renamed to "hpml" so the VM path does not depend on the local folder name.
tar -C "$REPO/.." -czf /tmp/hpml.tgz \
  --exclude='results' --exclude='.venv' --exclude='__pycache__' \
  --exclude='.pytest_cache' --exclude='.git' \
  --transform="s|^$(basename "$REPO")|hpml|" "$(basename "$REPO")"

# VMs with no public IP are reached through the IAP tunnel. Harmless otherwise.
TUNNEL="${TUNNEL:-1}"
tunnel=()
[[ "$TUNNEL" == "1" ]] && tunnel+=(--tunnel-through-iap)

# Plain relative names and no script on stdin: on Windows gcloud uses PuTTY,
# which reads "~" as a literal filename and has its stdin taken by the
# host-key prompt.
gcloud compute scp /tmp/hpml.tgz "$HERE/deploy/vm_setup.sh" "$VM":. \
  --zone="$ZONE" --project="$PROJECT" "${tunnel[@]}"
gcloud compute ssh "$VM" --zone="$ZONE" --project="$PROJECT" "${tunnel[@]}" \
  --command="bash vm_setup.sh '$REL'"