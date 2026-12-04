#!/usr/bin/env bash
# Create a Google Compute Engine VM with one NVIDIA T4 (16 GB) and the Deep Learning VM
# PyTorch image (NVIDIA driver + CUDA + PyTorch preinstalled).
#
#   PROJECT=my-proj ZONE=us-central1-a ./deploy/gcp_create_vm.sh
#
# Prereqs: gcloud auth login; Compute Engine API enabled; GPU quota >= 1 for
#          NVIDIA_T4_GPUS in the region AND GPUS_ALL_REGIONS >= 1 (IAM & Admin > Quotas).
set -euo pipefail

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"                 # T4 zones include us-central1-a/b/f, us-east1-c/d, us-west1-a/b, europe-west4-a/b/c
VM="${VM:-scissorhands-t4}"
MACHINE="${MACHINE:-n1-standard-8}"           # T4 attaches to N1 machines only; 30 GB RAM helps tokenising 1M+ word contexts
DISK_GB="${DISK_GB:-200}"
# Base Deep Learning VM image: NVIDIA 580 driver + CUDA, no framework. PyTorch comes from uv.lock instead.
IMAGE_FAMILY="${IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}"
SPOT="${SPOT:-0}"                             # SPOT=1 for ~60-70% cheaper, preemptible

extra=()
if [[ "$SPOT" == "1" ]]; then
  extra+=(--provisioning-model=SPOT --instance-termination-action=STOP)
fi

gcloud compute instances create "$VM" \
  --project="$PROJECT" --zone="$ZONE" \
  --machine-type="$MACHINE" \
  --accelerator="type=nvidia-tesla-t4,count=1" \
  --maintenance-policy=TERMINATE \
  --image-family="$IMAGE_FAMILY" --image-project=deeplearning-platform-release \
  --boot-disk-size="${DISK_GB}GB" --boot-disk-type=pd-balanced \
  --metadata="install-nvidia-driver=True" \
  --scopes=cloud-platform \
  "${extra[@]}"

echo
echo "VM created. First boot finishes driver setup in ~2-5 min. Then:"
echo "  PROJECT=$PROJECT ZONE=$ZONE VM=$VM ./deploy/gcp_push_and_setup.sh"
