#!/usr/bin/env bash
# Create the GPU VM for the combined sweep (orchestrate.py): A100s by default, Spot by default.
#
#   ./deploy/gcp_create_vm.sh                         # 1 x A100 40GB, Spot, us-central1-a
#   GPUS=8 ./deploy/gcp_create_vm.sh                  # 8 x A100 40GB
#   GPU_TYPE=a100-80gb GPUS=2 ./deploy/gcp_create_vm.sh
#   GPU_TYPE=l4 ./deploy/gcp_create_vm.sh             # 1 x L4 24GB (Ada: flash-attn 2 and bf16 work)
#   DRY_RUN=1 ./deploy/gcp_create_vm.sh               # print the gcloud command only
#
# The GPUs come with the machine type (A2 / G2), so there is no --accelerator flag. T4 and V100 can't
# run VaSE (flash-attn 2 and bf16 need Ampere or newer), so they aren't offered here.
#
# Quota needed (IAM & Admin > Quotas), in the VM's region unless marked global:
#   Spot:      PREEMPTIBLE_NVIDIA_A100_GPUS (or _A100_80GB_ / _L4_) >= GPUS
#   on-demand: NVIDIA_A100_GPUS (or _A100_80GB_ / _L4_) >= GPUS
#   global:    GPUS_ALL_REGIONS >= GPUS, CPUS_ALL_REGIONS >= the machine's vCPUs (12 per A100, 8 for g2-standard-8)
set -euo pipefail

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"     # A100 zones include us-central1-a/b/c/f, us-east1-b, us-west1-b, europe-west4-a/b
GPU_TYPE="${GPU_TYPE:-a100}"      # a100 (40 GB) | a100-80gb | l4
GPUS="${GPUS:-1}"
SPOT="${SPOT:-1}"                 # SPOT=0 for on-demand (about 3x the price, never reclaimed)
DISK_GB="${DISK_GB:-300}"         # models, datasets, the uv env and results
# Base Deep Learning VM image: NVIDIA driver + CUDA toolkit (nvcc, for building flash-attn), no framework.
IMAGE_FAMILY="${IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}"

case "$GPU_TYPE:$GPUS" in
  a100:1|a100:2|a100:4|a100:8|a100:16) MACHINE="a2-highgpu-${GPUS}g"; [ "$GPUS" = 16 ] && MACHINE=a2-megagpu-16g ;;
  a100-80gb:1|a100-80gb:2|a100-80gb:4|a100-80gb:8) MACHINE="a2-ultragpu-${GPUS}g" ;;
  l4:1|l4:2|l4:4|l4:8)
    case "$GPUS" in 1) MACHINE=g2-standard-8 ;; 2) MACHINE=g2-standard-24 ;; 4) MACHINE=g2-standard-48 ;; 8) MACHINE=g2-standard-96 ;; esac ;;
  *) echo "unsupported GPU_TYPE=$GPU_TYPE GPUS=$GPUS (a100: 1,2,4,8,16; a100-80gb: 1,2,4,8; l4: 1,2,4,8)" >&2; exit 2 ;;
esac
SUFFIX=""; [ "$SPOT" = 1 ] && SUFFIX="-spot"   # (an "if" result, not a failing $(...), under set -e)
VM="${VM:-hpml-${GPU_TYPE}x${GPUS}${SUFFIX}}"

extra=()
if [[ "$SPOT" == "1" ]]; then
  # STOP, not DELETE: a reclaimed VM keeps its disk (env, models, results), and gcp_watchdog.sh restarts it.
  extra+=(--provisioning-model=SPOT --instance-termination-action=STOP)
fi

cmd=(gcloud compute instances create "$VM"
  --project="$PROJECT" --zone="$ZONE"
  --machine-type="$MACHINE"
  --maintenance-policy=TERMINATE
  --image-family="$IMAGE_FAMILY" --image-project=deeplearning-platform-release
  --boot-disk-size="${DISK_GB}GB" --boot-disk-type=pd-balanced
  --metadata="install-nvidia-driver=True"
  --scopes=cloud-platform
  "${extra[@]}")

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${cmd[@]}"; echo
  exit 0
fi
"${cmd[@]}"

echo
echo "VM $VM created ($MACHINE, $GPUS x $GPU_TYPE${SUFFIX:+, Spot}). It bills until stopped or deleted."
echo "First boot finishes the driver install in ~2-5 min. Then:"
echo "  PROJECT=$PROJECT ZONE=$ZONE VM=$VM ./deploy/gcp_push_and_setup.sh"
