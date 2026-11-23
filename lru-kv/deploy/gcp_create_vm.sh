#!/usr/bin/env bash
# Create a GCE VM with one NVIDIA T4, with a hard stop so it cannot run away.
#
#   PROJECT=my-proj ZONE=us-central1-a ./deploy/gcp_create_vm.sh
#   MAX_HOURS=10 SPOT=0 ...
#
# Defaults: Spot pricing, 100 GB disk, and the VM stops itself after MAX_HOURS
# whatever happens. Stopped VMs cost nothing but the disk (~$10/month at 100 GB),
# so delete the VM when the project is finished.
#
# Needs: gcloud auth login, Compute Engine API on, and GPU quota
#        PREEMPTIBLE_NVIDIA_T4_GPUS >= 1 for Spot, NVIDIA_T4_GPUS >= 1 otherwise,
#        plus GPUS_ALL_REGIONS >= 1.
set -euo pipefail

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"      # T4 zones: us-central1-a/b/f, us-east1-c/d, us-west1-a/b
VM="${VM:-lru-t4}"
MACHINE="${MACHINE:-n1-standard-8}"
ACCEL="${ACCEL:-nvidia-tesla-t4}"    # nvidia-l4 goes with MACHINE=g2-standard-8  # T4 only attaches to N1
DISK_GB="${DISK_GB:-100}"            # the disk bills even while the VM is stopped
IMAGE_FAMILY="${IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}"
SPOT="${SPOT:-1}"
MAX_HOURS="${MAX_HOURS:-6}"          # hard stop, the thing that stops surprise bills
# Many university orgs block public IPs (constraints/compute.vmExternalIpAccess).
# No public IP means SSH goes over IAP and outbound traffic goes through Cloud NAT,
# both set up by deploy/gcp_setup_network.sh.
NO_EXTERNAL_IP="${NO_EXTERNAL_IP:-1}"

extra=(--max-run-duration="${MAX_HOURS}h" --instance-termination-action=STOP)
if [[ "$SPOT" == "1" ]]; then
  extra+=(--provisioning-model=SPOT)
fi
if [[ "$NO_EXTERNAL_IP" == "1" ]]; then
  extra+=(--no-address)
fi
# Run inside a reservation made by queue_run.sh, so a restart is guaranteed capacity.
if [[ -n "${RESERVATION:-}" ]]; then
  extra+=(--reservation-affinity=specific --reservation="$RESERVATION")
fi

# Second safety net, in case the deadline above is ever dropped from the API call:
# arm a shutdown timer at boot.
startup="#!/bin/bash
shutdown -h +$((MAX_HOURS * 60)) 'automatic stop after ${MAX_HOURS}h' || true"

gcloud compute instances create "$VM" \
  --project="$PROJECT" --zone="$ZONE" \
  --machine-type="$MACHINE" \
  --accelerator="type=$ACCEL,count=1" \
  --maintenance-policy=TERMINATE \
  --image-family="$IMAGE_FAMILY" --image-project=deeplearning-platform-release \
  --boot-disk-size="${DISK_GB}GB" --boot-disk-type=pd-balanced \
  --metadata="install-nvidia-driver=True,startup-script=${startup}" \
  --scopes=cloud-platform \
  "${extra[@]}"

cat <<EOF

VM: $VM in $ZONE
  gpu:          $ACCEL on $MACHINE
  spot:         $SPOT
  hard stop:    ${MAX_HOURS}h from boot
  disk:         ${DISK_GB} GB
  external IP:  $([[ "$NO_EXTERNAL_IP" == "1" ]] && echo "none, SSH over IAP" || echo "yes")

Driver setup finishes a few minutes after first boot. Then:
  PROJECT=$PROJECT ZONE=$ZONE VM=$VM ./deploy/gcp_push_and_setup.sh

Stop it yourself the moment you are done:
  gcloud compute instances stop $VM --zone $ZONE
Delete it when the project is over, or the disk keeps billing:
  gcloud compute instances delete $VM --zone $ZONE

If you see ZONE_RESOURCE_POOL_EXHAUSTED, try another zone.
EOF