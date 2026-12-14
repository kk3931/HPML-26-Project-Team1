#!/usr/bin/env bash
# One-time network setup for projects where org policy blocks external IPs
# (constraints/compute.vmExternalIpAccess).
#
#   PROJECT=my-proj REGION=us-central1 ./deploy/gcp_setup_network.sh
#
# Without a public IP the VM needs two things:
#   1. a way in   -> IAP TCP forwarding, which tunnels SSH from Google's range
#   2. a way out  -> Cloud NAT, so pip and HuggingFace downloads still work
#      (Private Google Access is not enough; it only covers Google APIs)
#
# Safe to re-run: each step is skipped if it already exists.
# Cloud NAT costs about $0.04/hour plus a few cents per GB.
set -euo pipefail

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${REGION:-us-central1}"
NETWORK="${NETWORK:-default}"

echo "=== firewall: let IAP reach port 22 ==="
if gcloud compute firewall-rules describe allow-iap-ssh --project="$PROJECT" &>/dev/null; then
  echo "allow-iap-ssh already exists"
else
  # 35.235.240.0/20 is Google's IAP forwarding range, not the public internet.
  gcloud compute firewall-rules create allow-iap-ssh \
    --project="$PROJECT" --network="$NETWORK" \
    --allow=tcp:22 --source-ranges=35.235.240.0/20 \
    --description="SSH via IAP tunnel"
fi

echo
echo "=== cloud router ==="
if gcloud compute routers describe nat-router --region="$REGION" --project="$PROJECT" &>/dev/null; then
  echo "nat-router already exists"
else
  gcloud compute routers create nat-router \
    --project="$PROJECT" --network="$NETWORK" --region="$REGION"
fi

echo
echo "=== cloud NAT: outbound internet for VMs with no public IP ==="
if gcloud compute routers nats describe nat-config --router=nat-router \
     --region="$REGION" --project="$PROJECT" &>/dev/null; then
  echo "nat-config already exists"
else
  gcloud compute routers nats create nat-config \
    --project="$PROJECT" --router=nat-router --region="$REGION" \
    --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges
fi

echo
echo "Done. Now create the VM:"
echo "  PROJECT=$PROJECT ZONE=${REGION}-a ./deploy/gcp_create_vm.sh"
echo
echo "Delete NAT when the project is over, it bills hourly:"
echo "  gcloud compute routers nats delete nat-config --router=nat-router --region=$REGION"
echo "  gcloud compute routers delete nat-router --region=$REGION"