#!/usr/bin/env bash
# Runs on a small always-on VM. Starts the GPU VM again whenever Spot reclaims it.
#
#   PROJECT=my-proj ZONE=us-central1-a VM=lru-t4 HOURS=12 ./deploy/watchdog_micro.sh
#
# It only starts the instance. The GPU VM's own startup script relaunches the
# sweep, and the sweep resumes, so each restart picks up where it stopped.
# Stops itself after HOURS so a finished sweep isn't restarted forever.
set -uo pipefail

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"
VM="${VM:-lru-t4}"
HOURS="${HOURS:-12}"
EVERY="${EVERY:-120}"          # seconds between checks

deadline=$(( $(date +%s) + HOURS * 3600 ))
starts=0
echo "watching $VM in $ZONE for ${HOURS}h, checking every ${EVERY}s"

while [ "$(date +%s)" -lt "$deadline" ]; do
  status=$(gcloud compute instances describe "$VM" --zone="$ZONE" --project="$PROJECT" \
             --format='value(status)' 2>/dev/null)
  case "$status" in
    RUNNING|STAGING|PROVISIONING)
      : ;;
    TERMINATED|SUSPENDED)
      starts=$((starts+1))
      echo "$(date -u +%H:%M:%S) $VM is $status, starting (restart #$starts)"
      gcloud compute instances start "$VM" --zone="$ZONE" --project="$PROJECT" \
        || echo "  start failed, will retry"
      sleep 180 ;;          # let it boot before checking again
    "")
      echo "$(date -u +%H:%M:%S) could not read status, retrying" ;;
    *)
      echo "$(date -u +%H:%M:%S) status $status" ;;
  esac
  sleep "$EVERY"
done

echo "deadline reached after $starts restarts; not watching any more"
