#!/bin/bash
# Goes in the GPU VM's startup-script metadata, so it runs on every boot,
# including after a Spot reclaim. Arms the shutdown deadline, then relaunches
# the sweep unless it already finished. The sweep resumes, so a restart only
# repeats the question that was in flight.
#
# Install it with:
#   gcloud compute instances add-metadata lru-t4 --zone us-central1-a \
#     --metadata-from-file startup-script=deploy/t4_startup.sh
#
# Edit USER and SWEEP below if your username or sweep settings differ.
USER_NAME=veron
HOURS=11
SWEEP='DATA_FILE=data/planted_v1.jsonl KEEP_FIRST=4 CLOSED_BOOK=1 POLICIES="lru recent" RATIOS="2 5 20" ./deploy/run_sweep.sh'

shutdown -h +$((HOURS * 60)) "automatic stop after ${HOURS}h" || true

# Wait for the home directory to be ready after a cold boot.
for _ in $(seq 30); do
  [ -d "/home/$USER_NAME/hpml/lru-kv" ] && break
  sleep 2
done

su - "$USER_NAME" -c "
  cd ~/hpml/lru-kv || exit 0
  [ -f results/SWEEP_DONE ] && exit 0                       # nothing left to do
  export PATH=\$HOME/.local/bin:\$PATH
  tmux has-session -t autostop 2>/dev/null || tmux new -d -s autostop 'bash deploy/vm_autostop.sh'
  tmux has-session -t sweep    2>/dev/null || tmux new -d -s sweep    '$SWEEP'
"
