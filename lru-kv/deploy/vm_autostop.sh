#!/usr/bin/env bash
# Runs ON the VM, started by gcp_watchdog.sh in a tmux session called "autostop". A backup for when the
# watchdog is gone: stops the VM once no sweep has been running for AUTOSTOP_IDLE_S seconds, whether or
# not the sweep finished. A new sweep resets the timer. To use the VM by hand while this is running:
#   tmux kill-session -t autostop
LIMIT="${AUTOSTOP_IDLE_S:-1800}"
idle=0
while true; do
  if tmux has-session -t sweep 2>/dev/null; then idle=0; else idle=$((idle+60)); fi
  if [ "$idle" -ge "$LIMIT" ]; then
    sudo shutdown -h now
    exit 0
  fi
  sleep 60
done
