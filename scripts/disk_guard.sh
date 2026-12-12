#!/usr/bin/env bash
# Stop the calling run if the Windows drive that holds the Linux disk and the WSL swap file runs low on space:
# when D: filled up on 2026-12-11, writes were silently lost. Run it in the background from a run script:
#   scripts/disk_guard.sh & guard=$!; trap 'kill $guard 2>/dev/null' EXIT
# It signals its whole process group (the run script, python and its DataLoader workers).
MIN_FREE_GB="${MIN_FREE_GB:-1}"
DISK="${HOST_DISK:-/mnt/d}"
while sleep 30; do
    free_kb=$(df --output=avail -k "$DISK" | tail -1)
    if (( free_kb < MIN_FREE_GB * 1024 * 1024 )); then
        echo "disk_guard: $DISK has $((free_kb / 1024)) MB free (< $MIN_FREE_GB GB): stopping the run" >&2
        kill -TERM 0
    fi
done
