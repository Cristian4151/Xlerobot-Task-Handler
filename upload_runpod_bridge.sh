#!/usr/bin/env bash
set -euo pipefail

# Run this from the Pi. It uploads only the RunPod-side mapping bridge files.
# Defaults assume the XLeRobot checkout is /home/user/XLeRobot.

RUNPOD_HOST="${RUNPOD_HOST:-213.192.2.85}"
RUNPOD_PORT="${RUNPOD_PORT:-40174}"
RUNPOD_USER="${RUNPOD_USER:-root}"
RUNPOD_KEY="${RUNPOD_KEY:-$HOME/.ssh/id_ed25519}"
LOCAL_XLEROBOT="${LOCAL_XLEROBOT:-/home/user/XLeRobot}"
REMOTE_DIR="${REMOTE_DIR:-/workspace/xlerobot_mapping_bridge}"
SSH_COMMON_OPTS=(
  -i "$RUNPOD_KEY"
  -p "$RUNPOD_PORT"
  -o StrictHostKeyChecking=accept-new
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=3
)

required_files=(
  "mapping/runpod_lingbot_server.py"
  "mapping/mapping_common.py"
  "mapping/requirements-runpod.txt"
)

optional_files=(
  "mapping/zone_mark.py"
)

for relative_path in "${required_files[@]}"; do
  if [[ ! -f "$LOCAL_XLEROBOT/$relative_path" ]]; then
    echo "Missing required file: $LOCAL_XLEROBOT/$relative_path" >&2
    echo "Set LOCAL_XLEROBOT to your XLeRobot checkout path and retry." >&2
    exit 1
  fi
done

upload_files=()
for relative_path in "${required_files[@]}"; do
  upload_files+=("$LOCAL_XLEROBOT/$relative_path")
done

for relative_path in "${optional_files[@]}"; do
  if [[ -f "$LOCAL_XLEROBOT/$relative_path" ]]; then
    upload_files+=("$LOCAL_XLEROBOT/$relative_path")
  fi
done

ssh "${SSH_COMMON_OPTS[@]}" "$RUNPOD_USER@$RUNPOD_HOST" \
  "mkdir -p '$REMOTE_DIR'"

rsync -rtv --no-owner --no-group --no-perms -e "ssh -i $RUNPOD_KEY -p $RUNPOD_PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ServerAliveCountMax=3" \
  "${upload_files[@]}" \
  "$RUNPOD_USER@$RUNPOD_HOST:$REMOTE_DIR/"

echo "Uploaded ${#upload_files[@]} files to $RUNPOD_USER@$RUNPOD_HOST:$REMOTE_DIR"
