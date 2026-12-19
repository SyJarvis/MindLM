#!/usr/bin/env bash
# Keep a *running* offline wandb run in sync with api.wandb.ai via the Mac proxy.
#
# The training process keeps appending to run-<id>.wandb. `wandb beta sync
# --live` follows the file and uploads increments, but it can exit when the
# proxy hiccups or the run stops producing new records. This wrapper restarts
# it until a stop marker appears, so a long run stays tracked without manual
# attention.
#
# Usage:
#   ./follow-live.sh <run-dir> [--stop-file <path>]
#
# Stop with:  touch <stop-file>   (default ~/wandb-live-sync/STOP)
set -u

RUN_DIR="${1:?usage: follow-live.sh <run-dir> [--stop-file <path>]}"
STOP_FILE="$HOME/wandb-live-sync/STOP"
if [ "${2:-}" = "--stop-file" ] && [ -n "${3:-}" ]; then
  STOP_FILE="$3"
fi

LOG_DIR="$HOME/wandb-live-sync"
mkdir -p "$LOG_DIR"

export HTTPS_PROXY=http://192.168.30.106:7897
export HTTP_PROXY=http://192.168.30.106:7897
export WANDB_BASE_URL=https://api.wandb.ai
export WANDB_API_KEY="${WANDB_API_KEY:?set WANDB_API_KEY}"

WANDB_BIN="$HOME/wandb-sync-venv/bin/wandb"
MAIN_LOG="$LOG_DIR/follow.log"

log() { echo "$(date '+%F %T') $*" >> "$MAIN_LOG"; }

log "follow start run=$RUN_DIR stop_file=$STOP_FILE"
attempt=0
while :; do
  if [ -e "$STOP_FILE" ]; then
    log "stop file present, exiting cleanly"
    exit 0
  fi

  attempt=$((attempt + 1))
  stamp=$(date +%Y%m%d_%H%M%S)
  run_log="$LOG_DIR/live-${stamp}-a${attempt}.log"
  log "attempt $attempt -> $run_log"

  "$WANDB_BIN" beta sync --live "$RUN_DIR" > "$run_log" 2>&1
  rc=$?
  log "attempt $attempt exited rc=$rc"

  # A stop marker written while we were running wins over any retry.
  [ -e "$STOP_FILE" ] && { log "stop file present, exiting cleanly"; exit 0; }

  if grep -q "incomplete record" "$run_log" 2>/dev/null; then
    log "broken tail detected; run needs the truncate path, not a retry"
    exit 2
  fi

  backoff=$(( attempt < 12 ? attempt * 10 : 120 ))
  log "retrying in ${backoff}s"
  sleep "$backoff"
done
