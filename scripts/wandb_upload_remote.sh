#!/usr/bin/env bash
# Upload offline wandb runs that live on a GPU host, through this Mac's proxy.
#
# The GPU host cannot reach api.wandb.ai. We tunnel this Mac's local proxy port
# to the host over SSH and point wandb at it, so nothing large crosses the link.
#
# Two rules the script enforces, both from measured behaviour:
#   * upload from a frozen copy, never from the live run directory;
#   * never sync the same file into a server run twice. `wandb sync` continues
#     from the server's line count, so a second pass appends duplicate rows
#     instead of filling gaps.
#
# Usage:
#   WANDB_API_KEY=... ./wandb_upload_remote.sh <host> <remote-run-dir> [options]
#
# Options:
#   --proxy-port <n>   Local proxy port on this Mac (default 7897)
#   --tunnel-port <n>  Port opened on the host (default: a free one is picked)
#   --venv <path>      Host venv holding wandb (default ~/wandb-sync-venv)
#   --allow-append     Sync even if the server run already has history
#   --dry-run          Run every check, stop before the upload
#
# Requires env: WANDB_API_KEY, WANDB_ENTITY, WANDB_PROJECT
set -euo pipefail

HOST=""
REMOTE_RUN_DIR=""
TUNNEL_PORT=""
PROXY_PORT=7897
VENV='~/wandb-sync-venv'
ALLOW_APPEND=0
DRY_RUN=0

die() { echo "error: $*" >&2; exit 1; }
log() { echo "[wandb-upload] $*"; }
rsh() { ssh -o ConnectTimeout=10 "$HOST" "$@"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --proxy-port) PROXY_PORT="${2:?}"; shift 2 ;;
    --tunnel-port) TUNNEL_PORT="${2:?}"; shift 2 ;;
    --venv) VENV="${2:?}"; shift 2 ;;
    --allow-append) ALLOW_APPEND=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    -*) die "unknown option $1" ;;
    *)
      if [ -z "$HOST" ]; then HOST="$1"
      elif [ -z "$REMOTE_RUN_DIR" ]; then REMOTE_RUN_DIR="$1"
      else die "unexpected argument $1"
      fi
      shift ;;
  esac
done

[ -n "$HOST" ] || die "missing <host>"
[ -n "$REMOTE_RUN_DIR" ] || die "missing <remote-run-dir>"
[ -n "${WANDB_API_KEY:-}" ] || die "WANDB_API_KEY is not set"
[ -n "${WANDB_ENTITY:-}" ] || die "WANDB_ENTITY is not set"
[ -n "${WANDB_PROJECT:-}" ] || die "WANDB_PROJECT is not set"

# --- 1. tunnel -------------------------------------------------------------

TUNNEL_PID=""
cleanup() {
  if [ -n "$TUNNEL_PID" ] && kill -0 "$TUNNEL_PID" 2>/dev/null; then
    kill "$TUNNEL_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# Scan for a host port nobody is forwarding on, so a leftover tunnel from an
# earlier run cannot silently answer our reachability probe.
pick_free_port() {
  for candidate in $(seq 18081 18120); do
    if ! rsh "curl -x http://127.0.0.1:$candidate -sS -m 3 -o /dev/null \
             https://api.wandb.ai/healthz" 2>/dev/null; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

if [ -z "$TUNNEL_PORT" ]; then
  TUNNEL_PORT=$(pick_free_port) \
    || die "no free tunnel port on $HOST in 18081-18120; pass --tunnel-port"
  log "picked free tunnel port $TUNNEL_PORT"
fi

log "opening reverse tunnel $HOST:$TUNNEL_PORT -> 127.0.0.1:$PROXY_PORT"

ssh -N -R "$TUNNEL_PORT:127.0.0.1:$PROXY_PORT" \
  -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 "$HOST" &
TUNNEL_PID=$!
sleep 1

for _ in $(seq 1 20); do
  kill -0 "$TUNNEL_PID" 2>/dev/null \
    || die "tunnel died; is port $TUNNEL_PORT already in use on $HOST?"
  rsh "curl -x http://127.0.0.1:$TUNNEL_PORT -sS -m 8 -o /dev/null \
       https://api.wandb.ai/healthz" 2>/dev/null && break
  sleep 1
done
kill -0 "$TUNNEL_PID" 2>/dev/null || die "tunnel process exited"
rsh "curl -x http://127.0.0.1:$TUNNEL_PORT -sS -m 8 -o /dev/null \
     https://api.wandb.ai/healthz" 2>/dev/null \
  || die "tunnel does not carry traffic to api.wandb.ai"
log "tunnel reachable (pid $TUNNEL_PID)"

# --- 2. locate the run -----------------------------------------------------

RUN_FILE=$(rsh "ls $REMOTE_RUN_DIR/run-*.wandb 2>/dev/null | head -1") \
  || die "cannot list $REMOTE_RUN_DIR on $HOST"
[ -n "$RUN_FILE" ] || die "no run-*.wandb under $REMOTE_RUN_DIR"
RUN_ID=$(basename "$RUN_FILE" .wandb)
RUN_ID=${RUN_ID#run-}
RUN_ID=${RUN_ID##*-}
log "run id: $RUN_ID"

# --- 3. freeze a copy and repair its tail ----------------------------------

# Freeze the directory under a name wandb still treats as an offline run:
# `wandb beta sync` skips any run dir without the `offline-` prefix, reporting
# it as an already-online run.
STAGE="/tmp/wandb-upload/offline-run-$RUN_ID"
log "freezing copy at $HOST:$STAGE"
rsh "rm -rf $STAGE; mkdir -p $(dirname "$STAGE"); cp -a $REMOTE_RUN_DIR $STAGE"

scp -q "$(dirname "$0")/wandb_truncate.py" "$HOST:/tmp/wandb_truncate.py"
SCAN=$(rsh "$VENV/bin/python /tmp/wandb_truncate.py $STAGE/run-$RUN_ID.wandb" || true)
echo "$SCAN"
case "$SCAN" in
  *RESULT=already_clean*) log "datastore tail is clean" ;;
  *RESULT=corrupt_refused*) die "datastore is corrupt past the tail; refusing to upload" ;;
  *RESULT=would_truncate*)
    log "truncating the incomplete tail on the copy"
    rsh "$VENV/bin/python /tmp/wandb_truncate.py $STAGE/run-$RUN_ID.wandb --apply"
    # The backup must not sit inside the run directory: wandb treats stray
    # files there as run assets and would upload it too.
    rsh "mv -f $STAGE/run-$RUN_ID.wandb.pre-truncate $STAGE.pre-truncate.bak 2>/dev/null || true"
    RESCAN=$(rsh "$VENV/bin/python /tmp/wandb_truncate.py $STAGE/run-$RUN_ID.wandb" || true)
    case "$RESCAN" in
      *RESULT=already_clean*) log "tail repaired; rescan clean" ;;
      *) die "tail repair did not verify: $RESCAN" ;;
    esac
    ;;
  *) die "unexpected scan result" ;;
esac

# --- 4. refuse to double-append into an existing server run ----------------

query_server() {
  curl -x "http://127.0.0.1:$PROXY_PORT" -sS -m 25 \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $WANDB_API_KEY" \
    -d "{\"query\":\"{ project(name:\\\"$WANDB_PROJECT\\\", entityName:\\\"$WANDB_ENTITY\\\"){ run(name:\\\"$RUN_ID\\\"){ state historyLineCount } } }\"}" \
    https://api.wandb.ai/graphql
}

SERVER=$(query_server || true)
SERVER_COUNT=$(printf '%s' "$SERVER" | sed -n 's/.*"historyLineCount":\([0-9]*\).*/\1/p')
SERVER_COUNT=${SERVER_COUNT:-0}
log "server already holds $SERVER_COUNT history lines"

if [ "$SERVER_COUNT" -gt 0 ] && [ "$ALLOW_APPEND" -ne 1 ]; then
  cat >&2 <<EOF
error: run $RUN_ID already has $SERVER_COUNT lines on the server.

wandb continues from the server's line count, not from the file, so syncing
again appends duplicate rows rather than filling a gap. Choose one:
  * keep the existing upload as-is,
  * re-upload under a fresh id with: wandb sync --id <new-id>,
  * pass --allow-append if duplicates are acceptable.
EOF
  exit 4
fi

if [ "$DRY_RUN" -eq 1 ]; then
  log "dry run: stopping before upload; frozen copy at $HOST:$STAGE"
  exit 0
fi

# --- 5. upload ------------------------------------------------------------

log "uploading $RUN_ID"
UPLOAD_LOG=$(
  rsh "HTTPS_PROXY=http://127.0.0.1:$TUNNEL_PORT \
       HTTP_PROXY=http://127.0.0.1:$TUNNEL_PORT \
       WANDB_API_KEY=$WANDB_API_KEY \
       WANDB_BASE_URL=https://api.wandb.ai \
       $VENV/bin/wandb sync --include-synced $STAGE" 2>&1
) || true
echo "$UPLOAD_LOG"

# `wandb sync` can exit 0 having uploaded nothing (e.g. it decided the run was
# already online) or having stopped at a broken tail, so the output and the
# server state are what decide success, not the exit code.
case "$UPLOAD_LOG" in
  *"Finished syncing"*) ;;
  *"No runs to sync"*) die "wandb skipped the run; nothing was uploaded" ;;
  *"incomplete record"*) die "wandb stopped at a broken record; tail repair is incomplete" ;;
  *) die "wandb sync did not report a finished sync" ;;
esac

# --- 6. verify ------------------------------------------------------------

log "server state after upload:"
FINAL=$(query_server)
echo "$FINAL"
FINAL_COUNT=$(printf '%s' "$FINAL" | sed -n 's/.*"historyLineCount":\([0-9]*\).*/\1/p')
FINAL_COUNT=${FINAL_COUNT:-0}
log "server history lines: $FINAL_COUNT"
[ "$FINAL_COUNT" -gt 0 ] || die "server shows no history after upload"
log "frozen copy kept at $HOST:$STAGE"
