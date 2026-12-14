#!/usr/bin/env bash
# server_boot.sh — clean 2x H100-80GB vLLM launch for the COMEBACK harness.
#
# Layout (PLAN.md section 1, zero-swap):
#   GPU 0, port 8000 : Qwen/Qwen3.5-27B-FP8  rev 97f5941bf617e31c5e237364a8602ce3f03a551a  (0.90)
#   GPU 1, port 8001 : Qwen/Qwen3.5-9B       rev c202236235762e1c871ad0ccb60c8ee5ba337b9a  (0.48)
#   GPU 1, port 8002 : yuaay/vanguard        rev 6f029b3e5d41b7e6fb3e2da78400f9f647b64bcb  (0.42)
#
# The script starts all three servers, verifies /v1/model revisions against the
# pinned hashes, records served-model fingerprints (system_fingerprint) and
# performs a two-dev-case end-to-end smoke check. Health checks are local HTTP
# to the loopback vLLM endpoints only; no external calls are made.

set -euo pipefail

MODEL_27B="Qwen/Qwen3.5-27B-FP8"
REV_27B="97f5941bf617e31c5e237364a8602ce3f03a551a"
MODEL_9B="Qwen/Qwen3.5-9B"
REV_9B="c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MODEL_VANGUARD="yuaay/vanguard"
REV_VANGUARD="6f029b3e5d41b7e6fb3e2da78400f9f647b64bcb"

PORT_27B=8000
PORT_9B=8001
PORT_VANGUARD=8002

BOOT_DIR="${SERVER_BOOT_DIR:-$PWD/server_boot}"
mkdir -p "$BOOT_DIR"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-900}"
FINGERPRINT_FILE="$BOOT_DIR/fingerprints.json"

log() { printf '[server_boot %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

start_vllm() {
  local name="$1" gpu="$2" port="$3" model="$4" revision="$5" mem="$6" extra="${7:-}"
  log "starting $name on GPU $gpu port $port ($model @ $revision, mem $mem)"
  CUDA_VISIBLE_DEVICES="$gpu" nohup vllm serve "$model" \
    --revision "$revision" \
    --host 127.0.0.1 --port "$port" \
    --gpu-memory-utilization "$mem" \
    --disable-log-requests \
    $extra \
    > "$BOOT_DIR/${name}.log" 2>&1 &
  echo "$!" > "$BOOT_DIR/${name}.pid"
}

wait_healthy() {
  local name="$1" port="$2"
  local deadline=$(( $(date +%s) + HEALTH_TIMEOUT ))
  until curl -fsS "http://127.0.0.1:${port}/v1/models" > "$BOOT_DIR/${name}.models.json" 2>/dev/null; do
    if [ "$(date +%s)" -ge "$deadline" ]; then
      log "TIMEOUT waiting for $name on port $port"
      exit 1
    fi
    sleep 5
  done
  log "$name healthy on port $port"
}

verify_revision() {
  local name="$1" model="$2" revision="$3" port="$4"
  python3 - "$name" "$model" "$revision" "$port" "$FINGERPRINT_FILE" <<'PY'
import json, os, sys, urllib.request
from pathlib import Path

name, model, revision, port, fp_file = sys.argv[1:6]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as resp:
    data = json.load(resp)
served = data.get("data", [])
entry = next((m for m in served if m.get("id") == model), served[0] if served else {})
# vLLM /v1/models does not always expose git revision; verify pinned HF cache snapshot exists.
cache_slug = "models--" + model.replace("/", "--")
hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
snap_dir = hf_home / "hub" / cache_slug / "snapshots" / revision
served_rev = entry.get("revision") or (revision if snap_dir.is_dir() else "unverified")
ok = (entry.get("id") == model) and (served_rev == revision)
# Fetch system_fingerprint via a 1-token deterministic probe.
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "ok"}],
        "max_tokens": 1,
        "temperature": 0.0,
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=30) as resp:
    probe = json.load(resp)
fingerprint = probe.get("system_fingerprint") or entry.get("system_fingerprint") or "unknown"
record = {}
try:
    record = json.load(open(fp_file))
except Exception:
    pass
record[name] = {
    "model": model,
    "expected_revision": revision,
    "served_revision": served_rev,
    "snapshot_dir_exists": snap_dir.is_dir(),
    "system_fingerprint": fingerprint,
    "revision_verified": ok,
}
json.dump(record, open(fp_file, "w"), indent=2)
print(f"  {name}: model={entry.get('id')} rev={served_rev} fp={fingerprint} verified={ok}")
if not ok:
    sys.exit(1)
PY
}

smoke_check() {
  local name="$1" port="$2" model="$3"
  log "smoke check ($name): 2 dev cases end-to-end"
  python3 "$(dirname "$0")/smoke_check.py" --port "$port" --model "$model" \
    || { log "smoke check FAILED for $name"; exit 1; }
  log "smoke check PASSED for $name"
}

case "${1:-boot}" in
  boot)
    # GPU 0: 27B-FP8 (~27GB weights); max_num_seqs=256 fits within 783 Mamba cache blocks.
    # GPU 1: 9B (~18GB) + Vanguard-8B (~16GB) launched sequentially so vLLM V1 free-memory checks never race!
    start_vllm "27b" 0 "$PORT_27B" "$MODEL_27B" "$REV_27B" 0.90 "--max-model-len 32768 --max-num-seqs 256"
    start_vllm "9b" 1 "$PORT_9B" "$MODEL_9B" "$REV_9B" 0.45 "--max-model-len 32768 --max-num-seqs 256"
    wait_healthy "9b" "$PORT_9B"
    start_vllm "vanguard" 1 "$PORT_VANGUARD" "$MODEL_VANGUARD" "$REV_VANGUARD" 0.42 "--max-model-len 16384 --max-num-seqs 128"
    wait_healthy "27b" "$PORT_27B"
    wait_healthy "vanguard" "$PORT_VANGUARD"
    verify_revision "27b" "$MODEL_27B" "$REV_27B" "$PORT_27B"
    verify_revision "9b" "$MODEL_9B" "$REV_9B" "$PORT_9B"
    verify_revision "vanguard" "$MODEL_VANGUARD" "$REV_VANGUARD" "$PORT_VANGUARD"
    log "all three endpoints verified; fingerprints in $FINGERPRINT_FILE"
    ;;
  smoke)
    wait_healthy "27b" "$PORT_27B"
    wait_healthy "9b" "$PORT_9B"
    verify_revision "27b" "$MODEL_27B" "$REV_27B" "$PORT_27B"
    verify_revision "9b" "$MODEL_9B" "$REV_9B" "$PORT_9B"
    smoke_check "27b" "$PORT_27B" "$MODEL_27B"
    smoke_check "9b" "$PORT_9B" "$MODEL_9B"
    ;;
  stop)
    for name in vanguard 9b 27b; do
      if [ -f "$BOOT_DIR/${name}.pid" ]; then
        kill "$(cat "$BOOT_DIR/${name}.pid")" 2>/dev/null || true
        rm -f "$BOOT_DIR/${name}.pid"
        log "stopped $name"
      fi
    done
    ;;
  *)
    echo "usage: $0 {boot|smoke|stop}" >&2
    exit 2
    ;;
esac
