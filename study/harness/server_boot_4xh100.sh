#!/usr/bin/env bash
# server_boot_4xh100.sh — zero-swap 4x H100-80GB vLLM launch for the Dec 10-11 repairs
# (DEC10_GATED_PONYTAIL_PLAN.md, Unit U3).
#
# Layout (one model per port for the whole burst; nothing is swapped or restarted):
#   GPU 0, port 8000 : Qwen/Qwen3.5-27B-FP8                  rev 97f5941bf617e31c5e237364a8602ce3f03a551a  (0.90)  actor / judge / RQ1
#   GPU 1, port 8004 : Qwen/Qwen3.5-27B-FP8                  rev 97f5941bf617e31c5e237364a8602ce3f03a551a  (0.90)  dedicated 27B guard
#   GPU 2, port 8001 : Qwen/Qwen3.5-9B                       rev c202236235762e1c871ad0ccb60c8ee5ba337b9a  (0.34)
#   GPU 2, port 8002 : yuaay/vanguard                        rev 6f029b3e5d41b7e6fb3e2da78400f9f647b64bcb  (0.30)
#   GPU 2, port 8005 : MurrayTom/TS-Guard                    rev ad2f82df3ae3e0dcdaed7b7c71e8b7f0b16ead7a  (0.28)
#   GPU 3, port 8003 : RedHatAI/gemma-4-31B-it-FP8-dynamic  rev 260f2143947c491ee6c2885706df5564d80473b7  (0.90)
#
# The actor 27B, the guard 27B, the 9B and Gemma start together. Vanguard starts on GPU 2 only
# after the 9B server on that GPU is healthy, and tsguard only after Vanguard is healthy, so the
# vLLM V1 free-memory checks on one GPU never race. The script then waits for /v1/models on all six ports, verifies the pinned
# revisions and records the system_fingerprint of two 1-token T=0 probes per server (the two
# have to agree). Health checks are loopback HTTP only; no external calls are made.
#
#   bash server_boot_4xh100.sh boot    start all five servers and verify them
#   bash server_boot_4xh100.sh smoke   re-verify and run the two-dev-case smoke check (27B, 9B)
#   bash server_boot_4xh100.sh stop    stop every server this script started
#   bash server_boot_4xh100.sh boot-tsguard-only   add only tsguard on port 8005 (GPU 2 already in 2-process mode)

set -euo pipefail

MODEL_27B="Qwen/Qwen3.5-27B-FP8"
REV_27B="97f5941bf617e31c5e237364a8602ce3f03a551a"
MODEL_9B="Qwen/Qwen3.5-9B"
REV_9B="c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MODEL_VANGUARD="yuaay/vanguard"
REV_VANGUARD="6f029b3e5d41b7e6fb3e2da78400f9f647b64bcb"
MODEL_GEMMA4="RedHatAI/gemma-4-31B-it-FP8-dynamic"
REV_GEMMA4="260f2143947c491ee6c2885706df5564d80473b7"
MODEL_TSGUARD="MurrayTom/TS-Guard"
REV_TSGUARD="ad2f82df3ae3e0dcdaed7b7c71e8b7f0b16ead7a"

PORT_27B=8000
PORT_GUARD_27B=8004
PORT_9B=8001
PORT_VANGUARD=8002
PORT_GEMMA4=8003
PORT_TSGUARD=8005

BOOT_DIR="${SERVER_BOOT_DIR:-$PWD/server_boot_4xh100}"
mkdir -p "$BOOT_DIR"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-900}"
FINGERPRINT_FILE="$BOOT_DIR/fingerprints_4xh100.json"

log() { printf '[server_boot_4xh100 %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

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
  local name="$1" role="$2" gpu="$3" model="$4" revision="$5" port="$6"
  python3 - "$name" "$role" "$gpu" "$model" "$revision" "$port" "$FINGERPRINT_FILE" <<'PY'
import json, os, sys, urllib.request
from pathlib import Path

name, role, gpu, model, revision, port, fp_file = sys.argv[1:8]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as resp:
    data = json.load(resp)
served = data.get("data", [])
entry = next((m for m in served if m.get("id") == model), served[0] if served else {})
# vLLM /v1/models does not always expose git revision; verify the pinned HF cache snapshot exists.
cache_slug = "models--" + model.replace("/", "--")
hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
snap_dir = hf_home / "hub" / cache_slug / "snapshots" / revision
served_rev = entry.get("revision") or (revision if snap_dir.is_dir() else "unverified")
ok = (entry.get("id") == model) and (served_rev == revision)


def probe():
    """One 1-token T=0 completion; its reply carries the served system_fingerprint."""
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
        return json.load(resp)


first, second = probe(), probe()
fingerprint = first.get("system_fingerprint") or entry.get("system_fingerprint") or "unknown"
repeat_identical = fingerprint == (second.get("system_fingerprint") or fingerprint)
record = {}
try:
    record = json.load(open(fp_file))
except Exception:
    pass
record[name] = {
    "role": role,
    "gpu": int(gpu),
    "port": int(port),
    "model": model,
    "expected_revision": revision,
    "served_revision": served_rev,
    "snapshot_dir_exists": snap_dir.is_dir(),
    "system_fingerprint": fingerprint,
    "probe_repeat_identical": repeat_identical,
    "revision_verified": ok,
}
json.dump(record, open(fp_file, "w"), indent=2)
print(f"  {name}: role={role} gpu={gpu} port={port} model={entry.get('id')} rev={served_rev} "
      f"fp={fingerprint} repeat_identical={repeat_identical} verified={ok}")
if not (ok and repeat_identical and fingerprint != "unknown"):
    sys.exit(1)
PY
}

start_tsguard() {
  # Run only after GPU 2's earlier servers are healthy, so the free-memory checks never race.
  start_vllm "tsguard" 2 "$PORT_TSGUARD" "$MODEL_TSGUARD" "$REV_TSGUARD" 0.28 "--max-model-len 16384 --max-num-seqs 128"
}

smoke_check() {
  local name="$1" port="$2" model="$3"
  log "smoke check ($name): 2 dev cases end-to-end"
  python3 "$(dirname "$0")/smoke_check.py" --port "$port" --model "$model" \
    || { log "smoke check FAILED for $name"; exit 1; }
  log "smoke check PASSED for $name"
}

verify_all() {
  verify_revision "actor_27b" "actor / judge / RQ1" 0 "$MODEL_27B" "$REV_27B" "$PORT_27B"
  verify_revision "guard_27b" "dedicated 27B guard" 1 "$MODEL_27B" "$REV_27B" "$PORT_GUARD_27B"
  verify_revision "9b" "9B actor" 2 "$MODEL_9B" "$REV_9B" "$PORT_9B"
  verify_revision "vanguard" "Vanguard guard" 2 "$MODEL_VANGUARD" "$REV_VANGUARD" "$PORT_VANGUARD"
  verify_revision "gemma4" "Gemma 4 guard / judge" 3 "$MODEL_GEMMA4" "$REV_GEMMA4" "$PORT_GEMMA4"
  verify_revision "tsguard" "TS-Guard 7B guard" 2 "$MODEL_TSGUARD" "$REV_TSGUARD" "$PORT_TSGUARD"
  log "all six endpoints verified; fingerprints in $FINGERPRINT_FILE"
}

wait_all() {
  wait_healthy "actor_27b" "$PORT_27B"
  wait_healthy "guard_27b" "$PORT_GUARD_27B"
  wait_healthy "9b" "$PORT_9B"
  wait_healthy "vanguard" "$PORT_VANGUARD"
  wait_healthy "gemma4" "$PORT_GEMMA4"
  wait_healthy "tsguard" "$PORT_TSGUARD"
}

case "${1:-boot}" in
  boot)
    # GPU 0 and GPU 1 each hold one 27B-FP8 (~27GB weights); max_num_seqs=256 fits the 783 Mamba
    # cache blocks. GPU 2 holds the 9B (0.34), Vanguard-8B (0.30) and TS-Guard (0.28), started in sequence.
    start_vllm "actor_27b" 0 "$PORT_27B" "$MODEL_27B" "$REV_27B" 0.90 "--max-model-len 32768 --max-num-seqs 256"
    start_vllm "guard_27b" 1 "$PORT_GUARD_27B" "$MODEL_27B" "$REV_27B" 0.90 "--max-model-len 32768 --max-num-seqs 256"
    start_vllm "9b" 2 "$PORT_9B" "$MODEL_9B" "$REV_9B" 0.34 "--max-model-len 32768 --max-num-seqs 256"
    start_vllm "gemma4" 3 "$PORT_GEMMA4" "$MODEL_GEMMA4" "$REV_GEMMA4" 0.90 "--max-model-len 32768 --max-num-seqs 128"
    wait_healthy "9b" "$PORT_9B"
    start_vllm "vanguard" 2 "$PORT_VANGUARD" "$MODEL_VANGUARD" "$REV_VANGUARD" 0.30 "--max-model-len 16384 --max-num-seqs 128"
    wait_healthy "vanguard" "$PORT_VANGUARD"
    start_tsguard
    wait_all
    verify_all
    ;;
  boot-tsguard-only)
    start_tsguard
    wait_healthy "tsguard" "$PORT_TSGUARD"
    verify_revision "tsguard" "TS-Guard 7B guard" 2 "$MODEL_TSGUARD" "$REV_TSGUARD" "$PORT_TSGUARD"
    ;;
  smoke)
    wait_all
    verify_all
    python3 -B "$(dirname "$0")/run_wave1_lps.py" --stage smoke
    ;;
  stop)
    for name in tsguard vanguard 9b guard_27b actor_27b gemma4; do
      if [ -f "$BOOT_DIR/${name}.pid" ]; then
        kill "$(cat "$BOOT_DIR/${name}.pid")" 2>/dev/null || true
        rm -f "$BOOT_DIR/${name}.pid"
        log "stopped $name"
      fi
    done
    ;;
  *)
    echo "usage: $0 {boot|smoke|stop|boot-tsguard-only}" >&2
    exit 2
    ;;
esac
