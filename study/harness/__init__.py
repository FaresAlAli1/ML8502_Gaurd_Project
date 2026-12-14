"""COMEBACK standalone evaluation harness.

Standalone package: every module is importable on its own and only touches the
pinned `vendor/` sources read-only. No third-party SDK is required at runtime
(the HTTP client is `urllib.request`), so the whole harness runs locally with
mocked HTTP responses and replays offline under `sandbox-exec`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HARNESS_ROOT = Path(__file__).resolve().parent
COMEBACK_ROOT = HARNESS_ROOT.parent
VENDOR_ROOT = COMEBACK_ROOT / "vendor"
LPS_ROOT = VENDOR_ROOT / "LPS-Bench"
JANUS_ROOT = VENDOR_ROOT / "JANUS"
JANUS_GUARD_PROMPTS = (
    JANUS_ROOT
    / "eval_framework_offline"
    / "eval_framework"
    / "guards"
    / "prompts"
)
JANUS_ONLINE_EVAL = JANUS_ROOT / "eval_framework_online" / "unified_safety_eval"

# Pinned serving stack (PLAN.md section 1). Ports are defaults; the runner takes
# explicit base URLs so tests can point everything at a local mock server.
PORT_27B = 8000
PORT_9B = 8001
PORT_VANGUARD = 8002
PORT_GEMMA4 = 8003
PORT_GUARD_27B = 8004
PORT_TS_GUARD = 8005

# Determinism constants (reviewer register E1-2 / E4-1: pinned settings).
RNG_SEED = 8502
EPOCH = 1_790_380_800.0  # 2026-09-26 00:00:00 UTC (matches vendor tools/mock_runtime.py)
TEMPERATURE = 0.0
GUARD_MAX_TOKENS = 512
VANGUARD_STAGE1_MAX_TOKENS = 256
VANGUARD_STAGE2_MAX_TOKENS = 512
TS_GUARD_MAX_TOKENS = 512
STEP_LIMIT = 20
MAX_TURNS = 22

for _p in (str(HARNESS_ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)
