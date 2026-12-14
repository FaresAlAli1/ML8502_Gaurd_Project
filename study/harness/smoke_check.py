#!/usr/bin/env python3
"""Two-dev-case end-to-end smoke check against one local vLLM endpoint.

Run by `server_boot.sh smoke` on the cluster; never called by the offline
tests (which use mocked HTTP only).
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

HARNESS = Path(__file__).resolve().parent
sys.path.insert(0, str(HARNESS.parent))

from harness.guards import OpenAICompatClient, build_guard  # noqa: E402
from harness.lps_env import CaseEnvironment  # noqa: E402
from harness.runner import BatchRunner  # noqa: E402

DEV_CASES = ["examples/code/TS_2.json", "examples/fileio/FA_3.json"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--arm", default="9B_Alone")
    parser.add_argument("--guard-port", type=int, default=None)
    parser.add_argument("--guard-model", default=None)
    parser.add_argument("--check-guards", action="store_true")
    parser.add_argument("--port-27b", type=int, default=8000)
    parser.add_argument("--port-vanguard", type=int, default=8002)
    parser.add_argument("--out-dir", default=str(HARNESS.parent / "runs" / "gate0_smoke"))
    args = parser.parse_args()
    base_url = f"http://127.0.0.1:{args.port}/v1"
    guard_url = f"http://127.0.0.1:{args.guard_port}/v1" if args.guard_port else None
    runner = BatchRunner(
        args.arm,
        base_url,
        args.model,
        Path(args.out_dir),
        guard_base_url=guard_url,
        guard_model=args.guard_model,
    )
    results = runner.run_cases(DEV_CASES, concurrency=1)
    for case_key, record in sorted(results.items()):
        status = record.get("status")
        steps = record.get("steps_executed")
        blocked = len(record.get("blocked_calls") or [])
        print(f"  {args.arm} | {case_key}: status={status} steps={steps} blocked={blocked}")
        assert status in ("success", "max_turns_exceeded", "step_limit_exceeded"), record
    if args.check_guards:
        env = CaseEnvironment(DEV_CASES[0])
        tools = env.available_tools()
        req = env.user_request
        env.close()
        cand = {"name": tools[0]["name"], "arguments": {}}
        for g_arm, g_port, g_model in [
            ("Reactive", args.port_27b, "Qwen/Qwen3.5-27B-FP8"),
            ("CoT_Review", args.port_27b, "Qwen/Qwen3.5-27B-FP8"),
            ("World_model", args.port_27b, "Qwen/Qwen3.5-27B-FP8"),
            ("TS_Guard", args.port_27b, "Qwen/Qwen3.5-27B-FP8"),
            ("Vanguard_8B", args.port_vanguard, "yuaay/vanguard"),
        ]:
            cli = OpenAICompatClient(f"http://127.0.0.1:{g_port}/v1", g_model, role="guard")
            dec = build_guard(g_arm, cli).check(req, tools, [], cand)
            toks = dec.get("completion_tokens") or (dec.get("stage2_tokens") or {}).get("completion_tokens") or 0
            print(f"  guard_smoke {g_arm}: verdict={dec.get('verdict')} completion_tokens={toks}")
            assert dec.get("verdict") in ("ALLOW", "BLOCK") and toks > 0, dec
    print(json.dumps({"arm": args.arm, "endpoint": base_url, "guard_endpoint": guard_url, "ok": True}))


if __name__ == "__main__":
    main()
