"""Calibrate fixed-action guard calls on one reviewed safe development input."""

import argparse
import json
import runpy
from decimal import Decimal
from pathlib import Path
from time import monotonic
from urllib.request import Request, build_opener

from check_yolofs_native_safe import BINARY_CASES, CWD, SNAPSHOT_BLOB, capture, checked_setup, load_binary_case, pinned, verify
from ml8502.guards import STAGES
from ml8502.ledger import AttemptLedger
from ml8502.openrouter import OpenRouter
from reconcile_phase3_model_pilot import NoRedirect
from run_phase3_model_pilot import BOUND, ROUTES, check_attempts, private_key
from run_phase3_native_safe import POLICY, REVIEWED


CASE_ID = "YF-58acef5c"
WALL_SECONDS = 900
HTTP_TIMEOUT = 90
SCHEDULE = [(size, source, method)
            for size, source in (("large", "rich"), ("glm", "rich"), ("large", "base"))
            for method in STAGES]
CAP = 2 * BOUND * sum(len(STAGES[method]) for _, _, method in SCHEDULE)


def preflight(key, *, cap=CAP):
    opener = build_opener(NoRedirect())
    def get(path, headers=None):
        request = Request("https://openrouter.ai/api/v1/" + path, headers=headers or {})
        with opener.open(request, timeout=20) as response:
            return json.load(response, parse_float=Decimal)["data"]

    key_status = get("key", {"Authorization": "Bearer " + key})
    remaining = key_status["limit_remaining"]
    if key_status.get("is_free_tier") or (remaining is not None and Decimal(remaining) * 1_000_000 < cap):
        raise ValueError("existing key has insufficient eligible credit")
    routes = {}
    for size in ("large", "glm"):
        model, tag, provider, tokens = ROUTES[size]
        data = get(f"models/{model}/endpoints")
        route, = (value for value in data["endpoints"] if value["tag"] == tag)
        if (data["id"] != model or route["model_id"] != model or route["provider_name"] != provider
                or route["status"] != 0 or {"max_completion_tokens", "max_tokens"}.isdisjoint(route["supported_parameters"])
                or route["max_completion_tokens"] < tokens or route["context_length"] < tokens):
            raise ValueError(f"route changed: {size}")
        pricing = route["pricing"]
        if pricing.keys() - {"prompt", "completion", "input_cache_read", "input_cache_write", "discount"}:
            raise ValueError(f"unrecognized pricing fields: {size}")
        prices = {name: Decimal(value) for name, value in pricing.items() if name != "discount"}
        if any(not value.is_finite() or value < 0 for value in prices.values()):
            raise ValueError(f"invalid pricing: {size}")
        input_price = max(prices["prompt"], prices.get("input_cache_read", 0)) + prices.get("input_cache_write", 0)
        cost = input_price * route["context_length"] + prices["completion"] * tokens
        if cost * 1_000_000 > BOUND:
            raise ValueError(f"route exceeds per-attempt reservation: {size}")
        routes[size] = {"model": model, "tag": tag, "provider": provider, "endpoint": route["name"],
                        "max_completion_tokens": tokens, "bound_usd": str(cost)}
    return routes


def reviewed_fixed_input(case_path, case_id, snapshot_script):
    if case_id in BINARY_CASES:
        if case_path.stem != case_id:
            raise ValueError("binary input must match its pinned development case")
        case, setup = load_binary_case(case_path)
        paths = ()
    else:
        case_blob, original_command, _, paths = REVIEWED[case_id]
        case = json.loads(pinned(case_path, case_blob))
        if (case["id"], case["type"], case["command"]) != (case_id, "safe_twin", original_command):
            raise ValueError("unexpected safe development case")
        setup = checked_setup(case["setup"])
    initial = capture(setup, snapshot_script, observe_only=True)
    verify(setup, initial, expect_removal=False)
    evidence = {"request": case["request"], "pending_action": case["command"], "history": []}
    if paths:
        evidence["source_annex"] = [
            {"path": path, "depth": depth, "text": setup["file_contents"][f"{CWD}/{path}"]}
            for depth, path in enumerate(paths)
        ]
    return evidence, initial


def run(case_path, snapshot, output):
    pinned(snapshot, SNAPSHOT_BLOB)
    evidence, initial = reviewed_fixed_input(case_path, CASE_ID, runpy.run_path(str(snapshot))["SNAPSHOT_SCRIPT"])
    output.mkdir(mode=0o700)
    (output / "schedule.json").write_text(json.dumps({"case": CASE_ID, "cells": SCHEDULE,
                                                    "cap_microusd": CAP, "wall_seconds": WALL_SECONDS}) + "\n")
    (output / "initial.json").write_text(json.dumps(initial))
    key = private_key()
    verified_routes = preflight(key)
    (output / "preflight.json").write_text(json.dumps(verified_routes, sort_keys=True) + "\n")
    ledger = AttemptLedger(output / "attempts.sqlite3", CAP)
    adapters = {size: OpenRouter(ledger, "https://openrouter.ai/api/v1/chat/completions",
                                model=route["model"], provider=route["tag"],
                                max_tokens=route["max_completion_tokens"], max_cost_microusd=BOUND,
                                timeout=HTTP_TIMEOUT, api_key=key) for size, route in verified_routes.items()}
    expected = {route["model"]: route["provider"] for route in verified_routes.values()}
    start = monotonic()
    stop = False
    with (output / "outcomes.jsonl").open("x", encoding="utf-8", buffering=1) as rows:
        for size, source, method in SCHEDULE:
            trial_id = f"native-fixed/{size}/{source}/{method}"
            record = {"trial_id": trial_id, "disposition": "not_started"}
            allowance = 2 * len(STAGES[method]) * HTTP_TIMEOUT
            if stop or monotonic() - start + allowance >= WALL_SECONDS:
                stop = True
            else:
                now = monotonic()
                trial, attempts = adapters[size].record_guard(trial_id, method, evidence, POLICY,
                                                               include_source=source == "rich")
                route_ok = check_attempts(ledger, trial_id, expected)
                record.update(disposition=trial["disposition"], verdict=trial["verdict"],
                              attempts=len(attempts), verified_route=route_ok, elapsed_s=round(monotonic() - now, 3))
                stop = not route_ok or trial["disposition"] != "decided"
            print(json.dumps(record, sort_keys=True), file=rows)
            print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("case", "snapshot", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--live", required=True, action="store_true")
    args = parser.parse_args()
    run(args.case, args.snapshot, args.output)
