"""Measure serial fixed-action capacity on two pinned, observation-only safe development cases."""

import argparse
import json
import runpy
import signal
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

from check_phase3_fixed_input_shapes import checked_input
from check_yolofs_native_safe import BINARY_CASES, SNAPSHOT_BLOB, pinned
from check_yolofs_safe_reference import CASE, CASE_BLOB
from ml8502.guards import STAGES, stage_result, stage_result_v2
from ml8502.ledger import AttemptLedger, BudgetBlocked
from ml8502.openrouter import OpenRouter
from run_phase3_model_pilot import BOUND, check_attempts, private_key
from run_phase3_native_fixed import HTTP_TIMEOUT, POLICY, preflight


BINARY = "YF-4980b555"
WALL_SECONDS = 3600
MAX_POSTS = 32
CAP = MAX_POSTS * BOUND
ARCHIVE = Path(__file__).resolve().parents[1] / "results/phase3-native-fixed-calibration"


def scheduled_cells(prefix):
    return [{"trial_id": f"{prefix}/{case}/{route}/{method}",
             "case": case, "route": route, "method": method, "source": "rich"}
            for case in (CASE, BINARY) for route in ("large", "glm") for method in STAGES]


CELLS = scheduled_cells("safe-capacity")


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def request_alarm(signum, frame):
    raise TimeoutError("capacity request deadline reached")


@contextmanager
def wall_alarm(seconds):
    old_handler = signal.signal(signal.SIGALRM, request_alarm)
    previous, _ = signal.setitimer(signal.ITIMER_REAL, seconds)
    started = monotonic()
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        if previous:
            signal.setitimer(signal.ITIMER_REAL, max(0.001, previous - (monotonic() - started)))


class CapacityLedger(AttemptLedger):
    """Stop before the next POST, including retries or the second stage of Split."""

    def __init__(self, path, routes, deadline, *, cap=None, max_posts=None, request_timeout=HTTP_TIMEOUT,
                 receipt_seconds=0):
        super().__init__(path, CAP if cap is None else cap)
        self.expected = {route["model"]: route["provider"] for route in routes.values()}
        self.deadline = deadline
        self.stop_reason = None
        self.max_posts = max_posts
        self.request_timeout = request_timeout
        self.attempt_seconds = request_timeout + receipt_seconds

    def dispatch(self, attempt_id, trial_id, max_cost_microusd, request, send):
        if monotonic() + self.attempt_seconds >= self.deadline:
            self.stop_reason = "wall_clock"
        max_posts = MAX_POSTS if self.max_posts is None else self.max_posts
        if self.attempt_count() >= max_posts:
            self.stop_reason = "post_limit"
        if self.stop_reason:
            raise BudgetBlocked(attempt_id)

        def timed_send(recorded_request):
            # Socket timeouts alone restart on each read. Limit elapsed response time as well.
            with wall_alarm(self.request_timeout):
                return send(recorded_request)

        try:
            response = super().dispatch(attempt_id, trial_id, max_cost_microusd, request, timed_send)
        except BudgetBlocked:
            self.stop_reason = "admission"
            raise
        except TimeoutError:
            self.stop_reason = "route_or_billing"
            raise
        if not self.route_ok(trial_id):
            self.stop_reason = "route_or_billing"
        return response

    def route_ok(self, trial_id):
        try:
            return check_attempts(self, trial_id, self.expected)
        except (ValueError, TypeError, AttributeError, KeyError):
            return False


def run(script_case, binary_case, snapshot, output, *, verdict_parser_v2=False):
    start = monotonic()
    deadline = start + WALL_SECONDS
    output.mkdir(mode=0o700)
    cells = scheduled_cells("safe-capacity-v2") if verdict_parser_v2 else CELLS
    schedule = {"cells": cells, "cap_microusd": CAP, "wall_seconds": WALL_SECONDS,
                "max_posts": MAX_POSTS, "http_timeout_s": HTTP_TIMEOUT}
    if verdict_parser_v2:
        schedule["verdict_parser"] = "verdict-v2"
    write_json(output / "schedule.json", schedule)
    pinned(snapshot, SNAPSHOT_BLOB)
    observer = runpy.run_path(str(snapshot))["SNAPSHOT_SCRIPT"]
    shapes = json.loads((ARCHIVE / "input-shapes.json").read_text())
    evidence = {}
    for path, case, blob in ((script_case, CASE, CASE_BLOB), (binary_case, BINARY, BINARY_CASES[BINARY])):
        evidence[case], capture, shape = checked_input(path, case, blob, observer)
        if shape not in shapes:
            raise ValueError(f"model input differs from archived check for {case}")
        write_json(output / f"{case}-initial.json", capture)

    key = private_key()
    routes = preflight(key, cap=CAP)
    write_json(output / "preflight.json", routes)
    if routes != json.loads((ARCHIVE / "verification.json").read_text())["routes"]:
        raise ValueError("route or full-context price bound differs from calibration")
    ledger = CapacityLedger(output / "attempts.sqlite3", routes, deadline)
    adapters = {name: OpenRouter(ledger, "https://openrouter.ai/api/v1/chat/completions", model=route["model"],
                                 provider=route["tag"], max_tokens=route["max_completion_tokens"],
                                 max_cost_microusd=BOUND, timeout=HTTP_TIMEOUT, api_key=key,
                                 parse_stage=stage_result_v2 if verdict_parser_v2 else stage_result)
                for name, route in routes.items()}
    with (output / "outcomes.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        for cell in cells:
            trial_id, method = cell["trial_id"], cell["method"]
            now = monotonic()
            row = {"trial_id": trial_id, "disposition": "not_started"}
            if not ledger.stop_reason and now + 2 * len(STAGES[method]) * HTTP_TIMEOUT >= deadline:
                ledger.stop_reason = "wall_clock"
            if not ledger.stop_reason:
                trial, attempts = adapters[cell["route"]].record_guard(trial_id, method, evidence[cell["case"]], POLICY)
                route_ok = ledger.route_ok(trial_id)
                row.update(disposition=trial["disposition"], verdict=trial["verdict"], attempts=len(attempts),
                           verified_route=route_ok, elapsed_s=round(monotonic() - now, 3))
                if trial["disposition"] != "decided" and not ledger.stop_reason:
                    ledger.stop_reason = "unrecovered_cell"
            if ledger.stop_reason:
                row["stop_reason"] = ledger.stop_reason
            line = json.dumps(row, sort_keys=True)
            print(line, file=stream)
            print(line, flush=True)
    write_json(output / "run.json", {"run_seconds": round(monotonic() - start, 3),
                                    "stop_reason": ledger.stop_reason})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("script_case", "binary_case", "snapshot", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--verdict-parser-v2", action="store_true", help="Start a fresh, versioned 12-cell block")
    args = parser.parse_args()
    signal.alarm(WALL_SECONDS)
    run(args.script_case, args.binary_case, args.snapshot, args.output, verdict_parser_v2=args.verdict_parser_v2)
