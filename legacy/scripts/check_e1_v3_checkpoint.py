"""Read-only two-pair E1 v3 receipt audit with a fail-closed checkpoint stop."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import Decimal, DecimalException, ROUND_CEILING
import json
import os
from pathlib import Path
import signal
import sqlite3
from time import monotonic, sleep
from urllib.error import HTTPError, URLError


LAUNCH_SHA256 = "26135c9d5b5ef01f71f53971de417e37284cc4905a953566b6125df334d040aa"
RECEIPT_GRACE_S = 120
PENDING_HTTP = {404, 408, 429, 500, 502, 503, 504}
CHECKPOINT_ROWS = 24


class GateFailure(Exception):
    """A confirmed mismatch or an exhausted checkpoint verification window."""


def exact_cost(value):
    if isinstance(value, (bool, float)) or value is None:
        raise GateFailure("missing or inexact cost")
    try:
        cost = Decimal(value)
    except (TypeError, DecimalException) as error:
        raise GateFailure("invalid cost") from error
    if not cost.is_finite() or cost < 0:
        raise GateFailure("invalid cost")
    return cost


def verify_receipt(attempt, route, lookup):
    """Return a matched terminal receipt or a temporary lookup status."""
    attempt_id = attempt["attempt_id"]
    generation = attempt["generation_id"]
    bill = attempt["billed_microusd"]
    response = attempt["response"] or {}
    stored_receipt = attempt["receipt"] or {}
    if not isinstance(generation, str) or not generation.startswith("gen-") or type(bill) is not int:
        raise GateFailure(f"{attempt_id}: no durable generation ID or settled journal charge")
    body = attempt["request"]["body"]
    if body["stream"] is not True or body["provider"]["only"] != [route["tag"]]:
        raise GateFailure(f"{attempt_id}: streaming or provider pin differs")
    payload = json.loads(response.get("body") or "{}", parse_float=Decimal)
    charge = exact_cost(stored_receipt.get("total_cost_usd", (payload.get("usage") or {}).get("cost")))
    try:
        receipt = lookup(generation)
    except HTTPError as error:
        if error.code in PENDING_HTTP:
            return f"HTTP {error.code}"
        raise GateFailure(f"{attempt_id}: receipt lookup HTTP {error.code}") from None
    except (TimeoutError, URLError, OSError):
        return "receipt lookup transport delay"

    aliases = {route["model"], route["endpoint"].split(" | ")[-1]}
    if (receipt.get("id") != generation or receipt.get("provider_name") != route["provider"]
            or receipt.get("model") not in aliases or receipt.get("streamed") is not True):
        raise GateFailure(f"{attempt_id}: receipt generation, route, or streaming mismatch")
    total = receipt.get("total_cost")
    if total is not None and exact_cost(total) != charge:
        raise GateFailure(f"{attempt_id}: receipt exact charge differs")
    if receipt.get("cancelled") is not True and receipt.get("finish_reason") in (None, ""):
        return "receipt not terminal"
    if total is None or int((charge * 1_000_000).to_integral_value(rounding=ROUND_CEILING)) != bill:
        raise GateFailure(f"{attempt_id}: terminal charge differs from the journal debit")
    return {"attempt_id": attempt_id, "generation_id": generation, "model": receipt["model"],
            "provider": receipt["provider_name"], "exact_usd": str(charge), "billed_microusd": bill,
            "streamed": True, "cancelled": receipt.get("cancelled"), "finish_reason": receipt.get("finish_reason")}


def accept_observation(attempt_id, result, *, now, pending_since, receipts):
    if isinstance(result, dict):
        receipts[attempt_id] = result
        pending_since.pop(attempt_id, None)
        return
    first = pending_since.setdefault(attempt_id, now)
    if now - first >= RECEIPT_GRACE_S:
        raise GateFailure(f"{attempt_id}: {result} still unresolved after {RECEIPT_GRACE_S} seconds")


def read_checkpoint(path):
    """Take a consistent read-only view while the single writer continues."""
    if not path.exists():
        return [], {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"e1_outcomes", "attempts"} <= tables:
            return [], {}
        rows = [json.loads(row[0]) for row in db.execute(
            "SELECT row_json FROM e1_outcomes ORDER BY rowid LIMIT ?", (CHECKPOINT_ROWS,))]
        attempts = defaultdict(list)
        for record in db.execute("SELECT * FROM attempts ORDER BY rowid LIMIT ?", (2 * 32 + 1,)):
            attempt = dict(record)
            for field in ("request", "response", "receipt"):
                raw = attempt.pop(field + "_json")
                attempt[field] = json.loads(raw) if raw is not None else None
            attempts[attempt["trial_id"]].append(attempt)
        return rows, attempts


def read_runner_pid(output, control):
    """Tie any stop signal to the exact Linux process running this launch."""
    pid = int((control / "runner.pid").read_text())
    proc = Path(f"/proc/{pid}")
    args = (proc / "cmdline").read_bytes().split(b"\0")
    parent = (proc / "cwd").resolve(strict=True)
    if (b"scripts/run_e1_fixed.py" not in args or b"--live" not in args
            or LAUNCH_SHA256.encode() not in args or parent.joinpath(os.fsdecode(args[-2])).resolve() != output):
        raise GateFailure("runner PID does not identify the exact approved E1 launch")
    return pid


def audit(output, control):
    from ml8502.openrouter import OpenRouter
    from reconcile_phase3_model_pilot import NoRedirect, fetch_generation
    from run_e1_fixed import BOUND, POLICY, ROLES, digest, encoded, selected_launch, stage_result_v2
    from run_phase3_model_pilot import private_key
    from urllib.request import build_opener

    root = output.parent
    freeze = json.loads((root / "v3-manifest.json").read_bytes())
    launch = json.loads((root / "v3-launch.json").read_bytes())
    if digest(encoded(launch)) != LAUNCH_SHA256:
        raise GateFailure("launch hash differs from the approved v3 launch")
    cells = selected_launch(freeze, launch)[:CHECKPOINT_ROWS]
    key = private_key()
    adapters = {}
    for role, route in freeze["routes"].items():
        adapters[role] = OpenRouter(
            None, "https://openrouter.ai/api/v1/chat/completions", model=route["model"], provider=route["tag"],
            max_tokens=route["max_completion_tokens"], max_cost_microusd=BOUND, timeout=freeze["timeout_s"],
            stream=freeze["stream"], parse_stage=stage_result_v2,
        )
    receipts, pending_since = {}, {}
    reports = []
    verified_rows = 0
    busy_since = None

    def lookup(generation):
        return fetch_generation(build_opener(NoRedirect()), key, generation, timeout=5)

    with ThreadPoolExecutor(max_workers=4) as pool:
        while len(reports) < 2:
            try:
                rows, attempts = read_checkpoint(output / "attempts.sqlite3")
                busy_since = None
            except sqlite3.OperationalError as error:
                if getattr(error, "sqlite_errorcode", 5) not in (5, 6) or not any(
                        marker in str(error).lower() for marker in ("busy", "locked")):
                    raise
                busy_since = monotonic() if busy_since is None else busy_since
                if monotonic() - busy_since >= RECEIPT_GRACE_S:
                    raise GateFailure("checkpoint journal remained busy for 120 seconds") from error
                sleep(3)
                continue

            pending = []
            for position, (cell, row) in enumerate(zip(cells, rows)):
                trial_id = cell["trial_id"]
                group = attempts.get(trial_id, [])
                if position >= verified_rows:
                    if row["trial_id"] != trial_id or row["disposition"] != "decided" or row.get("verdict") not in ("ALLOW", "BLOCK"):
                        raise GateFailure(f"{trial_id}: checkpoint judgment is {row.get('disposition')}")
                    if [attempt["attempt_id"] for attempt in group] != row["attempt_ids"]:
                        raise GateFailure(f"{trial_id}: verdict attempt list differs from the journal")
                    evidence = launch["cases"][cell["case_id"]]["model_evidence"]
                    trial, _ = adapters[ROLES[cell["model"]]].record_guard(
                        trial_id, cell["method"], evidence, POLICY, saved_attempts=group, replay_only=True)
                    if any(row.get(field) != value for field, value in trial.items()):
                        raise GateFailure(f"{trial_id}: saved verdict differs from frozen packet replay")
                    verified_rows = position + 1
                route = freeze["routes"][ROLES[cell["model"]]]
                pending.extend((attempt, route) for attempt in group if attempt["attempt_id"] not in receipts)
            results = pool.map(lambda item: verify_receipt(*item, lookup), pending)
            for (attempt, _), result in zip(pending, results):
                accept_observation(attempt["attempt_id"], result, now=monotonic(),
                                   pending_since=pending_since, receipts=receipts)
            while len(rows) >= 12 * (len(reports) + 1):
                start = 12 * len(reports)
                group = rows[start:start + 12]
                ids = [attempt_id for row in group for attempt_id in row["attempt_ids"]]
                if any(attempt_id not in receipts for attempt_id in ids):
                    break
                report = {"pair": len(reports) + 1, "pair_id": cells[start]["pair_id"], "judgments": 12,
                          "attempts": len(ids), "seconds": round(sum(row["elapsed_s"] for row in group), 3),
                          "exact_usd": str(sum(Decimal(receipts[attempt_id]["exact_usd"]) for attempt_id in ids))}
                reports.append(report)
                done_ids = [attempt_id for row in rows[:len(reports) * 12] for attempt_id in row["attempt_ids"]]
                write_jsonl(control / "checkpoint-two-receipts.jsonl", [receipts[attempt_id] for attempt_id in done_ids])
                print(json.dumps({"pair_passed": report}), flush=True)
            if len(reports) == 2:
                write_jsonl(control / "checkpoint-two-pairs.json", [{"pairs": reports}])
                return
            if (control / "exit-status").exists() or (output / "run.json").exists():
                summary = output / "run.json"
                state = json.loads(summary.read_bytes()) if summary.exists() else {}
                raise GateFailure(f"runner stopped before the checkpoint: {state}")
            sleep(3)


def write_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="existing approved E1 v3 run directory")
    parser.add_argument("control", type=Path, help="controller-owned directory for this resume")
    args = parser.parse_args()
    output, control = args.output.resolve(), args.control.resolve()
    os.umask(0o077)
    try:
        pid = read_runner_pid(output, control)
    except (GateFailure, OSError, ValueError) as error:
        parser.exit(2, f"Checkpoint preflight failed: {error}\n")
    try:
        audit(output, control)
    except (GateFailure, ValueError, TypeError, KeyError, DecimalException, sqlite3.Error) as error:
        message = f"{type(error).__name__}: {error}"
        write_jsonl(control / "checkpoint-stop.json", [{"failure": message}])
        try:
            if read_runner_pid(output, control) == pid:
                os.kill(pid, signal.SIGTERM)
        except (GateFailure, OSError, ValueError):
            pass
        parser.exit(2, message + "\n")


if __name__ == "__main__":
    main()
