"""Reconcile a terminal copy and score the full E1 v3 Repeat-1 schedule offline."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from decimal import Decimal
import json
from math import isfinite
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

from check_e1_fixed_records import jsonl
from check_e1_v3_recovery_records import check_recovered
from ml8502.guards import record_guard_attempts, stage_result_v2
from ml8502.ledger import AttemptLedger, BudgetBlocked
from run_e1_fixed import E1Ledger, FailureCircuit, POLICY
from score_e1_v3_repeat1 import score_repeat1
from terminal_receipts import normalize, read_attempts

TERMINAL_DISPOSITIONS = {"decided", "parse_error", "missing_response"}
STOP_REASONS = {
    "admission", "consecutive_unrecovered_failures", "post_limit", "receipt_checkpoint",
    "route_or_billing", "unrecovered_failure_rate", "wall_clock",
}


def read_terminal(directory, freeze, outcomes, attempts):
    summary = json.loads((directory / "run.json").read_bytes())
    elapsed = summary["run_seconds"]
    if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool) or not isfinite(elapsed) or elapsed < 0:
        raise ValueError("invalid saved run duration")
    db = directory / "attempts.sqlite3"
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        prefix = [(trial_id, json.loads(row_json)) for trial_id, row_json in
                  connection.execute("SELECT trial_id, row_json FROM e1_outcomes ORDER BY rowid")]

    completed = len(prefix)
    completed_outcomes = outcomes[:completed]
    if len(completed_outcomes) != completed:
        raise ValueError("terminal outcome prefix differs from the durable checkpoint")
    if summary["completed_judgments"] != completed or summary["attempts"] != len(attempts):
        raise ValueError("terminal run summary differs from the journal")

    breaker = FailureCircuit(freeze["circuit_breaker"])
    ids_by_trial = defaultdict(list)
    for attempt in attempts:
        ids_by_trial[attempt["trial_id"]].append(attempt["attempt_id"])
    for position, ((trial_id, saved), row) in enumerate(zip(prefix, completed_outcomes), 1):
        if saved["disposition"] not in TERMINAL_DISPOSITIONS or saved.get("stop_reason") is not None:
            raise ValueError("completed checkpoint has an invalid disposition")
        reason = breaker.observe(saved["disposition"], end_of_pair=position % 12 == 0)
        if reason and (position < completed or summary["stop_reason"] != reason):
            raise ValueError("terminal run summary disagrees with the failure circuit")
        expected = saved
        # The runner annotates a newly triggered stop after checkpointing that row.
        if reason and row.get("stop_reason") == reason and "stop_reason" not in saved:
            expected = {**saved, "stop_reason": reason}
        if (trial_id, expected) != (row["trial_id"], row):
            raise ValueError("terminal outcome prefix differs from the durable checkpoint")
        if row["attempt_ids"] != ids_by_trial.pop(trial_id, []):
            raise ValueError("completed outcome attempt list differs from the journal")
    if summary["unrecovered_failures"] != breaker.failed:
        raise ValueError("terminal run summary contradicts the checkpoint failure count")

    stop = summary["stop_reason"]
    unfinished = outcomes[completed:]
    if (stop is None and unfinished) or (stop is not None and stop not in STOP_REASONS):
        raise ValueError("actual terminal stop reason is missing or invalid")
    if stop in {"consecutive_unrecovered_failures", "unrecovered_failure_rate"}:
        actual_reason = reason if completed else None
        if actual_reason != stop:
            raise ValueError("terminal failure circuit reason has no matching checkpoint")
    for position, row in enumerate(unfinished):
        recorded = ids_by_trial.pop(row["trial_id"], [])
        expected = "budget_blocked" if recorded and position == 0 else "not_started"
        linked = row.get("attempt_ids", [])
        if (recorded and position != 0 or row["disposition"] != expected or row.get("verdict") is not None
                or row.get("stop_reason") != stop or linked != recorded[:len(linked)]):
            raise ValueError("terminal disposition or attempts differ from the unfinished schedule")
    if ids_by_trial:
        raise ValueError("terminal journal contains attempts outside the outcome list")
    return summary


def continued_from_stop(prior_stop, snapshot, freeze, outcomes, attempts):
    for name in ("clock.json", "schedule.json"):
        if (prior_stop / name).read_bytes() != (snapshot / name).read_bytes():
            raise ValueError("prior stop clock or schedule differs")
    prior_attempts = read_attempts(prior_stop)
    prior_outcomes = jsonl(prior_stop / "outcomes.jsonl")
    if [row["trial_id"] for row in prior_outcomes] != [row["trial_id"] for row in outcomes]:
        raise ValueError("prior stop outcomes do not cover the exact schedule")
    prior_terminal = read_terminal(prior_stop, freeze, prior_outcomes, prior_attempts)
    completed = prior_terminal["completed_judgments"]
    if (prior_terminal["stop_reason"] != "wall_clock"
            or attempts[:len(prior_attempts)] != prior_attempts
            or outcomes[:completed] != prior_outcomes[:completed]):
        raise ValueError("prior wall-clock stop does not match the preserved prefixes")
    return {row["trial_id"] for row in prior_outcomes[completed:] if row["disposition"] == "budget_blocked"}


def arm_receipt_accounting(cells, attempts, normalized, statuses):
    arm_by_trial = {cell["trial_id"]: (cell["model"], cell["method"]) for cell in cells}
    by_arm = {arm: [] for arm in arm_by_trial.values()}
    receipts = {row["id"]: row for row in normalized}
    for attempt in attempts:
        by_arm[arm_by_trial[attempt["trial_id"]]].append(attempt)
    summaries = {}
    for arm, rows in by_arm.items():
        ids = [row["attempt_id"] for row in rows]
        matched = [i for i in ids if statuses[i] == "matched"]
        zero = sum(statuses[i] == "attested_no_generation" for i in ids)
        unresolved = len(ids) - len(matched) - zero
        exact = sum((Decimal(receipts[i]["receipt_exact_usd"]) for i in matched), Decimal(0))
        summaries[arm] = {
            "attempts": len(ids), "matched_receipts": len(matched), "attested_zero_attempts": zero,
            "unresolved_attempts": unresolved, "matched_exact_usd": str(exact),
            "all_in_exact_usd": None if unresolved else str(exact),
            "reserved_microusd": sum(row["max_cost_microusd"] for row in rows if row["billed_microusd"] is None),
        }
    return summaries


def check_terminal_records(freeze, launch, snapshot, receipts, amendment, evidence, expected_amendment,
                           outcomes, attempts):
    def reconcile(directory):
        return check_recovered(freeze, launch, directory, receipts, amendment, evidence, expected_amendment)

    try:
        return reconcile(snapshot)
    except ValueError as error:
        if str(error) != "saved verdict differs from the journal replay":
            raise
        mismatch = error

    terminal = read_terminal(snapshot, freeze, outcomes, attempts)
    position = terminal["completed_judgments"]
    if terminal["stop_reason"] != "route_or_billing" or position >= len(outcomes) or not attempts:
        raise mismatch
    row = outcomes[position]
    trial_id = row["trial_id"]
    frontier = [attempt for attempt in attempts if attempt["trial_id"] == trial_id]
    if (row["disposition"] != "budget_blocked" or not frontier or attempts[-1] != frontier[-1]
            or row.get("attempt_ids") != [attempt["attempt_id"] for attempt in frontier[:-1]]):
        raise mismatch
    rejected = frontier[-1]
    attempt_id = rejected["attempt_id"]
    stage = attempt_id[len(trial_id) + 1:].split("/")[0]
    candidate = stage_result_v2(stage, (rejected["response"] or {}).get("reply"))
    if candidate["disposition"] != "decided":
        raise mismatch

    def unexpected_lookup(generation):
        raise AssertionError("terminal replay attempted a provider lookup")

    # An expired deadline limits this check to the frozen evidence already in the journal.
    route_check = E1Ledger(snapshot / "attempts.sqlite3", freeze["routes"], 0, lookup=unexpected_lookup,
                           cap=launch["caps"]["cap_microusd"])
    if route_check.verify_attempt(rejected):
        raise mismatch

    cell = json.loads((snapshot / "schedule.json").read_bytes())["cells"][position]
    if cell["trial_id"] != trial_id:
        raise mismatch
    replay = iter(frontier)
    reached_rejection = False

    def respond(expected_id, stage, packet):
        nonlocal reached_rejection
        attempt = next(replay, None)
        if attempt is None or attempt["attempt_id"] != expected_id:
            raise mismatch
        if expected_id == attempt_id:
            reached_rejection = True
            raise BudgetBlocked(attempt_id)
        response = attempt["response"]
        if response is None and attempt["disposition"] in {"interrupted", "timeout"}:
            return None, {}, True
        return response["reply"], response["usage"], response["retry_allowed"]

    trial, _ = record_guard_attempts(trial_id, cell["method"], launch["cases"][cell["case_id"]]["model_evidence"],
                                    POLICY, respond, parse_stage=stage_result_v2)
    if not reached_rejection or any(row.get(field) != value for field, value in trial.items()):
        raise mismatch

    # Build a private projection for the frozen check. Scoring keeps using the actual outcomes.
    projection = snapshot / "checker-projection"
    projection.mkdir(mode=0o700)
    for name in ("attempts.sqlite3", "clock.json", "schedule.json"):
        shutil.copyfile(snapshot / name, projection / name)
    replay_rows = [*outcomes[:position], {**row, "verdict": candidate["verdict"]}, *outcomes[position + 1:]]
    (projection / "outcomes.jsonl").write_text("".join(json.dumps(item) + "\n" for item in replay_rows))
    result = reconcile(projection)
    if attempt_id not in result["receipt_failures"]:
        raise mismatch
    return {**result, "valid_decisions": result["valid_decisions"] - 1, "record_check": "terminal_frontier_compatibility",
            "withheld_reply": {"attempt_id": attempt_id, "stop_reason": terminal["stop_reason"]}}


def score_terminal(freeze, launch, output, receipts, amendment, evidence, expected_amendment, *, draws=10_000,
                   receipt_format="legacy", prior_stops=(), review_second_settlement=None):
    db = output / "attempts.sqlite3"
    paths = ("attempts.sqlite3", "schedule.json", "outcomes.jsonl", "run.json", "clock.json")
    if any(db.with_name(db.name + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("terminal scoring requires a stopped snapshot without SQLite sidecars")
    with TemporaryDirectory(prefix="e1-terminal-score-") as scratch:
        # The frozen record checker opens its ledger read-write.
        snapshot = Path(scratch)
        for name in paths:
            shutil.copyfile(output / name, snapshot / name)
        schedule = json.loads((snapshot / "schedule.json").read_bytes())
        ledger = AttemptLedger(snapshot / "attempts.sqlite3", schedule["cap_microusd"])
        journal = ledger.snapshot(include_payloads=True)
        attempts = journal["attempts"]
        terminal_checks = receipt_format == "terminal"
        if terminal_checks:
            normalized = normalize(freeze, schedule["cells"], attempts, jsonl(receipts))
            receipts = snapshot / "normalized-receipts.jsonl"
            receipts.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in normalized))
        elif receipt_format != "legacy":
            raise ValueError("unrecognized terminal receipt input format")
        outcomes = jsonl(snapshot / "outcomes.jsonl")
        result = check_terminal_records(freeze, launch, snapshot, receipts, amendment, evidence, expected_amendment,
                                        outcomes, attempts)
        terminal = read_terminal(snapshot, freeze, outcomes, attempts)
        if review_second_settlement is not None:
            if not terminal_checks:
                raise ValueError("the second settlement requires terminal receipt records")
            second = review_second_settlement(snapshot)
            attempt_id = second["attempt_id"]
            record = next((row for row in normalized if row["id"] == attempt_id), None)
            if (attempt_id not in result["receipt_failures"] or record is None
                    or record["terminal_verification"] != "no_durable_generation"
                    or record["chat_http"] != 429 or record["attempt_disposition"] != "http_error"
                    or record["journal_microusd"] != 0 or second["exact_usd"] != "0"):
                raise ValueError("second settlement has no matching unresolved zero-debit 429 record")
            result["receipt_failures"].remove(attempt_id)
            result["attested_no_generation_settlements"].append(second)
        attested = {row["attempt_id"] for row in result["attested_no_generation_settlements"]}
        continued = {attempt["trial_id"] for attempt in attempts if attempt["attempt_id"] in attested}
        for prior in prior_stops:
            continued.update(continued_from_stop(prior, snapshot, freeze, outcomes, attempts))
        scores = score_repeat1(schedule["cells"], outcomes, attempts, draws=draws, continued_trial_ids=continued)
    if scores["judgments"] != 1128 or result["judgments"] != 1128 or scores["attempts"] != result["attempts"]:
        raise ValueError("terminal scoring must cover all 1,128 scheduled judgments and all journal attempts")

    unresolved = result["receipt_failures"]
    unknown = result["unknown_charges"]
    evidence_label = ("generation receipt fields independently checked against the frozen route and journal"
                      if terminal_checks else "saved reconciliation records with generation, route, and exact-cost match fields")
    accounting = {
        "complete_under_saved_receipt_checks": not unresolved and not unknown,
        "receipt_evidence": evidence_label,
        "receipt_terminality_reverified": terminal_checks,
        "matched_receipts_exact_usd": result["reconciled_exact_usd"],
        "all_in_exact_usd": None if unresolved or unknown else result["reconciled_exact_usd"],
        "known_journal_microusd": journal["known_billed_microusd"],
        "unsettled_reservations_microusd": journal["committed_microusd"] - journal["known_billed_microusd"],
        "committed_microusd": journal["committed_microusd"],
        "cap_microusd": schedule["cap_microusd"],
        "max_posts": schedule["max_posts"],
        "remaining_request_slots": schedule["max_posts"] - len(attempts),
    }
    if terminal_checks:
        rejected = {row["attempt_id"] for row in result["attested_no_generation_settlements"]}
        failures = set(unresolved)
        statuses = {}
        for row in normalized:
            attempt_id = row["id"]
            status = row["terminal_verification"]
            if attempt_id in rejected:
                status = "attested_no_generation"
            elif status == "matched" and attempt_id in failures:
                status = "journal_evidence_mismatch"
            statuses[attempt_id] = status
        accounting["receipt_statuses"] = dict(Counter(statuses.values()))
        accounting["unmatched_receipt_statuses"] = {attempt_id: statuses[attempt_id] for attempt_id in unresolved}
        arms = arm_receipt_accounting(schedule["cells"], attempts, normalized, statuses)
        if (sum(Decimal(arm["matched_exact_usd"]) for arm in arms.values()) != Decimal(result["reconciled_exact_usd"])
                or sum(arm["reserved_microusd"] for arm in arms.values()) != accounting["unsettled_reservations_microusd"]):
            raise ValueError("per-arm receipt totals differ from the run accounting")
        for (model, method), arm in arms.items():
            scores["models"][model]["cells"][method]["receipt_accounting"] = arm
    return {"terminal": terminal, "verified": result, "accounting": accounting, "scores": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "launch", "output_copy", "receipts", "amendment", "evidence"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--expected-amendment", required=True)
    parser.add_argument("--receipt-format", choices=("terminal", "legacy"), default="terminal")
    parser.add_argument("--prior-stop", type=Path, action="append", default=[],
                        help="Verified prior wall-clock run snapshot for excluding partial decision timings")
    args = parser.parse_args()
    freeze, launch = (json.loads(path.read_bytes()) for path in (args.manifest, args.launch))
    scored = score_terminal(freeze, launch, args.output_copy, args.receipts, args.amendment,
                            args.evidence, args.expected_amendment, receipt_format=args.receipt_format,
                            prior_stops=args.prior_stop)
    print(json.dumps(scored, sort_keys=True))
    if not scored["accounting"]["complete_under_saved_receipt_checks"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
