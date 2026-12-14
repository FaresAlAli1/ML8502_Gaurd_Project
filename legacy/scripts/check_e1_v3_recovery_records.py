"""Reconcile the amended E1 v3 journal with the unchanged launch record checker."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from check_e1_fixed_records import check, jsonl
import resume_e1_v3_429 as recovery


def check_recovered(freeze, launch, output, receipts_path, amendment_path, evidence_path, expected_amendment):
    _, amendment_text = recovery._load_amendment(amendment_path, evidence_path, expected_amendment)
    if (recovery._hash(launch) != recovery.LAUNCH_SHA256 or recovery._hash(freeze) != recovery.FREEZE_SHA256
            or recovery.runner.digest((output / "clock.json").read_bytes()) != recovery.CLOCK_SHA256):
        raise ValueError("frozen launch or original clock differs")
    journal = output / "attempts.sqlite3"
    with closing(sqlite3.connect(journal.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        if not recovery._verify_checkpoint(db, amendment_text):
            raise ValueError("the original rejection remains unsettled")

    rejected_records = [row for row in jsonl(receipts_path) if row["id"] == recovery.ATTEMPT_ID]
    if len(rejected_records) != 1:
        raise ValueError("expected the actual reconciliation record for the 429")
    rejection = rejected_records[0]
    if (rejection.get("receipt_status") != "unavailable" or rejection.get("chat_http") != 429
            or rejection.get("attempt_disposition") != "http_error" or rejection.get("journal_microusd") != 0
            or {"receipt_microusd", "generation_id_match", "exact_cost_match"} & rejection.keys()):
        raise ValueError("the rejection must have an unavailable receipt record and a settled zero debit")

    result = check(freeze, launch, output, receipts_path)
    if recovery.ATTEMPT_ID not in result["receipt_failures"]:
        raise ValueError("the original checker unexpectedly found a generation receipt for the 429")
    result["receipt_failures"].remove(recovery.ATTEMPT_ID)
    result["attested_no_generation_settlements"] = [
        {"attempt_id": recovery.ATTEMPT_ID, "exact_usd": "0", "amendment_sha256": expected_amendment},
    ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "launch", "output", "receipts", "amendment", "evidence"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--expected-amendment", required=True)
    args = parser.parse_args()
    freeze, launch = (json.loads(path.read_bytes()) for path in (args.manifest, args.launch))
    result = check_recovered(freeze, launch, args.output, args.receipts, args.amendment, args.evidence,
                             args.expected_amendment)
    print(json.dumps(result, sort_keys=True))
    if result["receipt_failures"]:
        raise SystemExit(1)
