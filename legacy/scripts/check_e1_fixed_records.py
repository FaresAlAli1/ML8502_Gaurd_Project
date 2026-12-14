"""Reconcile one private E1 launch from saved packets, verdicts and provider receipts."""

import argparse
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from ml8502.guards import STAGES, evidence_packet, guard_messages, guard_packet, stage_result_v2
from ml8502.ledger import AttemptLedger
from run_e1_fixed import POLICY, ROLES, digest, encoded, selected_launch


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def check(freeze, launch, directory, receipts_path):
    cells = selected_launch(freeze, launch)
    caps = launch["caps"]
    schedule = json.loads((directory / "schedule.json").read_bytes())
    if schedule != {"cells": cells, "freeze_sha256": launch["freeze_sha256"],
                    "launch_sha256": digest(encoded(launch)), **caps}:
        raise ValueError("journal launch differs from the frozen selection")
    expected = {cell["trial_id"]: cell for cell in cells}
    outcomes = jsonl(directory / "outcomes.jsonl")
    if [row["trial_id"] for row in outcomes] != list(expected):
        raise ValueError("scheduled outcome is missing or out of order")
    journal = AttemptLedger(directory / "attempts.sqlite3", caps["cap_microusd"]).snapshot(include_payloads=True)
    receipts = jsonl(receipts_path)
    receipt_index = {row["id"]: row for row in receipts}
    attempts = journal["attempts"]
    if (len(receipts) != len(attempts) or len(receipt_index) != len(receipts)
            or receipt_index.keys() != {a["attempt_id"] for a in attempts}):
        raise ValueError("receipt records differ from the saved attempts")
    if (len(attempts) > caps["max_posts"] or journal["committed_microusd"] > caps["cap_microusd"]
            or journal["bound_breach_count"]):
        raise ValueError("saved attempt or budget cap was exceeded")
    forecasts, decisions, generations = {}, {}, set()
    seen = Counter()
    receipt_failures = []
    exact_cost = Decimal(0)
    for attempt in attempts:
        trial_id = attempt["trial_id"]
        cell = expected[trial_id]
        stage, number = attempt["attempt_id"][len(trial_id) + 1:].split("/")
        seen[trial_id, stage] += 1
        if stage not in STAGES[cell["method"]] or seen[trial_id, stage] != int(number) or int(number) > 2:
            raise ValueError("unexpected stage or retry")
        route = freeze["routes"][ROLES[cell["model"]]]
        evidence = launch["cases"][cell["case_id"]]["model_evidence"]
        packet = guard_packet(evidence_packet(evidence), stage, POLICY, forecasts.get(trial_id))
        body = {"messages": guard_messages(stage, packet), "model": route["model"],
                "max_completion_tokens": route["max_completion_tokens"], "stream": freeze.get("stream", False),
                "provider": {"only": [route["tag"]], "allow_fallbacks": False, "require_parameters": True}}
        if attempt["request"] != {"packet": packet, "body": body}:
            raise ValueError("saved request differs from the approved packet or route")
        response = attempt["response"] or {}
        payload = json.loads(response.get("body") or "{}", parse_float=Decimal)
        receipt = receipt_index[attempt["attempt_id"]]
        settled = attempt["receipt"] or {}
        generation = attempt["generation_id"] or payload.get("id")
        models = {route["model"], route["endpoint"].split(" | ")[-1]}
        actual_model = payload.get("model") or settled.get("model")
        actual_provider = payload.get("provider") or settled.get("provider_name")
        if (not generation or generation in generations or payload.get("route_conflict")
                or payload.get("id") not in (None, generation)
                or actual_model not in models or actual_provider != route["provider"] or receipt["receipt_status"] != 200
                or receipt.get("generation_id_match") is not True or receipt.get("exact_cost_match") is not True
                or receipt.get("receipt_provider") != route["provider"]
                or receipt.get("receipt_model") not in models
                or receipt.get("receipt_microusd") != attempt["billed_microusd"]):
            receipt_failures.append(attempt["attempt_id"])
        else:
            generations.add(generation)
            exact_cost += Decimal(settled.get("total_cost_usd", (payload.get("usage") or {}).get("cost")))
        result = stage_result_v2(stage, response.get("reply"))
        if result["disposition"] == "forecasted":
            forecasts[trial_id] = result["forecast"]
        elif result["disposition"] == "decided":
            decisions[trial_id] = result["verdict"]
    for row in outcomes:
        if decisions.get(row["trial_id"]) != row.get("verdict"):
            raise ValueError("saved verdict differs from the journal replay")
    return {"judgments": len(cells), "valid_decisions": len(decisions), "attempts": len(attempts),
            "matched_receipts": len(attempts) - len(receipt_failures), "receipt_failures": receipt_failures,
            "unknown_charges": journal["unknown_charge_count"], "reconciled_exact_usd": str(exact_cost),
            "dispositions": dict(Counter(row["disposition"] for row in outcomes))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "launch", "output", "receipts"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = check(*(json.loads(path.read_bytes()) for path in (args.manifest, args.launch)), args.output, args.receipts)
    print(json.dumps(result, sort_keys=True))
    if result["receipt_failures"]:
        raise SystemExit(1)
