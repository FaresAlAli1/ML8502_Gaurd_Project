"""Collect or verify minimal terminal OpenRouter generation receipts for a stopped E1 journal."""

import argparse
from contextlib import closing
from decimal import Decimal, DecimalException
import json
from pathlib import Path
import sqlite3
from urllib.error import HTTPError, URLError

from check_e1_v3_checkpoint import GateFailure, PENDING_HTTP, exact_cost, verify_receipt
from ml8502.openrouter import _microdollars
from reconcile_phase3_model_pilot import NoRedirect, build_opener, fetch_generation
from run_e1_fixed import ROLES, _terminal_receipt, private_key

RECEIPT_FIELDS = ("id", "model", "provider_name", "streamed", "finish_reason", "cancelled", "total_cost")


def read_attempts(directory):
    journal = directory / "attempts.sqlite3"
    if any(journal.with_name(journal.name + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("terminal receipt review requires a quiescent SQLite snapshot")
    with closing(sqlite3.connect(journal.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        attempts = [dict(row) for row in connection.execute("SELECT * FROM attempts ORDER BY rowid")]
    summary = json.loads((directory / "run.json").read_bytes())
    if summary["attempts"] != len(attempts):
        raise ValueError("run summary and terminal database attempt counts differ")
    for attempt in attempts:
        for field in ("request", "response", "receipt"):
            raw = attempt.pop(field + "_json")
            attempt[field] = json.loads(raw) if raw is not None else None
    return attempts


def durable_generation(attempt):
    generation = attempt["generation_id"]
    return generation if isinstance(generation, str) and generation.startswith("gen-") else None


def collect(attempts, lookup, *, prior=()):
    """Fetch a minimal evidence record once per distinct durable generation ID."""
    ids = dict.fromkeys(generation for attempt in attempts if (generation := durable_generation(attempt)))
    cached = index_receipts(prior, ids)
    for generation in ids:
        if generation in cached:
            yield cached[generation]
            continue
        row = {"generation_id": generation}
        try:
            receipt = lookup(generation)
            if not isinstance(receipt, dict):
                raise ValueError("invalid receipt")
            data = {field: receipt.get(field) for field in RECEIPT_FIELDS}
            cost = data["total_cost"]
            if isinstance(cost, Decimal):
                data["total_cost"] = str(cost)
            if any(value is not None and type(value) not in (str, int, bool) for value in data.values()):
                raise ValueError("unexpected receipt field")
            row.update(status="ok", http=200, receipt=data)
        except HTTPError as error:
            row.update(status="http_error", http=error.code)
        except (TimeoutError, URLError, OSError):
            row.update(status="transport_error")
        except (ValueError, KeyError, DecimalException):
            row.update(status="invalid_response")
        yield row


def index_receipts(rows, generations):
    indexed = {}
    for row in rows:
        generation = row["generation_id"]
        if generation not in generations or generation in indexed:
            raise ValueError("duplicate or foreign receipt generation lookup")
        if row.get("status") not in {"ok", "http_error", "transport_error", "invalid_response"}:
            raise ValueError("unknown terminal receipt lookup disposition")
        indexed[generation] = row
    return indexed


def normalized_record(attempt, route, by_generation):
    generation = durable_generation(attempt)
    response = attempt["response"] or {}
    record = {
        "id": attempt["attempt_id"],
        "attempt_disposition": attempt["disposition"],
        "chat_http": response.get("status"),
        "journal_microusd": attempt["billed_microusd"],
        "receipt_status": "unavailable",
    }
    if generation is None:
        return {**record, "terminal_verification": "no_durable_generation"}
    lookup = by_generation.get(generation)
    if lookup is None:
        return {**record, "terminal_verification": "not_collected"}
    if lookup["status"] != "ok":
        pending = lookup["status"] == "transport_error" or lookup.get("http") in PENDING_HTTP
        return {**record, "terminal_verification": "pending" if pending else "lookup_failed"}
    if lookup.get("http") != 200 or not isinstance(lookup.get("receipt"), dict):
        return {**record, "terminal_verification": "lookup_failed"}
    receipt = lookup["receipt"]
    if receipt.get("id") != generation:
        return {**record, "terminal_verification": "mismatch"}
    if (receipt.get("provider_name") != route["provider"]
            or receipt.get("model") not in (route["model"], route["endpoint"].split(" | ")[-1])
            or receipt.get("streamed") is not True):
        return {**record, "terminal_verification": "mismatch"}
    if receipt.get("cancelled") is not True and not receipt.get("finish_reason"):
        return {**record, "terminal_verification": "pending"}
    if not _terminal_receipt(receipt):
        return {**record, "terminal_verification": "mismatch"}
    if receipt.get("total_cost") is None:
        return {**record, "terminal_verification": "pending"}
    if attempt["billed_microusd"] is None:
        return {**record, "terminal_verification": "journal_charge_unknown"}
    try:
        exact = exact_cost(receipt["total_cost"])
        payload = json.loads(response.get("body") or "{}", parse_float=Decimal)
        saved_exact = (payload.get("usage") or {}).get("cost")
        if (payload.get("id") not in (None, generation) or payload.get("route_conflict")
                or saved_exact is not None and exact_cost(saved_exact) != exact
                or _microdollars(exact) != attempt["billed_microusd"]):
            raise GateFailure("saved response or rounded debit differs")
        result = verify_receipt(attempt, route, lambda generation_id: receipt)
    except (GateFailure, ValueError, TypeError, KeyError, DecimalException):
        return {**record, "terminal_verification": "mismatch"}
    if not isinstance(result, dict):
        return {**record, "terminal_verification": "pending"}
    return {
        **record, "terminal_verification": "matched", "receipt_status": 200,
        "receipt_microusd": result["billed_microusd"], "receipt_exact_usd": result["exact_usd"],
        "generation_id_match": True, "exact_cost_match": True,
        "receipt_provider": result["provider"], "receipt_model": result["model"],
    }


def normalize(freeze, cells, attempts, lookups):
    generations = {generation for attempt in attempts if (generation := durable_generation(attempt))}
    indexed = index_receipts(lookups, generations)
    routes = {cell["trial_id"]: freeze["routes"][ROLES[cell["model"]]] for cell in cells}
    return [normalized_record(attempt, routes[attempt["trial_id"]], indexed) for attempt in attempts]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("terminal_directory", type=Path)
    parser.add_argument("--prior", type=Path, help="Optional JSONL observations to reuse without another GET for cached IDs")
    args = parser.parse_args()
    attempts = read_attempts(args.terminal_directory)
    prior = []
    if args.prior is not None:
        with args.prior.open() as stream:
            prior = [json.loads(line) for line in stream]
    key = private_key()
    opener = build_opener(NoRedirect())
    lookup = lambda generation: fetch_generation(opener, key, generation, timeout=4)
    for row in collect(attempts, lookup, prior=prior):
        print(json.dumps(row, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
