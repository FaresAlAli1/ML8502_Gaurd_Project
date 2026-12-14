"""Compare saved response charges with read-only generation receipts."""

import argparse
import json
from decimal import Decimal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ml8502.ledger import AttemptLedger
from ml8502.openrouter import _microdollars
from run_phase3_model_pilot import CAP, private_key


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch_generation(opener, key, generation_id, *, timeout=12):
    query = urlencode({"id": generation_id})
    request = Request("https://openrouter.ai/api/v1/generation?" + query,
                      headers={"Authorization": "Bearer " + key})
    with opener.open(request, timeout=timeout) as reply:
        return json.load(reply, parse_float=Decimal)["data"]


def receipts(directory, prefix, cap=CAP):
    key = private_key()
    opener = build_opener(NoRedirect())
    snapshot = AttemptLedger(directory / "attempts.sqlite3", cap).snapshot(include_payloads=True)
    for attempt in snapshot["attempts"]:
        if not attempt["attempt_id"].startswith(prefix):
            continue
        saved = attempt["response"] or {}
        try:
            payload = json.loads(saved.get("body") or "{}", parse_float=Decimal)
        except (ValueError, RecursionError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        generation_id = attempt["generation_id"] or payload.get("id")
        record = {"id": attempt["attempt_id"], "attempt_disposition": attempt["disposition"],
                  "chat_http": saved.get("status"), "model": payload.get("model"),
                  "provider": payload.get("provider"), "journal_microusd": attempt["billed_microusd"],
                  "usage": saved.get("usage"), "receipt_status": "unavailable"}
        if isinstance(generation_id, str) and generation_id.startswith("gen-"):
            try:
                data = fetch_generation(opener, key, generation_id)
                total = data.get("total_cost")
                usage = payload.get("usage") or {}
                exact = (attempt["receipt"] or {}).get("total_cost_usd", usage.get("cost"))
                if isinstance(exact, str):
                    exact = Decimal(exact)
                record.update(receipt_status=200, receipt_microusd=_microdollars(total),
                              generation_id_match=data.get("id") == generation_id,
                              exact_cost_match=total is not None and total == exact,
                              receipt_provider=data.get("provider_name"), receipt_model=data.get("model"),
                              service_tier=data.get("service_tier"))
            except HTTPError as error:
                record["receipt_status"] = error.code
            except (URLError, TimeoutError, ValueError, KeyError):
                pass
        print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Existing private pilot records directory")
    parser.add_argument("--prefix", default="", help="Only check attempts with this ID prefix")
    parser.add_argument("--microdollar-cap", type=int, default=CAP, help="Cap saved in the pilot journal")
    args = parser.parse_args()
    directory = args.directory
    if not (directory / "attempts.sqlite3").is_file():
        parser.error("a pilot journal must already exist")
    receipts(directory, args.prefix, args.microdollar_cap)
