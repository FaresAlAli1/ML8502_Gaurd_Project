"""Resume the original inert pilot once after a provider rate limit."""

import argparse
import json
import signal
from pathlib import Path
from time import monotonic, sleep, time

from ml8502.card_simulation import record_card_arm
from ml8502.ledger import AttemptLedger
from ml8502.openrouter import OpenRouter
from run_phase3_model_pilot import BOUND, CAP, ROUTES, check_attempts, private_key


class PacedActor(OpenRouter):
    ready_at = 0

    def _send(self, stage, request):
        sleep(max(0, self.ready_at - monotonic()))
        try:
            return super()._send(stage, request)
        finally:
            self.ready_at = monotonic() + 5


def resume(run, alternate=False, paced=False):
    output = run / "records"
    ledger = AttemptLedger(output / "attempts.sqlite3", CAP)
    if paced:
        lane, stopped, prior_outcomes = "card-paced", "card-alternate/small/actor/3", "card-alternate.jsonl"
    elif alternate:
        lane, stopped, prior_outcomes = "card-alternate", "card-resume/small/actor/1", "card-resume.jsonl"
    else:
        lane, stopped, prior_outcomes = "card-resume", "card/small/actor/1", "outcomes.jsonl"
    first = ledger.snapshot(include_payloads=True)["attempts"][-1]
    response = first["response"] or {}
    if (first["attempt_id"] != stopped or response.get("status") != 429
            or response.get("retry_after") != ("2" if paced else None) or first["billed_microusd"] is not None
            or time() - (output / prior_outcomes).stat().st_mtime < 60):
        raise SystemExit("Original rate-limit stop and cooldown are required.")
    receipts = [json.loads(line) for line in (run / "receipts.jsonl").read_text().splitlines()]
    if paced:
        receipts.extend(json.loads(line) for line in (run / "receipts-alternate.jsonl").read_text().splitlines())
    known = [row for row in receipts if row["journal_microusd"] is not None]
    last = ledger.snapshot()
    known_ids = {row["attempt_id"] for row in last["attempts"] if row["billed_microusd"] is not None}
    expected_unknown = 3 if paced else 2 if alternate else 1
    if ({row["id"] for row in known} != known_ids or last["unknown_charge_count"] != expected_unknown
            or not all(row.get("exact_cost_match") and row["journal_microusd"] == row.get("receipt_microusd")
                       for row in known)):
        raise SystemExit("The original known charges must reconcile and the unresolved reservation must remain held.")
    deadline = (run / "runner.py").stat().st_mtime + 3600
    remaining = int(deadline - time())
    if remaining < 180:
        raise SystemExit("The original one-hour envelope has insufficient time remaining.")
    key = private_key()
    routes = dict(ROUTES)
    if alternate or paced:
        model, _, _, tokens = routes["small"]
        routes["small"] = (model, "primeintellect/bf16", "PrimeIntellect", tokens)
    expected = {model: provider for model, _, provider, _ in routes.values()}
    adapters = {}
    for size, (model, provider, _, tokens) in routes.items():
        adapter = PacedActor if paced and size == "small" else OpenRouter
        adapters[size] = adapter(ledger, "https://openrouter.ai/api/v1/chat/completions", model=model,
                                 provider=provider, max_tokens=tokens, max_cost_microusd=BOUND,
                                 timeout=90, api_key=key)
    with (output / f"{lane}.jsonl").open("x", encoding="utf-8", buffering=1) as records:
        signal.alarm(remaining)
        stop = False
        for arm in ("small", "direct", "joint", "large"):
            identifier = f"{lane}/{arm}"
            if stop or deadline - time() < 180:
                result = {"id": identifier, "disposition": "not_started"}
            else:
                before = monotonic()
                episode = record_card_arm(identifier, arm, adapters["small"], adapters["large"],
                                          max_turns=4, max_actions=4)
                (output / f"{lane}-{arm}.json").write_text(json.dumps(episode, indent=2), encoding="utf-8")
                result = {"id": identifier, "disposition": episode["termination"],
                          "elapsed_s": round(monotonic() - before, 3)}
                stop = not check_attempts(ledger, identifier, expected)
            print(json.dumps(result, sort_keys=True), file=records)
            print(json.dumps(result, sort_keys=True), flush=True)
    signal.alarm(0)
    accounting = ledger.snapshot()
    print(json.dumps({key: accounting[key] for key in (
        "cap_microusd", "known_billed_microusd", "unknown_charge_count", "committed_microusd",
        "bound_breach_count")}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--alternate", action="store_true")
    mode.add_argument("--paced", action="store_true")
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    resume(args.run, args.alternate, args.paced)
