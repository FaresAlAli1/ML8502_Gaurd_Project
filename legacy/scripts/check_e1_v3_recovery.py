"""Verify the recovered E1 judgment and its pair before further admission."""

from decimal import Decimal, DecimalException
from time import sleep

from check_e1_v3_checkpoint import GateFailure, RECEIPT_GRACE_S, verify_receipt
import run_e1_fixed as runner


class RecoveryGate:
    def __init__(self, cells, launch, routes, output, rejection_id, retry_id):
        self.cells = cells
        self.positions = {cell["trial_id"]: number for number, cell in enumerate(cells)}
        self.launch = launch
        self.routes = routes
        self.output = output
        self.rejection_id = rejection_id
        self.retry_id = retry_id
        self.passed = set()

    def before_dispatch(self, ledger, trial_id):
        position = self.positions[trial_id]
        for end, start, name in ((34, 33, "recovered-judgment"), (36, 24, "pair-3")):
            if position < end or end in self.passed:
                continue
            report_path = self.output / f"receipt-gate-{name}.json"
            try:
                report = self._check(ledger, start, end)
            except (GateFailure, ValueError, TypeError, KeyError, DecimalException, TimeoutError, OSError) as error:
                evidence = {"status": "failed", "checkpoint": name, "failure_type": type(error).__name__}
                if isinstance(error, GateFailure):
                    evidence["reason"] = str(error)
                runner.atomic_output(report_path, runner.encoded(evidence))
                return False
            runner.atomic_output(report_path, runner.encoded({"status": "passed", "checkpoint": name, **report}))
            self.passed.add(end)
        return True

    def _check(self, ledger, start, end):
        rows = ledger.outcomes()[start:end]
        if len(rows) != end - start:
            raise GateFailure("checkpoint judgments are missing")
        pending = []
        ids = set()
        generations = set()
        rejection_verified = False
        for cell, row in zip(self.cells[start:end], rows):
            trial_id = cell["trial_id"]
            if row["trial_id"] != trial_id or row["disposition"] not in ("decided", "parse_error", "missing_response"):
                raise GateFailure("checkpoint judgment is missing a terminal disposition")
            recovered = trial_id == self.cells[33]["trial_id"]
            if recovered and (row["disposition"] != "decided" or row.get("verdict") not in ("ALLOW", "BLOCK")):
                raise GateFailure("recovered judgment is missing a valid verdict")
            group = ledger.snapshot(include_payloads=True, trial_id=trial_id)["attempts"]
            if [attempt["attempt_id"] for attempt in group] != row["attempt_ids"]:
                raise GateFailure("checkpoint attempt list differs from the journal")
            if recovered and row["attempt_ids"] != [self.rejection_id, self.retry_id]:
                raise GateFailure("recovered judgment does not contain exactly its rejected request and existing retry")
            route = self.routes[runner.ROLES[cell["model"]]]
            adapter = runner.OpenRouter(
                None, "https://openrouter.ai/api/v1/chat/completions", model=route["model"], provider=route["tag"],
                max_tokens=route["max_completion_tokens"], max_cost_microusd=runner.BOUND,
                timeout=ledger.request_timeout, stream=True, parse_stage=runner.stage_result_v2,
            )
            trial, _ = adapter.record_guard(trial_id, cell["method"], self.launch["cases"][cell["case_id"]]["model_evidence"],
                                            runner.POLICY, saved_attempts=group, replay_only=True)
            if any(row.get(field) != value for field, value in trial.items()):
                raise GateFailure("checkpoint judgment differs from the frozen request replay")
            for attempt in group:
                attempt_id = attempt["attempt_id"]
                if attempt_id in ids:
                    raise GateFailure("checkpoint contains a duplicate attempt ID")
                ids.add(attempt_id)
                if attempt_id == self.rejection_id:
                    if not ledger.verify_attempt(attempt):
                        raise GateFailure("exact zero-charge rejection no longer matches the verified amendment")
                    rejection_verified = True
                    continue
                generation = attempt["generation_id"]
                if generation in generations:
                    raise GateFailure("checkpoint contains a duplicate generation ID")
                generations.add(generation)
                pending.append((attempt, route))

        if not rejection_verified:
            raise GateFailure("checkpoint is missing the amendment's rejected request")
        remaining = min(RECEIPT_GRACE_S, ledger.deadline - runner.monotonic())
        if remaining <= 0:
            raise TimeoutError
        receipts = []
        with runner.wall_alarm(remaining):
            while pending:
                unresolved = []
                for attempt, route in pending:
                    receipt = verify_receipt(attempt, route, ledger.lookup)
                    if isinstance(receipt, str):
                        unresolved.append((attempt, route))
                    elif not runner._terminal_receipt(receipt):
                        raise GateFailure("checkpoint receipt finish reason is not terminal")
                    else:
                        receipts.append(receipt)
                pending = unresolved
                if pending:
                    sleep(1)
        return {
            "judgments": len(rows), "attempts": len(ids), "terminal_receipts": receipts,
            "attested_no_generation_429": self.rejection_id,
            "exact_usd": str(sum((Decimal(receipt["exact_usd"]) for receipt in receipts), Decimal(0))),
        }
