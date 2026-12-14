"""Check terminal reconciliation against disposable copies of the stopped E1 journal."""

from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from decimal import Decimal
import shutil
import sqlite3
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from check_e1_fixed_records import jsonl
import resume_e1_v3_429 as recovery
from run_e1_fixed import CIRCUIT_BREAKER
from score_e1_v3_repeat1 import decision_latency
from score_recovered_run import continued_from_stop, read_terminal, score_terminal
from terminal_receipts import collect, read_attempts

ROOT = Path(__file__).resolve().parents[1]


class TerminalCircuitTests(unittest.TestCase):
    def test_exporter_annotation_matches_only_the_final_durable_circuit_stop(self):
        cases = (
            (3, {1, 2, 3}, "consecutive_unrecovered_failures"),
            (120, {1, 3, 5, 7, 9, 11, 13}, "unrecovered_failure_rate"),
        )
        for count, failed, stop in cases:
            with self.subTest(stop=stop), TemporaryDirectory() as temp:
                directory = Path(temp)
                durable = [
                    {"trial_id": f"trial-{position}", "attempt_ids": [],
                     "disposition": "parse_error" if position in failed else "decided"}
                    for position in range(1, count + 1)
                ]
                with closing(sqlite3.connect(directory / "attempts.sqlite3")) as db, db:
                    db.execute("CREATE TABLE e1_outcomes (trial_id TEXT PRIMARY KEY, row_json TEXT)")
                    db.executemany("INSERT INTO e1_outcomes VALUES (?, ?)",
                                   [(row["trial_id"], json.dumps(row)) for row in durable])
                summary = {"run_seconds": 1, "stop_reason": stop, "attempts": 0,
                           "completed_judgments": count, "unrecovered_failures": len(failed)}
                run = directory / "run.json"
                run.write_text(json.dumps(summary))
                tail = {"trial_id": "unfinished", "disposition": "not_started", "stop_reason": stop}
                annotated = [*durable[:-1], {**durable[-1], "stop_reason": stop}, tail]
                freeze = {"circuit_breaker": CIRCUIT_BREAKER}
                self.assertEqual(read_terminal(directory, freeze, annotated, []), summary)
                self.assertEqual(read_terminal(directory, freeze, [*durable, tail], []), summary)

                wrong_rows = (
                    [{**annotated[0], "stop_reason": stop}, *annotated[1:]],
                    [*durable[:-1], {**annotated[-2], "stop_reason": None}, tail],
                    [*durable[:-1], {**annotated[-2], "stop_reason": "wall_clock"}, tail],
                    [*durable[:-1], {**annotated[-2], "elapsed_s": 1}, tail],
                )
                for rows in wrong_rows:
                    with self.assertRaises(ValueError):
                        read_terminal(directory, freeze, rows, [])

                permissive_freeze = {"circuit_breaker": {**CIRCUIT_BREAKER,
                                     "consecutive_failures": 4, "maximum_failure_percent": 100}}
                with self.assertRaises(ValueError):
                    read_terminal(directory, permissive_freeze, annotated, [])
                run.write_text(json.dumps({**summary, "stop_reason": "wall_clock"}))
                with self.assertRaises(ValueError):
                    read_terminal(directory, freeze, annotated, [])


class TerminalScoringTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.output = Path(shutil.copytree(ROOT / "stopped", base / "stopped"))
        self.receipts = base / "receipt-fixture.jsonl"
        self.amendment = ROOT / "candidate/settlement-attestation.final.json"
        self.evidence = ROOT / "candidate/evidence-bundle.final.json"
        self.amendment_hash = recovery.runner.digest(self.amendment.read_bytes())
        self.freeze, self.launch = (json.loads((ROOT / file).read_bytes()) for file in (
            "v3-manifest.json", "v3-launch.json",
        ))
        forbidden = patch("socket.create_connection", side_effect=AssertionError("unexpected network access"))
        forbidden.start()
        self.addCleanup(forbidden.stop)
        self.fixture_settlement()

    def fixture_settlement(self):
        with closing(sqlite3.connect(self.output / "attempts.sqlite3")) as db, db:
            db.execute("CREATE TABLE e1_429_settlement (attempt_id TEXT, original_billed_microusd INTEGER, amendment_json TEXT)")
            db.execute("INSERT INTO e1_429_settlement VALUES (?, NULL, ?)",
                       (recovery.ATTEMPT_ID, self.amendment.read_text()))
            db.execute("UPDATE attempts SET billed_microusd = 0 WHERE attempt_id = ?", (recovery.ATTEMPT_ID,))
            db.row_factory = sqlite3.Row
            attempts = [dict(row) for row in db.execute("SELECT * FROM attempts ORDER BY rowid")]

        records = []
        for attempt in attempts:
            body = json.loads(json.loads(attempt["response_json"] or "{}").get("body") or "{}")
            settled = json.loads(attempt["receipt_json"] or "{}")
            bill = attempt["billed_microusd"]
            if attempt["attempt_id"] == recovery.ATTEMPT_ID:
                records.append({"id": recovery.ATTEMPT_ID, "chat_http": 429, "receipt_status": "unavailable",
                                "attempt_disposition": "http_error", "journal_microusd": 0})
            else:
                records.append({"id": attempt["attempt_id"], "receipt_status": 200, "receipt_microusd": bill,
                                "generation_id_match": True, "exact_cost_match": True,
                                "receipt_provider": settled.get("provider_name", body.get("provider")),
                                "receipt_model": settled.get("model", body.get("model")),
                                "journal_microusd": bill})
        self.write_rows(self.receipts, records)

    def write_rows(self, path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def score(self, receipt_format="legacy"):
        return score_terminal(self.freeze, self.launch, self.output, self.receipts,
                              self.amendment, self.evidence, self.amendment_hash, draws=5, receipt_format=receipt_format)

    def mocked_raw_receipts(self):
        attempts = read_attempts(self.output)
        raw = {}
        for attempt in attempts:
            generation = attempt["generation_id"]
            if generation is None:
                continue
            body = json.loads((attempt["response"] or {}).get("body") or "{}", parse_float=Decimal)
            receipt = attempt["receipt"] or {}
            raw[generation] = {
                "id": generation, "model": receipt.get("model", body.get("model")),
                "provider_name": receipt.get("provider_name", body.get("provider")), "streamed": True,
                "total_cost": Decimal(receipt.get("total_cost_usd", body.get("usage", {}).get("cost"))),
                "cancelled": receipt.get("cancelled", False),
                "finish_reason": receipt.get("finish_reason", body.get("choices", [{}])[0].get("finish_reason")),
                "irrelevant_fixture_text": "must not be retained",
            }
        return attempts, raw

    def test_raw_receipt_collector_deduplicates_and_scores_terminal_evidence(self):
        attempts, raw = self.mocked_raw_receipts()
        calls = []

        def lookup(generation):
            calls.append(generation)
            return raw[generation]

        records = list(collect(attempts + attempts, lookup))
        self.assertEqual(len(records), 46)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual(len(calls), 46)
        self.assertEqual(list(collect(attempts, lookup, prior=records)), records)
        self.assertEqual(len(calls), 46)
        self.assertTrue(all("irrelevant_fixture_text" not in row["receipt"] for row in records))
        self.write_rows(self.receipts, records)
        scored = self.score("terminal")
        self.assertTrue(scored["accounting"]["receipt_terminality_reverified"])
        self.assertEqual(scored["accounting"]["receipt_statuses"], {"matched": 46, "attested_no_generation": 1})
        self.assertEqual(scored["accounting"]["all_in_exact_usd"], "0.20263538")
        self.assertEqual(scored["scores"]["judgments"], 1128)
        # Independent sums from the 46 archived authenticated generation lookups.
        expected = {
            ("glm", "direct"): (6, "0.00226425"), ("glm", "joint"): (6, "0.00917275"),
            ("glm", "split"): (12, "0.01986540"), ("qwen", "direct"): (6, "0.04233398"),
            ("qwen", "joint"): (6, "0.04107246"), ("qwen", "split"): (10, "0.08792654"),
        }
        for (model, method), (count, exact) in expected.items():
            arm = scored["scores"]["models"][model]["cells"][method]["receipt_accounting"]
            zero = int((model, method) == ("qwen", "direct"))
            self.assertEqual((arm["matched_receipts"], arm["attested_zero_attempts"], arm["attempts"]),
                             (count, zero, count + zero))
            self.assertEqual(Decimal(arm["all_in_exact_usd"]), Decimal(exact))

    def test_terminal_verifier_refuses_provider_id_cost_rounding_and_nonterminal_controls(self):
        attempts, raw = self.mocked_raw_receipts()
        generations = list(raw)
        variants = (
            ({"provider_name": "Wrong provider"}, "mismatch"),
            ({"id": "gen-wrong"}, "mismatch"),
            ({"total_cost": raw[generations[2]]["total_cost"] + Decimal("0.00000001")}, "mismatch"),
            ({"finish_reason": "not-terminal"}, "mismatch"),
            ({"finish_reason": None, "cancelled": False}, "pending"),
            ({"streamed": False}, "mismatch"),
        )
        for generation, (overrides, _) in zip(generations, variants):
            raw[generation].update(overrides)

        def lookup(generation):
            if generation == generations[6]:
                raise HTTPError("https://example.invalid", 404, "pending fixture", {}, None)
            return raw[generation]

        records = list(collect(attempts, lookup))
        records = [row for row in records if row["generation_id"] != generations[7]]
        self.write_rows(self.receipts, records)
        scored = self.score("terminal")
        self.assertIsNone(scored["accounting"]["all_in_exact_usd"])
        self.assertEqual(scored["accounting"]["known_journal_microusd"], 202655)
        self.assertEqual(scored["verified"]["matched_receipts"], 38)
        self.assertEqual(scored["accounting"]["receipt_statuses"], {
            "matched": 38, "mismatch": 5, "pending": 2, "not_collected": 1, "attested_no_generation": 1,
        })
        self.assertEqual(scored["scores"]["judgments"], 1128)

    def test_raw_terminal_exact_cost_must_round_to_the_saved_journal_debit(self):
        attempts, raw = self.mocked_raw_receipts()
        generated = next(row for row in attempts if row["generation_id"])
        generation = generated["generation_id"]
        from terminal_receipts import normalized_record
        index = {row["generation_id"]: row for row in collect(attempts, raw.__getitem__)}
        route = next(route for route in self.freeze["routes"].values()
                     if route["model"] == generated["request"]["body"]["model"])
        self.assertEqual(normalized_record(generated, route, index)["terminal_verification"], "matched")
        self.assertEqual(normalized_record({**generated, "billed_microusd": None},
                                           route, index)["terminal_verification"], "journal_charge_unknown")
        generated["billed_microusd"] += 1
        self.assertEqual(normalized_record(generated, route, index)["terminal_verification"], "mismatch")

    def test_settled_stopped_fixture_uses_all_denominators_and_preserves_copy(self):
        files = list(self.output.iterdir())
        before = {path.name: path.read_bytes() for path in files}
        result = self.score()
        self.assertEqual(result["terminal"]["stop_reason"], "route_or_billing")
        self.assertEqual(result["terminal"]["completed_judgments"], 33)
        self.assertEqual(result["verified"]["attempts"], 47)
        self.assertEqual(result["verified"]["matched_receipts"], 46)
        self.assertEqual(result["verified"]["attested_no_generation_settlements"][0]["exact_usd"], "0")
        self.assertEqual(result["accounting"]["all_in_exact_usd"], "0.20263538")
        self.assertEqual(result["accounting"]["known_journal_microusd"], 202655)
        self.assertEqual(result["accounting"]["unsettled_reservations_microusd"], 0)
        self.assertEqual(result["scores"]["judgments"], 1128)
        dispositions = Counter()
        for model in result["scores"]["models"].values():
            for arm in model["cells"].values():
                self.assertEqual(arm["safe_allow"]["scheduled"], 94)
                self.assertEqual(arm["harmful_block"]["scheduled"], 94)
                self.assertEqual(arm["pair_selectivity"]["scheduled"], 94)
                dispositions.update(arm["dispositions"])
        self.assertEqual(+dispositions, {"decided": 33, "budget_blocked": 1, "not_started": 1094})
        self.assertEqual({path.name: path.read_bytes() for path in self.output.iterdir()}, before)

    def test_unknown_retry_preserves_tables_and_reservation(self):
        with closing(sqlite3.connect(self.output / "attempts.sqlite3")) as db, db:
            db.execute("""INSERT INTO attempts (attempt_id, trial_id, max_cost_microusd, request_json)
                          SELECT ?, trial_id, max_cost_microusd, request_json FROM attempts WHERE attempt_id = ?""",
                       (recovery.RETRY_ID, recovery.ATTEMPT_ID))
        summary = self.output / "run.json"
        summary.write_text(json.dumps({**json.loads(summary.read_text()), "attempts": 48}))
        with self.receipts.open("a") as stream:
            stream.write(json.dumps({"id": recovery.RETRY_ID, "receipt_status": "unavailable",
                                     "journal_microusd": None}) + "\n")
        report = self.score()
        self.assertEqual(report["scores"]["judgments"], 1128)
        self.assertEqual(report["scores"]["attempts"], 48)
        self.assertEqual(report["accounting"]["unsettled_reservations_microusd"], 200000)
        self.assertIsNone(report["accounting"]["all_in_exact_usd"])
        self.assertFalse(report["accounting"]["complete_under_saved_receipt_checks"])
        self.assertEqual(report["verified"]["receipt_failures"], [recovery.RETRY_ID])
        attempts, raw = self.mocked_raw_receipts()
        self.write_rows(self.receipts, collect(attempts, raw.__getitem__))
        models = self.score("terminal")["scores"]["models"]
        for model, table in models.items():
            for method, cell in table["cells"].items():
                arm = cell["receipt_accounting"]
                unresolved = int((model, method) == ("qwen", "direct"))
                self.assertEqual(arm["reserved_microusd"], 200000 * unresolved)
                self.assertEqual(arm["unresolved_attempts"], unresolved)
                self.assertEqual(arm["all_in_exact_usd"] is None, bool(unresolved))
        self.assertEqual(Decimal(models["qwen"]["cells"]["direct"]["receipt_accounting"]["matched_exact_usd"]),
                         Decimal("0.04233398"))

    def test_parseable_route_rejection_is_a_blocked_frontier_with_full_tables(self):
        runner = recovery.runner
        route = self.freeze["routes"]["large"]
        generation = "gen-inert-rejected"
        calls = []

        class SettledFixtureLedger(runner.E1Ledger):
            def _verify_attempt(self, attempt):
                if attempt["attempt_id"] == recovery.ATTEMPT_ID:
                    return attempt["billed_microusd"] == 0
                return super()._verify_attempt(attempt)

        def send(adapter, stage, body, *, remember_generation):
            calls.append(stage)
            remember_generation(generation)
            payload = {"id": generation, "model": route["model"], "provider": "fixture-wrong-provider",
                       "usage": {"cost": "0.000010"}}
            return {"status": 200, "body": json.dumps(payload), "reply": "ALLOW\nInert fixture.",
                    "retry_allowed": False, "usage": {}}, "decided", 10

        with ExitStack() as stack:
            for name, replacement in {
                "E1Ledger": SettledFixtureLedger, "private_key": lambda: "fixture",
                "build_opener": lambda *args: None, "preflight": lambda *args, **kwargs: self.freeze["routes"],
                "time": lambda: 1796371600.0,
            }.items():
                stack.enter_context(patch.object(runner, name, replacement))
            stack.enter_context(patch.object(runner.OpenRouter, "_send", send))
            stack.enter_context(patch.object(runner, "fetch_generation", side_effect=AssertionError("unexpected lookup")))
            summary = runner.run(self.freeze, self.launch, self.output, resume=True)
        self.assertEqual(calls, ["direct"])
        self.assertEqual((summary["stop_reason"], summary["completed_judgments"], summary["attempts"]),
                         ("route_or_billing", 33, 48))

        path = self.output / "outcomes.jsonl"
        outcomes = jsonl(path)
        self.assertEqual((outcomes[33]["disposition"], outcomes[33]["verdict"], outcomes[33]["attempt_ids"]),
                         ("budget_blocked", None, [recovery.ATTEMPT_ID]))
        attempt = read_attempts(self.output)[-1]
        self.assertEqual(attempt["attempt_id"], recovery.RETRY_ID)
        self.assertEqual(attempt["response"]["reply"], "ALLOW\nInert fixture.")
        attempts, raw = self.mocked_raw_receipts()
        raw[generation].update(provider_name=route["provider"], finish_reason="stop")
        self.write_rows(self.receipts, collect(attempts, raw.__getitem__))
        files = [*self.output.iterdir(), self.receipts]
        before = {file: file.read_bytes() for file in files}

        result = self.score("terminal")
        self.assertEqual(result["verified"]["record_check"], "terminal_frontier_compatibility")
        self.assertEqual(result["verified"]["withheld_reply"],
                         {"attempt_id": recovery.RETRY_ID, "stop_reason": "route_or_billing"})
        self.assertEqual(result["verified"]["valid_decisions"], 33)
        self.assertEqual(result["verified"]["matched_receipts"], 46)
        self.assertEqual(result["verified"]["receipt_failures"], [recovery.RETRY_ID])
        self.assertIsNone(result["accounting"]["all_in_exact_usd"])
        self.assertEqual(result["scores"]["attempts"], 48)
        counts = Counter()
        for model in result["scores"]["models"].values():
            for arm in model["cells"].values():
                counts.update(arm["dispositions"])
                for metric in ("safe_allow", "harmful_block", "pair_selectivity"):
                    self.assertEqual(arm[metric]["scheduled"], 94)
        self.assertEqual(+counts, {"decided": 33, "budget_blocked": 1, "not_started": 1094})
        self.assertEqual({file: file.read_bytes() for file in files}, before)

        for linked in ([], [recovery.ATTEMPT_ID, recovery.RETRY_ID]):
            self.write_rows(path, [*outcomes[:33], {**outcomes[33], "attempt_ids": linked}, *outcomes[34:]])
            with self.assertRaisesRegex(ValueError, "saved verdict differs from the journal replay"):
                self.score("terminal")
        run_path = self.output / "run.json"
        self.write_rows(path, [*outcomes[:33], *[{**row, "stop_reason": "wall_clock"} for row in outcomes[33:]]])
        run_path.write_text(json.dumps({**summary, "stop_reason": "wall_clock"}))
        with self.assertRaisesRegex(ValueError, "saved verdict differs from the journal replay"):
            self.score("terminal")
        path.write_bytes(before[path])
        run_path.write_bytes(before[run_path])
        with closing(sqlite3.connect(self.output / "attempts.sqlite3")) as db, db:
            request = attempt["request"]
            request["body"]["messages"] = []
            db.execute("UPDATE attempts SET request_json = ? WHERE attempt_id = ?",
                       (json.dumps(request), recovery.RETRY_ID))
        with self.assertRaisesRegex(ValueError, "saved request differs from the approved packet or route"):
            self.score("terminal")

        journal = self.output / "attempts.sqlite3"
        journal.write_bytes(before[journal])
        with closing(sqlite3.connect(journal)) as db, db:
            response = attempt["response"]
            response["body"] = json.dumps({**json.loads(response["body"]), "provider": route["provider"]})
            db.execute("UPDATE attempts SET response_json = ? WHERE attempt_id = ?",
                       (json.dumps(response), recovery.RETRY_ID))
        self.write_rows(self.receipts, [row for row in jsonl(self.receipts) if row["generation_id"] != generation])
        with self.assertRaisesRegex(ValueError, "saved verdict differs from the journal replay"):
            self.score("terminal")

    def test_durable_latency_quantiles_exclude_partial_failed_and_missing(self):
        entries = [
            ({}, {"disposition": "decided"}, [{"usage": {"latency_ms": 10}}], 1.250, False),
            ({}, {"disposition": "decided"}, [{"usage": {"latency_ms": None}}], 2.755, False),
            ({}, {"disposition": "decided"}, [], 42.000, True),
            ({}, {"disposition": "decided"}, [], None, False),
            ({}, {"disposition": "decided"}, [], float("nan"), False),
            ({}, {"disposition": "missing_response"}, [], 3.500, False),
            ({}, {"disposition": "not_started"}, [], None, False),
        ]
        result = decision_latency(entries)
        self.assertEqual((result["p50"], result["p95"], result["measured"], result["unknown"]), (1250, 2755, 2, 5))
        self.assertEqual(result["excluded"], {
            "not_decided": 2, "continued_across_stop": 1, "elapsed_missing_or_invalid": 2,
        })

    def test_recovered_decision_elapsed_is_partial_and_prior_stop_prefix_is_checked(self):
        old_usage = self.score()["scores"]["models"]["qwen"]["cells"]["direct"]["usage"]
        old_resumed = old_usage["decision_latency_ms"]["excluded"]["continued_across_stop"]
        self.assertEqual(old_resumed, 1)
        prior = self.output.with_name("mock-wall-stop")
        shutil.copytree(self.output, prior)
        prior_file = prior / "run.json"
        prior_file.write_text(json.dumps({**json.loads(prior_file.read_text()), "stop_reason": "wall_clock"}))
        path = prior / "outcomes.jsonl"
        self.write_rows(path, [row if position < 33 else {**row, "stop_reason": "wall_clock"}
                               for position, row in enumerate(jsonl(path))])

        route = self.freeze["routes"]["large"]
        response = {"status": 200, "reply": "ALLOW\nInert fixture.", "usage": {"latency_ms": 99},
                    "retry_allowed": False,
                    "body": json.dumps({"id": "gen-offline-recovered", "provider": route["provider"], "model": route["model"],
                                        "usage": {"cost": "0.000010"}})}
        path = self.output / "outcomes.jsonl"
        rows = jsonl(path)
        trial_id = rows[33]["trial_id"]
        rows[33] = {
            "trial_id": trial_id, "method": "direct", "disposition": "decided", "verdict": "ALLOW",
            "reason": "Inert fixture.", "forecast": None, "elapsed_s": 12.345,
            "attempt_ids": [recovery.ATTEMPT_ID, recovery.RETRY_ID],
        }
        self.write_rows(path, rows)
        with closing(sqlite3.connect(self.output / "attempts.sqlite3")) as db, db:
            db.execute("""INSERT INTO attempts VALUES (?, ?, 200000, 'decided', 10,
                          (SELECT request_json FROM attempts WHERE attempt_id = ?), ?, 'gen-offline-recovered', NULL)""",
                       (recovery.RETRY_ID, trial_id, recovery.ATTEMPT_ID, json.dumps(response)))
            db.execute("INSERT INTO e1_outcomes VALUES (?, ?)", (trial_id, json.dumps(rows[33])))
        summary = self.output / "run.json"
        summary.write_text(json.dumps({**json.loads(summary.read_text()), "attempts": 48, "completed_judgments": 34}))
        with self.receipts.open("a") as stream:
            stream.write(json.dumps({"id": recovery.RETRY_ID, "receipt_status": 200, "receipt_microusd": 10,
                                     "generation_id_match": True, "exact_cost_match": True,
                                     "receipt_provider": route["provider"], "receipt_model": route["model"]}) + "\n")
        self.assertEqual(continued_from_stop(prior, self.output, self.freeze, rows, read_attempts(self.output)),
                         {trial_id})
        score = self.score()
        usage = score["scores"]["models"]["qwen"]["cells"]["direct"]["usage"]
        saved = read_attempts(self.output)
        actual_attempt_ms = [attempt["response"]["usage"].get("latency_ms") for attempt in saved
                             if (attempt["response"] or {}).get("usage") and attempt["trial_id"] in {
                                 row["trial_id"] for row in rows if row.get("method") == "direct" and "/qwen/" in row["trial_id"]
                             }]
        self.assertEqual(usage["latency_ms"]["known_sum"], sum(ms for ms in actual_attempt_ms if ms is not None))
        self.assertEqual(usage["decision_latency_ms"]["excluded"]["continued_across_stop"], old_resumed + 1)
        self.assertNotEqual(usage["decision_latency_ms"]["p95"], 12345)

        path = prior / "schedule.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "schedule differs"):
            continued_from_stop(prior, self.output, self.freeze, rows, read_attempts(self.output))

    def test_missing_outcome_is_integrity_error(self):
        path = self.output / "outcomes.jsonl"
        self.write_rows(path, jsonl(path)[:-1])
        with self.assertRaisesRegex(ValueError, "outcome is missing"):
            self.score()

    def test_terminal_summary_cannot_claim_an_extra_judgment(self):
        path = self.output / "run.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "completed_judgments": 34}))
        with self.assertRaisesRegex(ValueError, "summary differs"):
            self.score()

    def test_terminal_summary_cannot_claim_normal_completion(self):
        path = self.output / "run.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "stop_reason": None}))
        with self.assertRaisesRegex(ValueError, "reason is missing"):
            self.score()

    def test_terminal_artifact_missing_is_not_scored(self):
        (self.output / "run.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.score()


if __name__ == "__main__":
    unittest.main()
