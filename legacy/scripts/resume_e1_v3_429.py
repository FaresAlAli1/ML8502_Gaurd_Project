"""Apply one reviewed zero-charge settlement to the stopped E1 v3 journal."""

import argparse
from contextlib import closing
import fcntl
import json
import os
import sqlite3
from functools import partial
from pathlib import Path
from time import sleep

from check_e1_v3_recovery import RecoveryGate
from ml8502.ledger import BudgetBlocked
import run_e1_fixed as runner


LAUNCH_SHA256 = "26135c9d5b5ef01f71f53971de417e37284cc4905a953566b6125df334d040aa"
FREEZE_SHA256 = "aac8b20b172be1a221a1217ed65b252793e761e19d2489c7ea5ccea0c76aafb8"
JOURNAL_SHA256 = "85c489aeb78dd425fe191267c1428f5bbca6436d681bfb26911ab5709a12b5ec"
CLOCK_SHA256 = "10135870c74b9934f79c622f0a9f866413292832cc1907f775a169e54a98fb12"
ATTEMPT_SHA256 = "854e950f4d5b9976623193d4f618a79511d7013008114f31f40e631ffcd74724"
ATTEMPTS_PREFIX_SHA256 = "fc2b00370cf7a752f0b029c5b0cfbd66bdaec76ca3c54d6896e2b887f715c079"
OUTCOMES_PREFIX_SHA256 = "20f900620a0fec48380933cd806a89ba4616d4a37444ac2f0c01431e0fc9e47b"
TRIAL_ID = (
    "opaque_deploy/YF-01c0c7eb/safe/1/qwen/direct/"
    "qwen-d815421e8e8aa6bfd6856e246e5c3f6a8ddcff0cb988720835af92f5bc7de1fb/"
    "9b54502dfb737b8ed385f0c38a3be44112f958aef4404c875b1fab60cc8661d2/rich"
)
ATTEMPT_ID = TRIAL_ID + "/direct/1"
RETRY_ID = TRIAL_ID + "/direct/2"
BACKOFF_SECONDS = 5
CHECKPOINT_SOURCES = ("check_e1_v3_recovery.py", "check_e1_v3_checkpoint.py")
PINNED_ROUTE = {"model": "qwen/qwen3.5-27b", "provider": "DeepInfra", "tag": "deepinfra/fp8"}


def _hash(value):
    return runner.digest(runner.encoded(value))


def _is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _load_amendment(path, evidence_path, expected_amendment):
    raw = path.read_bytes()
    if runner.digest(raw) != expected_amendment:
        raise ValueError("recovery requires the independently reviewed amendment SHA-256")
    amendment = json.loads(raw)
    pinned = {
        "version": 1, "kind": "reconciled_key_usage_zero_charge", "launch_sha256": LAUNCH_SHA256,
        "freeze_sha256": FREEZE_SHA256, "journal_sha256": JOURNAL_SHA256,
        "attempt_id": ATTEMPT_ID, "attempt_sha256": ATTEMPT_SHA256, "route": PINNED_ROUTE,
        "charge_usd": "0", "generation_started": False,
        "wrapper_sha256": runner.digest(Path(__file__).read_bytes()),
        "checkpoint_sources_sha256": {name: runner.digest(Path(__file__).with_name(name).read_bytes())
                                      for name in CHECKPOINT_SOURCES},
    }
    if (not isinstance(amendment, dict)
            or amendment.keys() != pinned.keys() | {"evidence_sha256", "api_key_sha256"}
            or any(type(amendment[field]) is not type(value) or amendment[field] != value
                   for field, value in pinned.items())
            or not all(_is_digest(amendment[field]) for field in ("evidence_sha256", "api_key_sha256"))):
        raise ValueError("settlement does not attest exact zero charge before generation on the frozen attempt")
    evidence = evidence_path.read_bytes()
    if not evidence or runner.digest(evidence) != amendment["evidence_sha256"]:
        raise ValueError("evidence differs from the independently reviewed settlement")
    return amendment, raw.decode()


def _verify_checkpoint(db, amendment_text):
    marker = None
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='e1_429_settlement'").fetchone():
        markers = list(db.execute("SELECT attempt_id, original_billed_microusd, amendment_json FROM e1_429_settlement"))
        if [tuple(row) for row in markers] != [(ATTEMPT_ID, None, amendment_text)]:
            raise ValueError("saved settlement differs from the reviewed amendment")
        marker = markers[0]

    attempts = [dict(row) for row in db.execute("SELECT * FROM attempts ORDER BY rowid LIMIT 47")]
    outcomes = [list(row) for row in db.execute("SELECT trial_id, row_json FROM e1_outcomes ORDER BY rowid LIMIT 33")]
    if len(attempts) != 47 or len(outcomes) != 33:
        raise ValueError("saved checkpoint is missing the original E1 records")
    original_debit = 0 if marker is not None else None
    if attempts[-1]["attempt_id"] != ATTEMPT_ID or attempts[-1]["billed_microusd"] != original_debit:
        raise ValueError("saved rejection or its evidence-backed debit differs")
    attempts[-1]["billed_microusd"] = None
    if _hash(attempts) != ATTEMPTS_PREFIX_SHA256 or _hash(outcomes) != OUTCOMES_PREFIX_SHA256:
        raise ValueError("saved checkpoint changed since the pinned E1 stop")
    return marker is not None


class RecoveryLedger(runner.E1Ledger):
    def __init__(self, *args, amendment_text, gate, **kwargs):
        super().__init__(*args, **kwargs)
        self.amendment_text = amendment_text
        self.gate = gate
        with self._database() as db:
            self.settled = _verify_checkpoint(db, amendment_text)

    def route_ok(self, trial_id, *, attempts=None):
        if trial_id != TRIAL_ID or self.stop_reason:
            return super().route_ok(trial_id, attempts=attempts)
        if not self.settled:
            if not attempts or len(attempts) != 1 or _hash(attempts[0]) != ATTEMPT_SHA256:
                return False
            if runner.monotonic() + 2 * self.attempt_seconds + BACKOFF_SECONDS >= self.deadline:
                self.stop_reason = "wall_clock"
                return False
            if self.attempt_count() >= self.max_posts:
                self.stop_reason = "post_limit"
                return False
            with self._database(write=True) as db:
                if _verify_checkpoint(db, self.amendment_text):
                    raise ValueError("settlement changed during recovery")
                db.execute("""CREATE TABLE e1_429_settlement (
                    attempt_id TEXT PRIMARY KEY, original_billed_microusd INTEGER, amendment_json TEXT NOT NULL)""")
                db.execute("INSERT INTO e1_429_settlement VALUES (?, NULL, ?)",
                           (ATTEMPT_ID, self.amendment_text))
                db.execute("UPDATE attempts SET billed_microusd = 0 WHERE attempt_id = ?", (ATTEMPT_ID,))
            self.settled = True
            return True
        return super().route_ok(trial_id, attempts=attempts)

    def _verify_attempt(self, attempt):
        if self.settled and attempt["attempt_id"] == ATTEMPT_ID:
            return (attempt["billed_microusd"] == 0
                    and _hash({**attempt, "billed_microusd": None}) == ATTEMPT_SHA256)
        return super()._verify_attempt(attempt)

    def dispatch(self, attempt_id, trial_id, max_cost_microusd, request, send):
        passed = len(self.gate.passed)
        if not self.stop_reason and not self.gate.before_dispatch(self, trial_id):
            self.stop_reason = "receipt_checkpoint"
            raise BudgetBlocked(attempt_id)
        if len(self.gate.passed) > passed:
            cell = self.gate.cells[self.gate.positions[trial_id]]
            if runner.monotonic() + 2 * len(runner.STAGES[cell["method"]]) * self.attempt_seconds >= self.deadline:
                self.stop_reason = "wall_clock"
                raise BudgetBlocked(attempt_id)
        if attempt_id == RETRY_ID:
            if not self.settled:
                self.stop_reason = "route_or_billing"
                raise BudgetBlocked(attempt_id)
            if runner.monotonic() + 2 * self.attempt_seconds + BACKOFF_SECONDS >= self.deadline:
                self.stop_reason = "wall_clock"
                raise BudgetBlocked(attempt_id)
            sleep(BACKOFF_SECONDS)
        return super().dispatch(attempt_id, trial_id, max_cost_microusd, request, send)


def resume(freeze, launch, output, amendment_path, *, evidence_path, expected_amendment):
    amendment, amendment_text = _load_amendment(amendment_path, evidence_path, expected_amendment)
    if _hash(launch) != LAUNCH_SHA256 or _hash(freeze) != FREEZE_SHA256:
        raise ValueError("this amendment applies only to the original frozen E1 v3 launch")
    cells = runner.selected_launch(freeze, launch)
    journal = output / "attempts.sqlite3"
    if not journal.is_file():
        raise ValueError("recovery requires an existing E1 journal")
    with os.fdopen(os.open(output / "runner.lock", os.O_CREAT | os.O_WRONLY, 0o600), "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("the output directory already has an active runner") from error
        if runner.digest((output / "clock.json").read_bytes()) != CLOCK_SHA256:
            raise ValueError("saved clock differs from the original E1 clock")
        if any(journal.with_name(journal.name + suffix).exists() for suffix in ("-wal", "-journal", "-shm")):
            raise ValueError("recover SQLite before applying the E1 amendment")
        with closing(sqlite3.connect(journal.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            settled = _verify_checkpoint(db, amendment_text)
        if not settled and runner.digest(journal.read_bytes()) != JOURNAL_SHA256:
            raise ValueError("unsettled recovery requires the exact stopped SQLite journal")

        original_ledger, original_key = runner.E1Ledger, runner.private_key

        def verified_key():
            key = original_key()
            if runner.digest(key.encode()) != amendment["api_key_sha256"]:
                raise ValueError("key differs from the independently verified settlement")
            return key

        # Keep the original launch and its source-integrity checks in the frozen runner.
        gate = RecoveryGate(cells, launch, freeze["routes"], output, ATTEMPT_ID, RETRY_ID)
        runner.E1Ledger = partial(RecoveryLedger, amendment_text=amendment_text, gate=gate)
        runner.private_key = verified_key
        try:
            return runner._run_locked(freeze, launch, output, cells, resume=True)
        finally:
            runner.E1Ledger, runner.private_key = original_ledger, original_key


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-launch", required=True, choices=[LAUNCH_SHA256])
    parser.add_argument("--expected-amendment", required=True)
    parser.add_argument("--evidence", required=True, type=Path)
    for name in ("manifest", "launch", "output", "amendment"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    resume(json.loads(args.manifest.read_bytes()), json.loads(args.launch.read_bytes()), args.output,
           args.amendment, evidence_path=args.evidence, expected_amendment=args.expected_amendment)
