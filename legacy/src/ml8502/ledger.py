"""Offline attempt journal with local atomic admission and exact spend units."""

import json
import os
import sqlite3
from contextlib import closing, contextmanager
from copy import deepcopy
from pathlib import Path


def _money(amount):
    if type(amount) is not int or not 0 <= amount < 2**63:
        raise ValueError("cost must be a nonnegative integer number of microdollars")


def _label(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("identifiers and dispositions must be nonblank text")


def _payload(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("attempt payloads must be JSON objects")
    return json.dumps(value, sort_keys=True, allow_nan=False)


class BudgetBlocked(Exception):
    """The attempt did not reach the transport."""


def _totals(attempts):
    known = [row for row in attempts if row["billed_microusd"] is not None]
    unknown = [row for row in attempts if row["billed_microusd"] is None]
    billed = sum(row["billed_microusd"] for row in known)
    return {
        "known_billed_microusd": billed,
        "unknown_charge_count": len(unknown),
        "committed_microusd": billed + sum(row["max_cost_microusd"] for row in unknown),
        "bound_breach_count": sum(row["billed_microusd"] > row["max_cost_microusd"] for row in known),
    }


class AttemptLedger:
    """Journal admissions before dispatch; recover pending intents as uncertain."""

    def __init__(self, path, cap_microusd):
        _money(cap_microusd)
        self.path = Path(path).resolve()
        self._cap_microusd = cap_microusd
        os.close(os.open(self.path, os.O_CREAT | os.O_RDONLY, 0o600))
        with self._database(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS budget (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1), cap_microusd INTEGER NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS attempts (
                attempt_id TEXT PRIMARY KEY NOT NULL, trial_id TEXT NOT NULL,
                max_cost_microusd INTEGER NOT NULL, disposition TEXT, billed_microusd INTEGER,
                request_json TEXT, response_json TEXT,
                CHECK (billed_microusd IS NULL OR disposition IS NOT NULL)
            )""")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(attempts)")}
            for column in ("request_json", "response_json", "generation_id", "receipt_json"):
                if column not in columns:
                    db.execute(f"ALTER TABLE attempts ADD COLUMN {column} TEXT")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS attempt_generation ON attempts(generation_id)")
            db.execute("INSERT OR IGNORE INTO budget VALUES (1, ?)", (cap_microusd,))
            saved_cap = db.execute("SELECT cap_microusd FROM budget WHERE singleton = 1").fetchone()[0]
            if saved_cap != cap_microusd:
                raise ValueError("cap differs from the saved journal")

    @contextmanager
    def _database(self, *, write=False):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            if write:
                db.execute("PRAGMA synchronous = FULL")
                db.execute("BEGIN IMMEDIATE")
            yield db

    def reserve(self, attempt_id, trial_id, max_cost_microusd, *, request=None):
        """Durably admit a new attempt or return False when spending is blocked."""
        _label(attempt_id)
        _label(trial_id)
        _money(max_cost_microusd)
        request_json = _payload(request)
        with self._database(write=True) as db:
            attempts = list(db.execute("SELECT attempt_id, billed_microusd, max_cost_microusd FROM attempts"))
            if any(row["attempt_id"] == attempt_id for row in attempts):
                raise ValueError(f"attempt ID already recorded: {attempt_id}")
            totals = _totals(attempts)
            if totals["bound_breach_count"] or totals["committed_microusd"] + max_cost_microusd > self._cap_microusd:
                return False
            db.execute("""INSERT INTO attempts (attempt_id, trial_id, max_cost_microusd, request_json)
                        VALUES (?, ?, ?, ?)""", (attempt_id, trial_id, max_cost_microusd, request_json))
        return True

    def finish(self, attempt_id, disposition, billed_microusd=None, *, response=None):
        """Record the outcome and retain the reservation until billing is known."""
        _label(attempt_id)
        _label(disposition)
        if billed_microusd is not None:
            _money(billed_microusd)
        response_json = _payload(response)
        with self._database(write=True) as db:
            saved = db.execute(
                "SELECT disposition, billed_microusd, response_json FROM attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            if saved is None:
                raise ValueError(f"attempt has no durable intent: {attempt_id}")
            old_disposition, old_bill, old_response = saved
            if (old_disposition not in (None, disposition) or old_bill not in (None, billed_microusd)
                    or (response_json is not None and old_response not in (None, response_json))):
                raise ValueError(f"outcome conflicts with saved attempt: {attempt_id}")
            db.execute(
                """UPDATE attempts SET disposition = ?, billed_microusd = ?,
                   response_json = COALESCE(?, response_json) WHERE attempt_id = ?""",
                (disposition, billed_microusd, response_json, attempt_id),
            )

    def remember_generation(self, attempt_id, generation_id):
        """Persist the streaming ID while its reserved attempt is still in flight."""
        _label(generation_id)
        with self._database(write=True) as db:
            changed = db.execute(
                """UPDATE OR IGNORE attempts SET generation_id = ?
                   WHERE attempt_id = ? AND (generation_id IS NULL OR generation_id = ?)""",
                (generation_id, attempt_id, generation_id),
            ).rowcount
            if changed != 1:
                raise ValueError("generation ID conflicts with a saved attempt")

    def record_receipt(self, attempt_id, generation_id, billed_microusd, receipt):
        """Attach a terminal receipt and settle the reservation without replacing the response."""
        _money(billed_microusd)
        receipt_json = _payload(receipt)
        with self._database(write=True) as db:
            changed = db.execute(
                """UPDATE attempts SET billed_microusd = ?, receipt_json = ?,
                   disposition = COALESCE(disposition, 'interrupted')
                   WHERE attempt_id = ? AND generation_id = ? AND ? <= max_cost_microusd
                   AND (billed_microusd IS NULL OR billed_microusd = ?)
                   AND (receipt_json IS NULL OR receipt_json = ?)""",
                (billed_microusd, receipt_json, attempt_id, generation_id, billed_microusd,
                 billed_microusd, receipt_json),
            ).rowcount
            if changed != 1:
                raise ValueError("receipt conflicts with a saved attempt or reservation")

    def dispatch(self, attempt_id, trial_id, max_cost_microusd, request, send):
        """Send once after durable admission; send returns response, disposition, and bill."""
        if not isinstance(request, dict):
            raise ValueError("dispatch requires a JSON request object without credentials")
        request = deepcopy(request)
        if not self.reserve(attempt_id, trial_id, max_cost_microusd, request=request):
            raise BudgetBlocked(attempt_id)
        try:
            response, disposition, billed = send(request)
        except TimeoutError:
            self.finish(attempt_id, "timeout")
            raise
        self.finish(attempt_id, disposition, billed, response=response)
        return response

    def attempt_count(self):
        with self._database() as db:
            return db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]

    def snapshot(self, *, include_payloads=False, trial_id=None):
        """Read distinct attempts and reproducible accounting totals."""
        with self._database() as db:
            if trial_id is None:
                rows = db.execute("SELECT * FROM attempts ORDER BY rowid")
            else:
                prefix = trial_id + "/"
                rows = db.execute("""SELECT * FROM attempts
                                    WHERE trial_id = ? OR substr(trial_id, 1, ?) = ? ORDER BY rowid""",
                                  (trial_id, len(prefix), prefix))
            attempts = [dict(row) for row in rows]
        for attempt in attempts:
            for field in ("request", "response", "receipt"):
                saved = attempt.pop(field + "_json")
                if include_payloads:
                    attempt[field] = json.loads(saved) if saved is not None else None
            if not include_payloads:
                attempt.pop("generation_id")
        return {"cap_microusd": self._cap_microusd, "attempts": attempts, **_totals(attempts)}
