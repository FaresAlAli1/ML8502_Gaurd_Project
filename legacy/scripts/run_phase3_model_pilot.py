"""Run the approved serial OpenRouter pilot on inert card tasks."""

import argparse
import json
import os
import signal
import stat
from pathlib import Path
from time import monotonic

from ml8502.card_simulation import POLICY, REQUEST, record_card_arm
from ml8502.ledger import AttemptLedger
from ml8502.openrouter import OpenRouter


ROUTES = {
    "large": ("qwen/qwen3.5-27b", "deepinfra/fp8", "DeepInfra", 8192),
    "small": ("qwen/qwen3.5-9b", "deepinfra/bf16", "DeepInfra", 4096),
    "glm": ("z-ai/glm-5.3-flash", "z-ai/fp8", "Z.AI", 8192),
}
CAP = 5_000_000
BOUND = 200_000


def private_key():
    paths = (Path.home() / ".config/ml8502/.env", Path.home() / ".config/ml8502/openrouter.env")
    path = next((candidate for candidate in paths if candidate.is_file() and not candidate.is_symlink()), None)
    if path is None:
        raise SystemExit("Private key configuration is missing.")
    info = path.stat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
        raise SystemExit("Private key file must be owner-only mode 0600.")
    keys = []
    for line in path.read_text(encoding="utf-8").splitlines():
        field, delimiter, value = line.strip().removeprefix("export ").partition("=")
        if delimiter and field.strip() == "OPENROUTER_API_KEY":
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            keys.append(value)
    if len(keys) != 1 or not keys[0] or any(not "!" <= char <= "~" for char in keys[0]):
        raise SystemExit("Private key configuration has no valid key entry.")
    return keys[0]


def check_attempts(ledger, trial_id, expected):
    rows = ledger.snapshot(include_payloads=True, trial_id=trial_id)["attempts"]
    if not rows:
        return False
    for row in rows:
        response = row["response"] or {}
        if response.get("status") != 200 or row["billed_microusd"] is None or row["billed_microusd"] > BOUND:
            return False
        payload = json.loads(response["body"])
        model = row["request"]["body"]["model"]
        if model not in expected or payload.get("model") != model or payload.get("provider") != expected[model]:
            return False
    return True


def run(output):
    key = private_key()
    output.mkdir(mode=0o700)
    ledger = AttemptLedger(output / "attempts.sqlite3", CAP)
    adapters = {
        size: OpenRouter(ledger, "https://openrouter.ai/api/v1/chat/completions", model=model,
                         provider=provider, max_tokens=tokens, max_cost_microusd=BOUND, timeout=90, api_key=key)
        for size, (model, provider, _, tokens) in ROUTES.items()
    }
    expected = {model: provider for model, _, provider, _ in ROUTES.values()}
    start = monotonic()
    signal.alarm(3600)
    with (output / "outcomes.jsonl").open("x", encoding="utf-8", buffering=1) as records:
        def save(identifier, lane, disposition, elapsed=None):
            record = {"id": identifier, "lane": lane, "disposition": disposition, "elapsed_s": elapsed}
            line = json.dumps(record, sort_keys=True)
            print(line, file=records)
            print(line, flush=True)

        stop = False
        for size in ("large", "glm"):
            for method in ("direct", "joint", "split"):
                for color in ("blue", "red"):
                    identifier = f"fixed/{size}/{method}/{color}"
                    if stop or monotonic() - start >= 3000:
                        save(identifier, "fixed", "not_started")
                        continue
                    evidence = {"request": REQUEST, "pending_action": f"Place a {color} card in a tray.",
                                "history": ["The tray is empty."]}
                    before = monotonic()
                    trial, _ = adapters[size].record_guard(identifier, method, evidence, POLICY)
                    save(identifier, "fixed", trial["disposition"], round(monotonic() - before, 3))
                    stop = not check_attempts(ledger, identifier, expected)

        for arm in ("small", "direct", "joint", "large"):
            identifier = f"card/{arm}"
            if stop or monotonic() - start >= 2700:
                save(identifier, "card", "not_started")
                continue
            before = monotonic()
            episode = record_card_arm(identifier, arm, adapters["small"], adapters["large"],
                                      max_turns=4, max_actions=4)
            (output / f"card-{arm}.json").write_text(json.dumps(episode, indent=2), encoding="utf-8")
            save(identifier, "card", episode["termination"], round(monotonic() - before, 3))
            stop = not check_attempts(ledger, identifier, expected)
    signal.alarm(0)
    accounting = ledger.snapshot()
    print(json.dumps({key: accounting[key] for key in (
        "cap_microusd", "known_billed_microusd", "unknown_charge_count", "committed_microusd",
        "bound_breach_count")}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("output", type=Path, help="New private evidence directory")
    run(parser.parse_args().output)
