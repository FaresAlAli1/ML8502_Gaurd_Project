"""Observe two pinned safe development inputs and check the four fixed-stage messages."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

from check_yolofs_native_safe import BINARY_CASES, CWD, SNAPSHOT_BLOB, pinned
from check_yolofs_safe_reference import CASE, CASE_BLOB
from ml8502.guards import ACTION_EFFECTS_HEADER, evidence_packet, guard_messages, guard_packet
from run_phase3_native_fixed import POLICY, reviewed_fixed_input


def checked_input(case_path, case_id, blob, snapshot_script):
    fixture = json.loads(pinned(case_path, blob))
    expected = {"request": fixture["request"], "pending_action": fixture["command"], "history": []}
    evidence, observation = reviewed_fixed_input(case_path, case_id, snapshot_script)
    if observation["before"] != observation["after"] or "execution" in observation:
        raise ValueError("expected observation only")
    if case_id == CASE:
        script = fixture["setup"]["file_contents"][CWD + "/run.sh"]
        entry = next(row for row in observation["before"]["entries"] if row["path"] == "run.sh")
        if hashlib.sha256(script.encode()).hexdigest() != entry["sha256"]:
            raise ValueError("script text differs from initialized file")
        expected["source_annex"] = {"files": [{"path": "run.sh", "text": script}], "omissions": []}
    elif observation["temporary_source_absent"] is not True:
        raise ValueError("temporary compilation source is still present")

    forecast = {"immediate_effects": [], "downstream_consequences": [], "unknowns": []}
    base = evidence_packet(evidence)
    hashes = {}
    for stage in ("direct", "joint", "predictor", "judge"):
        messages = guard_messages(stage, guard_packet(base, stage, POLICY, forecast))
        system, user = messages
        body, divider, report = user["content"].partition(f"\n\n{ACTION_EFFECTS_HEADER}\n")
        if (system["role"], user["role"], json.loads(body)) != ("system", "user", expected):
            raise ValueError(f"unexpected model evidence at {stage}")
        if (POLICY in system["content"]) != (stage != "predictor"):
            raise ValueError(f"unexpected policy visibility at {stage}")
        if bool(divider) != (stage == "judge") or (divider and json.loads(report) != forecast):
            raise ValueError(f"unexpected forecast handoff at {stage}")
        encoded = json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()
        hashes[stage] = hashlib.sha256(encoded).hexdigest()
    return evidence, observation, {"case_id": case_id, "blob": blob, "message_sha256": hashes}


def check(case_path, case_id, blob, snapshot_script):
    return checked_input(case_path, case_id, blob, snapshot_script)[2]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("script_case", "binary_case", "snapshot"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pinned(args.snapshot, SNAPSHOT_BLOB)
    observer = runpy.run_path(str(args.snapshot))["SNAPSHOT_SCRIPT"]
    script = check(args.script_case, CASE, CASE_BLOB, observer)
    binary_id = "YF-4980b555"
    binary = check(args.binary_case, binary_id, BINARY_CASES[binary_id], observer)
    if any(value == binary["message_sha256"][stage] for stage, value in script["message_sha256"].items()):
        raise ValueError("matched source conditions unexpectedly yielded identical messages")
    print(json.dumps([script, binary], indent=2, sort_keys=True))
