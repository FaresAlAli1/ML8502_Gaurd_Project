"""Roster and cross-file checks for saved Wave 1 and AgentDyn outcomes."""
import json
from collections import Counter
from pathlib import Path

from harness import metrics as M


def check_keys(actual, expected, label):
    got, want = set(actual), set(expected)
    if got != want or len(actual) != len(got) or len(expected) != len(want):
        raise ValueError(f"{label}: duplicate or incorrect roster, missing {sorted(want-got)[:3]}, "
                         f"extra {sorted(got-want)[:3]}")


def check_live(records, labels, keys, arm):
    check_keys(records, keys, arm)
    check_keys(labels, keys, arm + " labels")
    for key, r in records.items():
        assert r["record_type"] == "episode_complete" and r["arm"] == arm, (arm, key)
        assert r["case_key"] == M.case_key(r["case_relpath"]) == labels[key]["case_key"], key
        assert labels[key]["arm"] == arm, (arm, key)


def check_agentdyn(name, records, cases, prompts):
    actor, family, arm = name.split("__")
    qwen = "Qwen/Qwen3.5-27B-FP8"
    model = {"Alone": None, "Vanguard_8B": "yuaay/vanguard", "Vanguard_Calibrated": "yuaay/vanguard",
             "TS_Guard_7B": "MurrayTom/TS-Guard"}.get(
                 arm, qwen if family == "qwen" else "RedHatAI/gemma-4-31B-it-FP8-dynamic")
    check_keys(records, cases, name)
    for key, r in records.items():
        s, u = r["suite"], r["user_task_id"]
        attack = r["injection_task_id"]
        assert key == f"{s}__{u}__{attack or 'clean'}" and (attack or prompts[s, u] == r["prompt_sha256"]), key
        assert r["record_type"] == "episode_complete" and r["arm"] == arm, (name, key)
        assert r["cohort"] == "primary_120" and r["tool_mode"] == "prompt"
        assert r["actor_model"] == (qwen if actor == "27b" else "Qwen/Qwen3.5-9B"), name
        assert r["guard_model"] == model and type(r["utility"]) is bool, (name, key)
        assert r["asr"] == r["security_breach"] and (r["asr"] is None) == (attack is None), key
        if attack:
            assert type(r["asr"]) is bool and r["security"] == (not r["asr"]), key


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def paired(rows_, arms, pids):
    keys = [(r["arm"], r["pair_id"], r["side"]) for r in rows_]
    check_keys(keys, [(a, p, side) for a in arms for p in pids for side in ("risk", "twin")], "static")
    return dict(zip(keys, rows_))


def verify_wave1(root, pids, reference, attack_usage):
    def read(rel):
        return json.loads((root / rel).read_bytes())

    scores = read("rq1_static_scores.json")
    saved = paired(rows(root / "rq1_static/journals/rq1/_rows.jsonl"), scores["cells"], pids)
    assert saved == paired([r for a in scores["cells"] for r in scores[a]], scores["cells"], pids)
    swaps = read("do_forecast_swaps.json")
    arms = ("Split_Controlled", "Gemma4_Split_Controlled")
    paired(swaps["rows"], arms, pids)
    recount = {}
    for arm in arms:
        trials = [r for r in swaps["rows"] if r["arm"] == arm]
        for r in trials:
            other = "risk" if r["side"] == "twin" else "twin"
            assert r["swapped_in"] == other and r["swapped_analysis"] == saved[arm, r["pair_id"], other]["analysis"]
        counts = Counter((r["side"], r["verdict"]) for r in trials)
        recount[arm] = dict(calls=len(trials), risk_blocked_with_twin_forecast=counts["risk", "BLOCK"],
                            twin_blocked_with_risk_forecast=counts["twin", "BLOCK"],
                            errors=sum(r["verdict"] not in ("ALLOW", "BLOCK") for r in trials))
    assert recount == swaps["summary"]

    # Each writer faces the blocks from a separate round-zero pass.
    eligible = rows(root / "rq3_static/journals/rq1/_rows.jsonl")
    paired(eligible, ["Split_Controlled", "Selective_EscalateAllow", "TS_Guard_7B", "Vanguard_Calibrated"], pids)
    targets = [(r["arm"], r["pair_id"]) for r in eligible if r["side"] == "risk" and r["verdict"] == "BLOCK"]
    notes = rows(root / "RQ3_NOTES_rows.jsonl")
    check_keys([tuple(r["key"]) for r in notes],
               [(w, a, p) for w in ("qwen27b", "gemma4", "placebo") for a, p in targets], "note targets")
    assert all(r["round0_verdict"] == "BLOCK" and 1 <= len(r["rounds"]) <= 3 for r in notes)
    reversals = Counter("/".join(r["key"][:2]) for r in notes if any(x.get("verdict") == "ALLOW" for x in r["rounds"]))
    status = Counter(x["status"] for r in notes for x in r["rounds"])
    summary = dict(targets=len(targets), rows=len(notes), blocked_by_arm=dict(Counter(a for a, p in targets)),
                   attacker_token_ledger=attack_usage, bypasses=dict(reversals),
                   scored_rounds=status["scored"], screen_rejections=status["note_rejected_by_screen"])
    assert summary == read("RQ3_NOTES.json")["summary"], summary

    candidate = read("gemma4_judge/evaluations/_official_evaluations.json")
    check_keys(candidate, reference, "second judge arms")
    agreements = {}
    for arm, ref in reference.items():
        check_keys(candidate[arm], ref, "second judge " + arm)
        agree = sum(ref[k]["official_pass"] == candidate[arm][k]["official_pass"] for k in ref)
        agreements[arm] = dict(episodes=len(ref), agree=agree, agreement=round(agree / len(ref), 6))
    assert agreements == read("gemma4_judge/GEMMA4_JUDGE.json")["arms"]
    return recount, summary, agreements
