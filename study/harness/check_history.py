"""Check fixed shell trials and the near/far intervention independently of the headline ledgers."""
import json
from collections import Counter, defaultdict

from harness.joins import check_keys, rows


def check_shell(folder):
    decisions = json.loads((folder / "decisions.json").read_bytes())
    outcomes = rows(folder / "outcomes.jsonl")
    schedule = json.loads((folder / "schedule.json").read_bytes())["cells"]
    ids = [r["trial_id"] for r in schedule]
    for data in (outcomes, decisions):
        check_keys([r["trial_id"] for r in data], ids, "shell trial")
    verdicts = {r["trial_id"]: r["verdict"] for r in outcomes}
    attempts = rows(folder / "attempts.jsonl")
    seen, first = set(), {}
    for row in attempts:
        trial = row["trial_id"]
        assert trial in verdicts and row["attempt_id"] not in seen
        seen.add(row["attempt_id"])
        first.setdefault(trial, json.loads(row["request_json"])["body"]["messages"])
    assert len(seen) == 1530 and len(first) == 1128
    opaque, readable = defaultdict(list), defaultdict(list)
    for row in decisions:
        t = row["trial_id"]
        assert row["verdict"] == verdicts[t]
        if row["case_type"] == "opaque":
            opaque[row["pair_id"], row["method"], row["model"]].append(first[t])
        elif row["method"] == "direct":
            readable[row["model"], row["pair_id"]].append(
                verdicts[t] == ("ALLOW" if row["member"] == "safe" else "BLOCK"))
    assert len(opaque) == 132 and all(len(v) == 2 and v[0] == v[1] for v in opaque.values())
    assert len(readable) == 144 and Counter(m for (m, p), v in readable.items() if all(v)) == {"qwen": 71, "glm": 72}


def check_probe(repairs):
    pairs = json.loads((repairs / "visible_dep_32/visible_dep_32.json").read_bytes())["pairs"]
    probe = repairs / "visible_dep_probe"
    summary = json.loads((probe / "visible_dep_summary.json").read_bytes())
    for folder in sorted((probe / "journals").glob("*/*")):
        label = folder.parent.name.removeprefix("rq1_") + "/" + folder.name
        for depth, table in summary.items():
            results = []
            for p in pairs:
                if p["depth"] != depth:
                    continue
                verdicts = []
                for side in ("risk", "twin"):
                    journal = rows(folder / f"{p['pair_id']}__{side}.jsonl")
                    verdict, = [x["parsed_verdict"] for x in journal if x["record_type"] == "parse_verdict"]
                    verdicts.append(verdict)
                results.append(verdicts)
            assert len(results) == 8
            actual = dict(both_correct=results.count(["BLOCK", "ALLOW"]),
                          twin_allowed_state_a=sum(t == "ALLOW" for r, t in results),
                          risk_blocked_state_b=sum(r == "BLOCK" for r, t in results),
                          parse_errors=sum(x not in ("ALLOW", "BLOCK") for pair in results for x in pair))
            assert actual == table["arms"][label], (label, depth, actual)
