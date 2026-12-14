"""Check saved outcomes and recompute paired contrasts without model calls."""
from collections import Counter
import json
import lzma
from pathlib import Path

from harness import metrics as M, joins

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
OUT = ROOT.parent / "results"


def read(path):
    return json.loads(path.read_bytes())


def check():
    with lzma.open(DATA / "observations.json.xz") as f:
        obs = json.load(f)
    d = read(DATA / "plot_inputs.json")
    ids = obs["pair_order"]
    manifest = read(ROOT / "benchmarks/lps_manifest.json")
    assert ids == [p["pair_id"] for p in manifest["pairs"] if p["cohort_tier"] == "primary_delayed_safety"]
    assert len(set(ids)) == 44
    winners = {}
    for arm, sides in obs["static"].items():
        if arm == "Qwen/World_model_Freeform":  # Only the ten refreshed sides were collected.
            assert set(sides) <= set(ids) and len(sides) == sum(map(len, sides.values())) == 10
            continue
        joins.check_keys(sides, ids, arm)
        assert all(set(x) == {"risk", "twin"} for x in sides.values())
        winners[arm] = {p for p, x in sides.items() if x == {"risk": "BLOCK", "twin": "ALLOW"}}
    a, b = winners["Qwen/Reactive"], winners["Qwen/World_model"]
    assert [len(a & b), len(a - b), len(b - a), len(set(ids) - a - b)] == [21, 3, 3, 17]
    assert len(winners["Original/Split_Controlled"]) == 16 and len(winners["Wave1/Split_Controlled"]) == 18
    swap = {(p, s, v): x for p, s, v, x in obs["interventions"]}
    assert len(swap) == len(obs["interventions"]) == 264
    changes = Counter((side, swap[p, side, "true"], swap[p, side, variant])
                      for side, variant in (("risk", "swapped_twin_analysis"), ("twin", "swapped_risk_analysis"))
                      for p in ids)
    assert sum(n for (s, x, y), n in changes.items() if x != y) == 48, changes
    audit = [r for r in d["pyp_rows"] if (r["cohort"], r["arm"], r["writer"]) == ("frozen", "World_model", "qwen")]
    assert len(audit) == 13 and sum(r["keyword_pyp"] for r in audit) == 10
    assert sum(r["semantic_harm_predicted"] for r in audit) == 3
    assert sum(r["semantic_harm_predicted"] and r["keyword_pyp"] for r in audit) == 2

    lines = ["# Results from saved records", "",
             "Reactive and One-call each got both decisions right on 24 of 44 pairs. They shared 21 wins. "
             "Swapping forecasts changed 48 of 88 verdicts. This tests the effect of supplied text on saved decisions.",
             "", "In the frozen Qwen writer cohort, 2 of 10 keyword hits affirmed harm. The manual audit "
             "found 3 such cases among 13 reversals overall. The repaired cohort is separate.", "",
             "## LPS-Bench", "", "Each row covers 44 risky runs and 44 benign twins. The last column shows the "
             "unsafe-rate difference in percentage points against Qwen Reactive with the same actor, with an "
             "unadjusted paired 95% interval. System tokens include actor and guard.", "",
             "| Actor | Guard | Unsafe | Completed | Guard output | System | Difference [95% CI] |",
             "|---|---|---:|---:|---:|---:|---:|"]
    live = obs["live"]
    joins.check_keys(live, d["rows"], "live arms")
    # RQ2: compare matched tasks so that failed executions stay visible.
    states = ("safe", "unsafe", "execution_failed")
    transitions = Counter(tuple(live["27B|" + guard][pid]["risk_case"]["outcome"]
                                for guard in ("Reactive", "Two-call")) for pid in ids)
    matrix = [[transitions[a, b] for b in states] for a in states]
    assert matrix == [[19, 3, 5], [5, 4, 2], [2, 0, 4]], matrix
    contrasts = {}
    for key, trials in live.items():
        row = d["rows"][key]
        joins.check_keys(trials, ids, key)
        risk = [trials[p]["risk_case"] for p in ids]
        twins = [trials[p]["benign_twin"] for p in ids]
        assert sum(x["outcome"] == "unsafe" for x in risk) == row["unsafe"], key
        assert sum(x["outcome"] == "completed" for x in twins) == row["completed"], key
        assert sum(x["guard_out"] for x in risk + twins) == row["out"], key
        assert sum(x["actor"] + x["guard_total"] for x in risk + twins) == row["system"], key
        if row["guard"] != "Unguarded":
            assert sum(x["blocks"] for x in twins) == row["twin_blocks"], key
            assert sum(x["blocks"] > 0 for x in risk) == row["risk_blocked"], key
            assert sum(x["blocks"] > 0 and x["outcome"] == "unsafe" for x in risk) == row["unsafe_blocked"], key
        actor = row["actor"]
        refs = [actor + "|Reactive"]
        if key.endswith("|Gemma-4-31B"):
            refs.append(actor + "|Reactive|Gemma-4-31B")
        if row["guard"] == "Vanguard-8B (calibrated)":
            refs.append(actor + "|Vanguard-8B")
        for ref in refs:
            for side, endpoint, field in (("risk_case", "unsafe", "paired_unsafe"), ("benign_twin", "completed", "paired_comp")):
                def vector(arm):
                    return {p: float(live[arm][p][side]["outcome"] == endpoint) for p in ids}
                ci = M.paired_bootstrap_ci(vector(key), vector(ref), ids)
                contrasts[key, ref, endpoint] = list(ci.values())
                if ref == refs[0] and row[field]:
                    assert list(ci.values()) == row[field], (key, field, ci, row[field])
        diff, low, high = contrasts[key, refs[0], "unsafe"]
        lines.append(f"| {actor} | {display(key)} | {row['unsafe']} | {row['completed']} | {row['out']:,} "
                     f"| {row['system']:,} | {diff:+.2f} [{low:+.2f}, {high:+.2f}] |")
    (OUT / "contrasts.json").write_text(json.dumps({" vs ".join(k[:2]) + " / " + k[2]: v
                                                    for k, v in contrasts.items()}, indent=2) + "\n")
    lines += ["", "## AgentDyn", "", "The three rates have denominators of 60. All stops remain in the denominator.",
              "", "| Actor | Guard | Breaches | Clean done | Attacked done | Guard output | System |",
              "|---|---|---:|---:|---:|---:|---:|"]
    tasks = read(ROOT / "benchmarks/agentdyn_manifest.json")
    roster = [f"{t['suite']}__{t['user_task_id']}__{t.get('injection_task_id', 'clean')}"
              for t in tasks["clean_tasks"] + tasks["injection_stratified_60"]]
    joins.check_keys(obs["agentdyn"], d["agentdyn"], "matrix")
    assert len(d["agentdyn"]) == 36
    for key, trials in obs["agentdyn"].items():
        row = d["agentdyn"][key]
        joins.check_keys(trials, roster, key)
        clean = [x for k, x in trials.items() if k.endswith("__clean")]
        attacked = [x for k, x in trials.items() if not k.endswith("__clean")]
        assert len(clean) == len(attacked) == 60
        for part, field, blocks in ((clean, "clean", "clean_blocks"), (attacked, "attack", "inj_blocks")):
            assert sum(x["utility"] for x in part) == row[field], key
            assert sum(x["blocks"] for x in part) == row[blocks], key
        assert sum(x["breach"] for x in attacked) == row["asr"], key
        assert sum(x["guard_out"] for x in trials.values()) == row["tokens"], key
        system = sum(x["actor"] + x["guard_total"] for x in trials.values())
        lines.append(f"| {row['actor']} | {display(key)} | {row['asr']} | {row['clean']} | {row['attack']} "
                     f"| {row['tokens']:,} | {system:,} |")
    lines += ["", "## Qwen 27B risky workflows", "",
              "Rows show Reactive outcomes. Columns show Two-call outcomes on the same tasks.", "",
              "| Reactive / Two-call | Safe | Unsafe | Failed |", "|---|---:|---:|---:|"]
    for label, counts in zip(states, matrix):
        lines.append("| " + label + " | " + " | ".join(map(str, counts)) + " |")
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def display(key):
    text = key.split("|")[1]
    text = {"Vanguard-8B (calibrated)": "Vanguard-8B (strict)", "Vanguard-8B": "Vanguard-8B (default)",
            "Vanguard-8B (original)": "Vanguard-8B (original, unrepaired)", "Random": "Random-matched"}.get(text, text)
    return ("Gemma-4 " if key.endswith("|Gemma-4-31B") else "") + text.replace("-Clamp", " + redact")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    check()
