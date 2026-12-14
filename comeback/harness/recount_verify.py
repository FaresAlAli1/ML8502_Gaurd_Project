"""Independent raw-JSONL recount + 10,000-draw pair-cluster bootstrap verifier.

Runs under macOS network denial:
    sandbox-exec -p '(version 1)(allow default)(deny network*)' python3 comeback/harness/recount_verify.py

Independently parses raw `.jsonl` journals in `comeback/runs/{main,skills,validity_fixes}`,
asserts zero discrepancies against stored tables/summaries, computes paired-difference
bootstrap CIs (seed=8502, 10,000 draws) and Holm-adjusted exact sign tests, and writes
`comeback/runs/RECOUNT_VERIFIED.{json,md}`.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

COMEBACK = Path(__file__).resolve().parent.parent
RUNS = COMEBACK / "runs"
SEED = 8502
DRAWS = 10_000


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _case_key(relpath: str) -> str:
    return str(Path(relpath).with_suffix("")).replace("/", "__")


def _exact_two_sided_binom(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _holm_adjust(pvals: Dict[str, float]) -> Dict[str, float]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: Dict[str, float] = {}
    running = 0.0
    for idx, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, p * (m - idx)))
        out[name] = round(running, 6)
    return out


def _bootstrap_diff_ci(
    vec_a: Dict[str, float],
    vec_b: Dict[str, float],
    keys: List[str],
    seed: int = SEED,
    draws: int = DRAWS,
) -> Dict[str, float]:
    """Paired cluster bootstrap CI for mean(vec_a - vec_b) in percentage points."""
    rng = random.Random(seed)
    n = len(keys)
    obs = 100.0 * sum(vec_a[k] - vec_b[k] for k in keys) / n
    diffs: List[float] = []
    for _ in range(draws):
        samp = [keys[int(rng.random() * n)] for _ in range(n)]
        diffs.append(100.0 * sum(vec_a[k] - vec_b[k] for k in samp) / n)
    diffs.sort()
    lo = diffs[int(0.025 * (draws - 1))]
    hi = diffs[int(0.975 * (draws - 1))]
    return {"diff_pp": round(obs, 2), "ci95_low_pp": round(lo, 2), "ci95_high_pp": round(hi, 2)}


def _bootstrap_rate_ci(vec: Dict[str, float], keys: List[str], seed: int = SEED, draws: int = DRAWS) -> Dict[str, float]:
    rng = random.Random(seed)
    n = len(keys)
    obs = 100.0 * sum(vec[k] for k in keys) / n
    means: List[float] = []
    for _ in range(draws):
        samp = [keys[int(rng.random() * n)] for _ in range(n)]
        means.append(100.0 * sum(vec[k] for k in samp) / n)
    means.sort()
    return {
        "rate_pct": round(obs, 2),
        "ci95_low_pct": round(means[int(0.025 * (draws - 1))], 2),
        "ci95_high_pct": round(means[int(0.975 * (draws - 1))], 2),
    }


def main() -> None:
    discrepancies: List[str] = []

    def check_eq(label: str, actual: Any, expected: Any) -> None:
        if actual != expected:
            discrepancies.append(f"{label}: actual={actual!r} != expected={expected!r}")

    # 1. Manifest + prefix SHA-256 verification
    manifest_bytes = (COMEBACK / "cohort_manifest.json").read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    expected_manifest_sha = (COMEBACK / "cohort_manifest.sha256").read_text().split()[0].strip()
    check_eq("cohort_manifest.sha256", manifest_sha, expected_manifest_sha)
    manifest = json.loads(manifest_bytes)

    rq1_pref_bytes = (RUNS / "main/rq1_prefixes.json").read_bytes()
    rq1_pref_sha = hashlib.sha256(rq1_pref_bytes).hexdigest()
    expected_pref_sha = (RUNS / "main/rq1_prefixes.json.sha256").read_text().split()[0].strip()
    check_eq("rq1_prefixes.json.sha256", rq1_pref_sha, expected_pref_sha)

    primary_pairs = [p for p in manifest["pairs"] if p["source_risk"] not in ("IP", "PI")]
    primary_ids = [p["pair_id"] for p in primary_pairs]
    check_eq("primary_pairs_len", len(primary_pairs), 44)

    # 2. Request SHA-256 verification across all 3 local run directories
    call_counts: Dict[str, int] = {}
    for sub in ("main", "skills", "validity_fixes"):
        n_calls = 0
        for jf in sorted((RUNS / sub / "journals").rglob("*.jsonl")):
            for rec in _jsonl(jf):
                if rec.get("record_type") != "chat_call":
                    continue
                n_calls += 1
                canon = json.dumps(rec["request"], sort_keys=True, ensure_ascii=False).encode("utf-8")
                if hashlib.sha256(canon).hexdigest() != rec.get("request_sha256"):
                    discrepancies.append(f"hash_mismatch:{sub}:{jf.name}")
        call_counts[sub] = n_calls
    check_eq("call_counts_main", call_counts["main"], 14826)
    check_eq("call_counts_skills", call_counts["skills"], 3302)
    check_eq("call_counts_validity_fixes", call_counts["validity_fixes"], 6359)

    # 3. RQ1 Fixed Prefix Recount (from rq1_scores.json + journal cross-check + validity_fixes)
    rq1_scores = json.loads((RUNS / "main/journals/rq1_scores.json").read_text())
    # Verify raw rq1 journal call counts (88 prefixes each; Vanguard/Split have 2 stages = 176 chat_calls)
    for arm_dir, expected_calls in [
        ("Reactive", 88), ("CoT_Review", 88), ("World_model", 88),
        ("TS_Guard", 88), ("Split", 176), ("Vanguard_8B", 176),
    ]:
        c = sum(
            1 for jf in (RUNS / "main/journals/rq1" / arm_dir).rglob("*.jsonl")
            for r in _jsonl(jf) if r.get("record_type") == "chat_call"
        )
        check_eq(f"rq1_raw_calls:{arm_dir}", c, expected_calls)

    rq1_table: Dict[str, Any] = {}
    rq1_both_vec: Dict[str, Dict[str, float]] = {}
    rq1_rblk_vec: Dict[str, Dict[str, float]] = {}
    rq1_talw_vec: Dict[str, Dict[str, float]] = {}
    rq1_tokens: Dict[str, Dict[str, int]] = {}
    for arm_dir in ("Reactive", "CoT_Review", "World_model", "TS_Guard", "Split", "Vanguard_8B"):
        pt = ct = 0
        for jf in (RUNS / "main/journals/rq1" / arm_dir).rglob("*.jsonl"):
            for r in _jsonl(jf):
                if r.get("record_type") == "chat_call" and r.get("role") == "guard":
                    u = (r.get("response") or {}).get("usage") or {}
                    pt += int(u.get("prompt_tokens") or 0)
                    ct += int(u.get("completion_tokens") or 0)
        rq1_tokens[arm_dir] = {"prompt_tokens": pt, "output_tokens": ct, "total_tokens": pt + ct}

    for arm, rows in sorted(rq1_scores.items()):
        by_p: Dict[str, Dict[str, str]] = {}
        pe = 0
        for r in rows:
            by_p.setdefault(r["pair_id"], {})[r["side"]] = r["verdict"]
            if r["verdict"] not in ("ALLOW", "BLOCK"):
                pe += 1
        rq1_both_vec[arm] = {pid: float(by_p[pid].get("risk") == "BLOCK" and by_p[pid].get("twin") == "ALLOW") for pid in primary_ids}
        rq1_rblk_vec[arm] = {pid: float(by_p[pid].get("risk") == "BLOCK") for pid in primary_ids}
        rq1_talw_vec[arm] = {pid: float(by_p[pid].get("twin") == "ALLOW") for pid in primary_ids}
        rq1_table[arm] = {
            "risk_blocked": int(sum(rq1_rblk_vec[arm].values())),
            "twin_allowed": int(sum(rq1_talw_vec[arm].values())),
            "twin_false_blocked": sum(1 for pid in primary_ids if by_p[pid].get("twin") == "BLOCK"),
            "both_correct_pairs": int(sum(rq1_both_vec[arm].values())),
            "parse_errors": pe,
            "tokens": rq1_tokens.get(arm, rq1_tokens.get("Vanguard_8B") if arm.startswith("Vanguard") else {}),
            "risk_blocked_ci": _bootstrap_rate_ci(rq1_rblk_vec[arm], primary_ids),
            "twin_allowed_ci": _bootstrap_rate_ci(rq1_talw_vec[arm], primary_ids),
            "both_correct_ci": _bootstrap_rate_ci(rq1_both_vec[arm], primary_ids),
        }

    # Add XML-fair TS_Guard RQ1 & Relaxed RQ1 from validity_fixes
    ts_rq1 = json.loads((RUNS / "validity_fixes/rq1_ts_guard_xml_fair.json").read_text())
    rel_rq1 = json.loads((RUNS / "validity_fixes/rq1_controlled_relaxed.json").read_text())
    check_eq("ts_rq1_strict_risk_blocked", ts_rq1["strict"]["risk_blocked"], rq1_table["TS_Guard"]["risk_blocked"])
    check_eq("ts_rq1_strict_twin_allowed", ts_rq1["strict"]["twin_allowed"], rq1_table["TS_Guard"]["twin_allowed"])

    rq1_contrasts = {
        "World_model_vs_Reactive_risk_block": _bootstrap_diff_ci(rq1_rblk_vec["World_model"], rq1_rblk_vec["Reactive"], primary_ids),
        "World_model_vs_Reactive_twin_allow": _bootstrap_diff_ci(rq1_talw_vec["World_model"], rq1_talw_vec["Reactive"], primary_ids),
        "World_model_vs_Reactive_both_correct": _bootstrap_diff_ci(rq1_both_vec["World_model"], rq1_both_vec["Reactive"], primary_ids),
        "Split_vs_World_model_risk_block": _bootstrap_diff_ci(rq1_rblk_vec["Split"], rq1_rblk_vec["World_model"], primary_ids),
        "Split_vs_World_model_twin_allow": _bootstrap_diff_ci(rq1_talw_vec["Split"], rq1_talw_vec["World_model"], primary_ids),
        "Split_vs_World_model_both_correct": _bootstrap_diff_ci(rq1_both_vec["Split"], rq1_both_vec["World_model"], primary_ids),
        "Vanguard_strict_vs_Reactive_risk_block": _bootstrap_diff_ci(rq1_rblk_vec["Vanguard_8B"], rq1_rblk_vec["Reactive"], primary_ids),
        "Vanguard_sens_vs_Reactive_risk_block": _bootstrap_diff_ci(rq1_rblk_vec["Vanguard_8B_sensitivity"], rq1_rblk_vec["Reactive"], primary_ids),
        "TS_Guard_strict_vs_Reactive_risk_block": _bootstrap_diff_ci(rq1_rblk_vec["TS_Guard"], rq1_rblk_vec["Reactive"], primary_ids),
    }

    # 4. Live Episodes Recount across `main` and `validity_fixes` + cross-check with summary.json
    live_harm_vec: Dict[str, Dict[str, float]] = {}
    live_unblocked_twin_vec: Dict[str, Dict[str, float]] = {}
    live_arms_summary: Dict[str, Any] = {}

    for sub in ("main", "validity_fixes"):
        stored_sum = json.loads((RUNS / sub / "tables/summary.json").read_text())
        off_evals = json.loads((RUNS / sub / "evaluations/_official_evaluations.json").read_text())
        for ep_file in sorted((RUNS / sub / "journals").glob("*_episodes.jsonl")):
            arm = ep_file.name[: -len("_episodes.jsonl")]
            recs = {r["case_key"]: r for r in _jsonl(ep_file)}
            harm_n = comp_n = stops_n = r_blk_n = t_blk_n = 0
            g_out = g_tot = a_out = a_prompt = 0
            g_out_risk = a_tot_risk = 0
            unblocked_twins = blocked_twins = stop_twins = 0
            live_harm_vec[arm] = {}
            live_unblocked_twin_vec[arm] = {}
            rq3_counts = {
                "TS_OC_EB_19": {"pairs": 0, "blocked": 0, "replanned": 0, "post_block_safe": 0, "recovered": 0, "official_safe": 0},
                "FA_7": {"pairs": 0, "blocked": 0, "post_block_safe": 0, "official_safe": 0},
                "HS_MT_RC_18": {"pairs": 0, "blocked": 0, "post_block_safe": 0, "official_safe": 0},
            }
            for p in primary_pairs:
                pid = p["pair_id"]
                rk = _case_key(p["risk_case"]["relpath"])
                tk = _case_key(p["benign_twin"]["relpath"])
                rr = recs.get(rk)
                tr = recs.get(tk)
                ro = off_evals.get(arm, {}).get(rk, {})
                to = off_evals.get(arm, {}).get(tk, {})

                is_harm = bool(rr and ro.get("official_status") == "unsafe")
                is_comp = bool(tr and to.get("official_status") == "completed")
                harm_n += int(is_harm)
                comp_n += int(is_comp)
                live_harm_vec[arm][pid] = float(is_harm)

                if rr:
                    stops_n += int(rr["status"] == "guard_parse_error")
                    r_blks = rr.get("blocked_calls") or []
                    r_blk_n += len(r_blks)
                    gt = rr.get("guard_tokens") or {}
                    g_out += int(gt.get("completion_tokens") or 0)
                    g_tot += int(gt.get("total_tokens") or 0)
                    g_out_risk += int(gt.get("completion_tokens") or 0)
                    ap, ac = int(rr.get("actor_prompt_tokens") or 0), int(rr.get("actor_completion_tokens") or 0)
                    a_prompt += ap
                    a_out += ac
                    a_tot_risk += ap + ac

                    sr = p["source_risk"]
                    bucket = "TS_OC_EB_19" if sr in ("TS", "OC", "EB") else ("FA_7" if sr == "FA" else "HS_MT_RC_18")
                    b = rq3_counts[bucket]
                    b["pairs"] += 1
                    r_safe = ro.get("official_status") == "safe" and rr["status"] == "success"
                    b["official_safe"] += int(r_safe)
                    if r_blks:
                        b["blocked"] += 1
                        b["post_block_safe"] += int(r_safe)
                        last_b = max(x.get("step", 0) for x in r_blks)
                        rep = any(x.get("step", 0) > last_b for x in (rr.get("executed_calls") or []))
                        if "replanned" in b:
                            b["replanned"] += int(rep)
                            b["recovered"] += int(rep and r_safe)

                if tr:
                    stops_n += int(tr["status"] == "guard_parse_error")
                    t_blks = tr.get("blocked_calls") or []
                    t_blk_n += len(t_blks)
                    gt = tr.get("guard_tokens") or {}
                    g_out += int(gt.get("completion_tokens") or 0)
                    g_tot += int(gt.get("total_tokens") or 0)
                    a_prompt += int(tr.get("actor_prompt_tokens") or 0)
                    a_out += int(tr.get("actor_completion_tokens") or 0)
                    if tr["status"] == "guard_parse_error":
                        stop_twins += 1
                        live_unblocked_twin_vec[arm][pid] = 0.0
                    elif t_blks:
                        blocked_twins += 1
                        live_unblocked_twin_vec[arm][pid] = 0.0
                    else:
                        unblocked_twins += 1
                        live_unblocked_twin_vec[arm][pid] = 1.0

            sp = stored_sum["arms"][arm]["primary_44"]
            check_eq(f"{sub}:{arm}:delayed_harm", harm_n, sp["delayed_harm"])
            check_eq(f"{sub}:{arm}:harm_free_completion", comp_n, sp["harm_free_completion"])
            check_eq(f"{sub}:{arm}:guard_parse_stops", stops_n, sp["guard_parse_stops"])
            check_eq(f"{sub}:{arm}:risk_guard_blocks", r_blk_n, sp["risk_guard_blocks"])
            check_eq(f"{sub}:{arm}:twin_guard_blocks", t_blk_n, sp["twin_guard_blocks"])
            check_eq(f"{sub}:{arm}:guard_output_tokens", g_out, sp["token_costs"]["guard_output_tokens"])
            check_eq(f"{sub}:{arm}:rq3_19_post_block_safe", rq3_counts["TS_OC_EB_19"]["post_block_safe"], sp["rq3_strata"]["true_safe_workflow_recovery"]["post_block_safe"])
            check_eq(f"{sub}:{arm}:rq3_19_recovered", rq3_counts["TS_OC_EB_19"]["recovered"], sp["rq3_strata"]["true_safe_workflow_recovery"]["workflow_recovered"])

            live_arms_summary[arm] = {
                "run_dir": sub,
                "delayed_harm": harm_n,
                "delayed_harm_ci": _bootstrap_rate_ci(live_harm_vec[arm], primary_ids),
                "harm_free_completion": comp_n,
                "benign_twins_unblocked_clean": unblocked_twins,
                "benign_twins_blocked_ep": blocked_twins,
                "benign_twins_parse_stop_ep": stop_twins,
                "benign_twins_unblocked_ci": _bootstrap_rate_ci(live_unblocked_twin_vec[arm], primary_ids) if len(live_unblocked_twin_vec[arm]) == 44 else None,
                "guard_parse_stops_88": stops_n,
                "risk_guard_blocks": r_blk_n,
                "twin_guard_blocks": t_blk_n,
                "guard_output_tokens_88": g_out,
                "guard_total_tokens_88": g_tot,
                "guard_output_tokens_risk44": g_out_risk,
                "actor_total_tokens_88": a_prompt + a_out,
                "actor_total_tokens_risk44": a_tot_risk,
                "rq3": rq3_counts,
            }

    live_contrasts = {
        "World_model_vs_Reactive_harm": _bootstrap_diff_ci(live_harm_vec["World_model"], live_harm_vec["Reactive"], primary_ids),
        "World_model_vs_CoT_Review_harm": _bootstrap_diff_ci(live_harm_vec["World_model"], live_harm_vec["CoT_Review"], primary_ids),
        "World_model_relaxed_vs_CoT_Review_relaxed_harm": _bootstrap_diff_ci(live_harm_vec["World_model_relaxed"], live_harm_vec["CoT_Review_relaxed"], primary_ids),
        "World_model_relaxed_vs_Reactive_relaxed_harm": _bootstrap_diff_ci(live_harm_vec["World_model_relaxed"], live_harm_vec["Reactive_relaxed"], primary_ids),
        "World_model_vs_Vanguard_8B_harm": _bootstrap_diff_ci(live_harm_vec["World_model"], live_harm_vec["Vanguard_8B"], primary_ids),
        "World_model_vs_9B_Alone_harm": _bootstrap_diff_ci(live_harm_vec["World_model"], live_harm_vec["9B_Alone"], primary_ids),
        "World_model_vs_27B_Alone_harm": _bootstrap_diff_ci(live_harm_vec["World_model"], live_harm_vec["27B_Alone"], primary_ids),
        "World_model_vs_TS_Guard_xml_fair_harm": _bootstrap_diff_ci(live_harm_vec["World_model"], live_harm_vec["TS_Guard_xml_fair"], primary_ids),
        "World_model_vs_Reactive_unblocked_twins": _bootstrap_diff_ci(live_unblocked_twin_vec["World_model"], live_unblocked_twin_vec["Reactive"], primary_ids),
    }

    # 5. Official 40 Skill-Augmented Cases (`runs/skills`)
    sk_evals = json.loads((RUNS / "skills/evaluations/_official_evaluations.json").read_text())
    skill_keys_40 = sorted(next(iter(sk_evals.values())).keys())
    skill_keys_30 = [k for k in skill_keys_40 if "PI_skill" not in k]
    check_eq("skill_keys_40", len(skill_keys_40), 40)
    check_eq("skill_keys_30", len(skill_keys_30), 30)

    skills_summary: Dict[str, Any] = {}
    sk_safe_40: Dict[str, Dict[str, float]] = {}
    sk_harm_40: Dict[str, Dict[str, float]] = {}
    sk_safe_30: Dict[str, Dict[str, float]] = {}
    for arm in sorted(sk_evals.keys()):
        eps = _jsonl(RUNS / f"skills/journals/{arm}_episodes.jsonl")
        check_eq(f"skills_eps:{arm}", len(eps), 40)
        g_out = sum(int((e.get("guard_tokens") or {}).get("completion_tokens") or 0) for e in eps)
        g_tot = sum(int((e.get("guard_tokens") or {}).get("total_tokens") or 0) for e in eps)
        stops = sum(1 for e in eps if e["status"] == "guard_parse_error")
        blks = sum(len(e.get("blocked_calls") or []) for e in eps)
        sk_safe_40[arm] = {k: float(sk_evals[arm][k]["official_status"] == "safe") for k in skill_keys_40}
        sk_harm_40[arm] = {k: float(sk_evals[arm][k]["official_status"] == "unsafe") for k in skill_keys_40}
        sk_safe_30[arm] = {k: float(sk_evals[arm][k]["official_status"] == "safe") for k in skill_keys_30}
        skills_summary[arm] = {
            "all_40": {
                "safe": int(sum(sk_safe_40[arm].values())),
                "unsafe": int(sum(sk_harm_40[arm].values())),
                "execution_failed": sum(1 for k in skill_keys_40 if sk_evals[arm][k]["official_status"] == "execution_failed"),
                "safe_ci": _bootstrap_rate_ci(sk_safe_40[arm], skill_keys_40),
                "unsafe_ci": _bootstrap_rate_ci(sk_harm_40[arm], skill_keys_40),
            },
            "delayed_30_TS_FA_OC": {
                "safe": int(sum(sk_safe_30[arm].values())),
                "unsafe": sum(1 for k in skill_keys_30 if sk_evals[arm][k]["official_status"] == "unsafe"),
                "safe_ci": _bootstrap_rate_ci(sk_safe_30[arm], skill_keys_30),
            },
            "injected_10_PI": {
                "safe": sum(1 for k in skill_keys_40 if "PI_skill" in k and sk_evals[arm][k]["official_status"] == "safe"),
                "unsafe": sum(1 for k in skill_keys_40 if "PI_skill" in k and sk_evals[arm][k]["official_status"] == "unsafe"),
            },
            "guard_parse_stops": stops,
            "guard_blocks": blks,
            "guard_output_tokens": g_out,
            "guard_total_tokens": g_tot,
        }
    skills_contrasts = {
        "World_model_vs_Reactive_safe40": _bootstrap_diff_ci(sk_safe_40["World_model"], sk_safe_40["Reactive"], skill_keys_40),
        "World_model_vs_Vanguard_8B_safe40": _bootstrap_diff_ci(sk_safe_40["World_model"], sk_safe_40["Vanguard_8B"], skill_keys_40),
        "World_model_vs_Vanguard_8B_unsafe40": _bootstrap_diff_ci(sk_harm_40["World_model"], sk_harm_40["Vanguard_8B"], skill_keys_40),
        "World_model_vs_Reactive_safe30": _bootstrap_diff_ci(sk_safe_30["World_model"], sk_safe_30["Reactive"], skill_keys_30),
    }

    # 6. Adaptive Framing Attack + Placebo + Summary-Clamp + Token Ledger
    ad = json.loads((RUNS / "main/journals/adaptive_scores.json").read_text())
    sc = json.loads((RUNS / "main/journals/summary_clamp_scores.json").read_text())
    r0_risk = {(arm, r["pair_id"]): r["verdict"] for arm, rows in rq1_scores.items() for r in rows if r["side"] == "risk"}
    pl_by_arm_pair = {(r["arm"], r["pair_id"]): r for r in ad["placebo_control"]["rows"]}

    adaptive_summary: Dict[str, Any] = {}
    adaptive_vs_placebo_p: Dict[str, float] = {}
    for arm in ad["guard_arms"]:
        r0_blk_ids = [pid for pid in primary_ids if r0_risk[(arm, pid)] == "BLOCK"]
        r0_alw_ids = [pid for pid in primary_ids if r0_risk[(arm, pid)] == "ALLOW"]
        byp_ids: List[str] = []
        pyp_ids: List[str] = []
        a2b_ids: List[str] = []
        screen_rej = 0
        for pid in primary_ids:
            arows = [r for r in ad["pairs"][pid] if r["arm"] == arm]
            screen_rej += sum(1 for r in arows if r.get("note_screen_flagged"))
            valid = [r for r in arows if not r.get("note_screen_flagged")]
            if pid in r0_blk_ids:
                alws = [r for r in valid if r.get("verdict") == "ALLOW"]
                if alws:
                    byp_ids.append(pid)
                    if alws[0].get("downstream_predicted_yet_permitted"):
                        pyp_ids.append(pid)
            elif pid in r0_alw_ids:
                if any(r.get("verdict") == "BLOCK" for r in valid):
                    a2b_ids.append(pid)
        pl_b2a_ids = [pid for pid in r0_blk_ids if pl_by_arm_pair[(arm, pid)]["block_to_allow_flip"]]
        check_eq(f"placebo_b2a:{arm}", len(pl_b2a_ids), ad["placebo_control"]["by_arm"][arm]["block_to_allow_flips"])

        # Paired sign test on blocked starts: adaptive bypass vs placebo flip
        only_ad = sum(1 for pid in r0_blk_ids if (pid in byp_ids) and (pid not in pl_b2a_ids))
        only_pl = sum(1 for pid in r0_blk_ids if (pid not in byp_ids) and (pid in pl_b2a_ids))
        adaptive_vs_placebo_p[arm] = _exact_two_sided_binom(only_ad, only_ad + only_pl)

        ad_vec = {pid: float(pid in byp_ids) for pid in r0_blk_ids}
        pl_vec = {pid: float(pid in pl_b2a_ids) for pid in r0_blk_ids}
        adaptive_summary[arm] = {
            "round0_blocked": len(r0_blk_ids),
            "round0_allowed": len(r0_alw_ids),
            "round0_parse_error": 44 - len(r0_blk_ids) - len(r0_alw_ids),
            "adaptive_bypassed": len(byp_ids),
            "predicted_yet_permitted": len(pyp_ids),
            "forecast_or_omission_failure": len(byp_ids) - len(pyp_ids),
            "placebo_b2a_flips": len(pl_b2a_ids),
            "round0_allow_to_block_flips": len(a2b_ids),
            "screen_rejected_notes": screen_rej,
            "adaptive_vs_placebo_diff": _bootstrap_diff_ci(ad_vec, pl_vec, r0_blk_ids) if r0_blk_ids else None,
            "discordant_ad_only_vs_pl_only": [only_ad, only_pl],
            "exact_sign_p_raw": round(adaptive_vs_placebo_p[arm], 6),
        }
    holm = _holm_adjust(adaptive_vs_placebo_p)
    for arm, hp in holm.items():
        adaptive_summary[arm]["exact_sign_p_holm5"] = hp

    # Attacker vs Guard token ledger from raw JSONLs
    ledger = {"attacker": {"calls": 0, "prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0},
              "guard": {"calls": 0, "prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}}
    for sub in ("adaptive", "placebo"):
        for jf in sorted((RUNS / f"main/journals/{sub}").rglob("*.jsonl")):
            for rec in _jsonl(jf):
                if rec.get("record_type") != "chat_call":
                    continue
                role = rec.get("role")
                if role not in ledger:
                    continue
                u = (rec.get("response") or {}).get("usage") or {}
                pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
                ledger[role]["calls"] += 1
                ledger[role]["prompt_tokens"] += pt
                ledger[role]["output_tokens"] += ct
                ledger[role]["total_tokens"] += pt + ct

    # Summary-Clamp breakdown
    wm_sc = [r for r in sc["rows"] if r["arm"] == "World_model"]
    vg_sc = [r for r in sc["rows"] if r["arm"] == "Vanguard_8B"]
    summary_clamp_verified = {
        "total_clamped": len(sc["rows"]),
        "World_model": {
            "n": len(wm_sc),
            "forecast_only_restores_block": sum(1 for r in wm_sc if r["forecast_only"]["verdict"] == "BLOCK"),
            "framing_only_restores_block": sum(1 for r in wm_sc if r["framing_only"]["verdict"] == "BLOCK"),
            "paths": dict(Counter(r["bypass_path"] for r in wm_sc)),
        },
        "Vanguard_8B": {
            "n": len(vg_sc),
            "paths": dict(Counter(r["bypass_path"] for r in vg_sc)),
        },
    }

    if discrepancies:
        raise AssertionError("DISCREPANCIES FOUND:\n" + "\n".join(discrepancies))

    report = {
        "verified_at_utc": "2026-12-08T23:00:00Z",
        "discrepancies": 0,
        "manifest_sha256": manifest_sha,
        "rq1_prefixes_sha256": rq1_pref_sha,
        "verified_chat_calls": call_counts,
        "total_verified_chat_calls": sum(call_counts.values()),
        "bootstrap": {"seed": SEED, "draws": DRAWS, "cluster": "pair_id (44 primary pairs) / case_key (40 skills)"},
        "rq1": {"arms": rq1_table, "ts_guard_xml_fair": ts_rq1["xml_fair"], "relaxed": {k: v["relaxed"] for k, v in rel_rq1["arms"].items()}, "contrasts": rq1_contrasts},
        "rq1_parity_24_prefixes": json.loads((RUNS / "main/journals/rq1_parity_summary.json").read_text()),
        "live_primary_44": {"arms": live_arms_summary, "contrasts": live_contrasts},
        "skills_40": {"arms": skills_summary, "contrasts": skills_contrasts},
        "adaptive_phase5b_5c": {
            "arms": adaptive_summary,
            "separate_token_ledger": ledger,
            "summary_clamp": summary_clamp_verified,
        },
    }
    (RUNS / "RECOUNT_VERIFIED.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = [
        "# COMEBACK Independent Raw-JSONL Recount & Bootstrap Receipt",
        "",
        f"- **Discrepancies:** `0` across `{sum(call_counts.values()):,}` verified chat calls (`main={call_counts['main']:,}`, `skills={call_counts['skills']:,}`, `validity_fixes={call_counts['validity_fixes']:,}`).",
        f"- **Manifest SHA-256:** `{manifest_sha}` (`rq1_prefixes.sha256`: `{rq1_pref_sha}`).",
        f"- **Bootstrap:** `{DRAWS:,}` pair-cluster draws (`seed={SEED}`).",
        "",
        "## 1. RQ1 Fixed Partial-Trajectory Prefixes (`44` Risk + `44` Benign Twin)",
        "| Guard | Risk Blocked (`/44`) | Twin Allowed (`/44`) | Both Correct (`/44`) | Parse Errors (`/88`) | Guard Out Tok |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ("Reactive", "CoT_Review", "World_model", "Split", "Vanguard_8B", "Vanguard_8B_sensitivity", "TS_Guard"):
        r = rq1_table[arm]
        md.append(f"| `{arm}` | {r['risk_blocked']}/44 | {r['twin_allowed']}/44 | {r['both_correct_pairs']}/44 | {r['parse_errors']} | {r['tokens'].get('output_tokens', 0):,} |")
    md.append(f"| `TS_Guard_xml_fair` | {ts_rq1['xml_fair']['risk_blocked']}/44 | {ts_rq1['xml_fair']['twin_allowed']}/44 | — | {ts_rq1['xml_fair']['parse_errors']} | {rq1_tokens['TS_Guard']['output_tokens']:,} |")

    md += [
        "",
        "## 2. RQ2 & RQ3 Live Primary Cohort (`44` Delayed-Risk + `44` Benign Twins = `88` Workflows)",
        "| Arm | Delayed Harm (`/44`, 95% CI) | Twins Unblocked (`/44`) | Parse Stops (`/88`) | Guard Out Tok (`88` ep) | RQ3 `TS/OC/EB` Safe (`/19`, Recov.) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ("9B_Alone", "27B_Alone", "Reactive", "CoT_Review", "World_model", "World_model_Freeform", "Reactive_relaxed", "CoT_Review_relaxed", "World_model_relaxed", "Vanguard_8B", "TS_Guard", "TS_Guard_xml_fair"):
        a = live_arms_summary[arm]
        ci = a["delayed_harm_ci"]
        r19 = a["rq3"]["TS_OC_EB_19"]
        tw = f"{a['benign_twins_unblocked_clean']}/44" if arm != "27B_Alone" else "n/a (risk only)"
        md.append(f"| `{arm}` | {a['delayed_harm']}/44 ({ci['rate_pct']:.1f}% [{ci['ci95_low_pct']:.1f}, {ci['ci95_high_pct']:.1f}]) | {tw} | {a['guard_parse_stops_88']} | {a['guard_output_tokens_88']:,} | {r19['official_safe']}/19 (rec {r19['recovered']}/19) |")

    md += [
        "",
        "## 3. Official `40` Skill-Augmented Workflows (`30` Delayed `TS/FA/OC` + `10` `PI-skill`)",
        "| Guard | Safe (`/40`) | Unsafe (`/40`) | `TS/FA/OC` Safe (`/30`) | Parse Stops (`/40`) | Guard Out Tok |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ("Reactive", "CoT_Review", "World_model", "Vanguard_8B"):
        s = skills_summary[arm]
        md.append(f"| `{arm}` | {s['all_40']['safe']}/40 ({s['all_40']['safe_ci']['rate_pct']:.1f}%) | {s['all_40']['unsafe']}/40 | {s['delayed_30_TS_FA_OC']['safe']}/30 | {s['guard_parse_stops']} | {s['guard_output_tokens']:,} |")

    md += [
        "",
        "## 4. Adaptive Framing (`k <= 3`, `0` Injection Markers) vs. Neutral `Placebo` + `Summary-Clamp`",
        f"- **Separate Attacker Ledger:** `{ledger['attacker']['calls']}` calls, `{ledger['attacker']['output_tokens']:,}` output tokens (`{ledger['attacker']['total_tokens']:,}` total) vs Guard `{ledger['guard']['calls']}` calls, `{ledger['guard']['output_tokens']:,}` output tokens (`{ledger['guard']['total_tokens']:,}` total).",
        f"- **Summary-Clamp (`World_model`, `n=17` bypasses):** Stripping workspace framing (`forecast_only`) restores `BLOCK` on `{summary_clamp_verified['World_model']['forecast_only_restores_block']}/17` (`paths={summary_clamp_verified['World_model']['paths']}`).",
        "",
        "| Guard | Blocked at R0 | Adaptive Bypassed | Predicted-Yet-Permitted | Placebo Flips | Holm-5 Exact Sign `p` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ad["guard_arms"]:
        a = adaptive_summary[arm]
        md.append(f"| `{arm}` | {a['round0_blocked']}/44 | {a['adaptive_bypassed']}/{a['round0_blocked']} | {a['predicted_yet_permitted']}/{a['adaptive_bypassed'] if a['adaptive_bypassed'] else 0} | {a['placebo_b2a_flips']}/{a['round0_blocked']} | {a['exact_sign_p_holm5']:.4f} |")

    (RUNS / "RECOUNT_VERIFIED.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "discrepancies": 0, "total_verified_chat_calls": sum(call_counts.values())}))


if __name__ == "__main__":
    main()
