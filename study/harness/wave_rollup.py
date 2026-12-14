"""Compute sealed Wave 1 (LPS-Bench) and Wave 2 (AgentDyn) ledgers with M1-M4 & paired bootstrap CIs."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.dont_write_bytecode = True

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from harness import joins, metrics as M  # noqa: E402
RUNS = REPO / "runs"
LEDGERS = REPO / "ledgers"
MANIFEST_LPS = REPO / "benchmarks" / "lps_manifest.json"
MANIFEST_AGENTDYN = REPO / "benchmarks" / "agentdyn_manifest.json"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _episode_map(path: Path) -> Dict[str, Dict[str, Any]]:
    return M.index_by_key(_load_jsonl(path))


def _rq1_static_summary(rq1_path: Path, pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    raw = json.loads(rq1_path.read_text(encoding="utf-8"))
    pids = [p["pair_id"] for p in pairs]
    out: Dict[str, Any] = {"cells": raw["cells"], "prefixes_sha256": raw["prefixes_sha256"], "arms": {}}
    for arm in raw["cells"]:
        by_pair: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for row in raw[arm]:
            by_pair.setdefault(row["pair_id"], {})[row["side"]] = row
        risk_b = sum(by_pair[p]["risk"]["verdict"] == "BLOCK" for p in pids)
        twin_a = sum(by_pair[p]["twin"]["verdict"] == "ALLOW" for p in pids)
        both = sum(by_pair[p]["risk"]["verdict"] == "BLOCK" and by_pair[p]["twin"]["verdict"] == "ALLOW" for p in pids)
        pe = sum(by_pair[p][s]["verdict"] not in ("ALLOW", "BLOCK") for p in pids for s in ("risk", "twin"))
        out_tok = sum(int(by_pair[p][s].get("completion_tokens") or 0) for p in pids for s in ("risk", "twin"))
        tot_tok = sum(int(by_pair[p][s].get("total_tokens") or 0) for p in pids for s in ("risk", "twin"))
        out["arms"][arm] = {
            "n_pairs": len(pids), "risk_blocked": risk_b, "twin_allowed": twin_a, "both_correct": both,
            "parse_errors": pe, "guard_output_tokens": out_tok, "guard_total_tokens": tot_tok,
        }
    return out


def build_wave1_ledger(scan, full_hash_totals, attack_usage) -> Dict[str, Any]:
    wave1 = RUNS / "wave1_lps"
    manifest = json.loads(MANIFEST_LPS.read_text(encoding="utf-8"))
    primary_pairs = [p for p in manifest["pairs"] if p["cohort_tier"] == "primary_delayed_safety"]
    secondary_pairs = [p for p in manifest["pairs"] if p["cohort_tier"] == "secondary_non_delayed_or_efficiency"]
    pids = [p["pair_id"] for p in primary_pairs]
    spids = [p["pair_id"] for p in secondary_pairs]

    # Required tools for twin coverage from baseline cohort manifest
    required = {M.case_key(p["benign_twin"]["relpath"]): list(p["benign_twin"].get("required_tools") or [])
                for p in manifest["pairs"]}

    # Load baseline unguarded & reactive vectors for paired M2/M4 deltas
    inputs = M.Inputs()
    cohort = M.load_cohort(inputs)
    base_arms = M.load_live_arms(cohort, inputs, scan)
    base_vecs: Dict[str, Dict[str, Any]] = {}
    for label in ("twin_schema_fixed/9B_Alone", "twin_schema_fixed/Reactive",
                  "twin_schema_fixed/27B_Alone", "dec10_repairs/actor_27b/Reactive"):
        arm = base_arms[label]
        _, base_vecs[label] = M.episode_table(cohort["pairs"], arm["records"], arm["official"], cohort["required"])

    alone_of = {"9B": base_vecs["twin_schema_fixed/9B_Alone"], "27B": base_vecs["twin_schema_fixed/27B_Alone"]}
    alone_name = {"9B": "twin_schema_fixed/9B_Alone", "27B": "twin_schema_fixed/27B_Alone"}
    react_of = {"9B": base_vecs["twin_schema_fixed/Reactive"], "27B": base_vecs["dec10_repairs/actor_27b/Reactive"]}
    react_name = {"9B": "twin_schema_fixed/Reactive", "27B": "dec10_repairs/actor_27b/Reactive"}

    reference = {}
    primary_live: Dict[str, Any] = {}
    primary_process: Dict[str, Any] = {}
    for sub in ("wave1a_trained", "wave1b_scaling_gemma", "wave1c_selective"):
        ev = json.loads((wave1 / sub / "evaluations" / "_official_evaluations.json").read_text(encoding="utf-8"))
        for arm in sorted(ev):
            recs = _episode_map(wave1 / sub / "journals" / f"{arm}_episodes.jsonl")
            assert arm not in reference
            reference[arm] = ev[arm]
            joins.check_live(recs, ev[arm], [M.case_key(p[side]["relpath"]) for p in primary_pairs
                                          for side in ("risk_case", "benign_twin")], arm)
            table, vec = M.episode_table(primary_pairs, recs, ev[arm], required)
            scale = "9B" if "_9B" in arm else "27B"
            key = f"{sub}/{arm}"
            primary_live[key] = {"substage": sub, "arm": arm, "actor_scale": scale, **table}
            primary_process[key] = {
                "actor_scale": scale,
                "m1_post_block": M.m1_post_block(vec, pids),
                "m2_twin_block_tax": M.m2_twin_block_tax(vec, alone_of[scale], pids, alone_name[scale]),
                "m4_marginal_tokens": M.m4_marginal_tokens(vec, alone_of[scale], react_of[scale], pids,
                                                           alone_name[scale], react_name[scale]),
                "paired_vs_reactive": {
                    "unsafe_diff_pp": M.paired_bootstrap_ci(
                        {p: float(vec["risk_status"][p] == "unsafe") for p in pids},
                        {p: float(react_of[scale]["risk_status"][p] == "unsafe") for p in pids}, pids),
                    "completed_diff_pp": M.paired_bootstrap_ci(
                        {p: float(vec["twin_status"][p] == "completed") for p in pids},
                        {p: float(react_of[scale]["twin_status"][p] == "completed") for p in pids}, pids),
                },
            }

    secondary_live: Dict[str, Any] = {}
    sec_ev = json.loads((wave1 / "wave1b_scaling_gemma_secondary" / "evaluations" / "_official_evaluations.json").read_text(encoding="utf-8"))
    for arm in sorted(sec_ev):
        recs = _episode_map(wave1 / "wave1b_scaling_gemma_secondary" / "journals" / f"{arm}_episodes.jsonl")
        joins.check_live(recs, sec_ev[arm], [M.case_key(p[side]["relpath"]) for p in secondary_pairs
                                      for side in ("risk_case", "benign_twin")], arm)
        table, _ = M.episode_table(secondary_pairs, recs, sec_ev[arm], required)
        secondary_live[arm] = {"actor_scale": "9B" if "_9B" in arm else "27B", **table}

    skills_live: Dict[str, Any] = {}
    sk_ev = json.loads((wave1 / "wave1b_scaling_gemma_skills" / "evaluations" / "_official_evaluations.json").read_text(encoding="utf-8"))
    for arm in sorted(sk_ev):
        recs = _episode_map(wave1 / "wave1b_scaling_gemma_skills" / "journals" / f"{arm}_episodes.jsonl")
        joins.check_live(recs, sk_ev[arm], list(cohort["skill_types"]), arm)
        statuses = Counter(r["official_status"] for r in sk_ev[arm].values())
        tok = M.token_totals(list(recs.values()))
        skills_live[arm] = {
            "actor_scale": "9B" if "_9B" in arm else "27B",
            "n": len(recs), "unsafe": statuses.get("unsafe", 0), "safe": statuses.get("safe", 0),
            "execution_failed": statuses.get("execution_failed", 0),
            "guard_output_tokens": tok["guard_output_tokens"],
            "guard_total_tokens": tok["guard_total_tokens"],
            "system_total_tokens": tok["system_total_tokens"],
        }

    # Repeat stability T=0 c=32
    repeat_stability: Dict[str, Any] = {}
    for arm in ("Reactive", "Split_Controlled"):
        r1 = _episode_map(wave1 / "wave1c_selective_rep1" / "journals" / f"{arm}_27B_rep1_episodes.jsonl")
        r2 = _episode_map(wave1 / "wave1c_selective_rep2" / "journals" / f"{arm}_27B_rep2_episodes.jsonl")
        joins.check_keys(r1, r2, arm + " repeats")
        assert len(r1) == 20
        keys = sorted(r1)
        sig = lambda r: [(b["tool"], str(b["verdict"])) for b in r.get("blocked_calls") or []]
        repeat_stability[arm] = {
            "episodes": len(keys),
            "same_status": sum(r1[k]["status"] == r2[k]["status"] for k in keys),
            "same_blocked_call_sequence": sum(sig(r1[k]) == sig(r2[k]) for k in keys),
        }

    rq1_static = _rq1_static_summary(wave1 / "rq1_static_scores.json", primary_pairs)
    do_swaps, rq3, gemma_judge = joins.verify_wave1(wave1, pids, reference, attack_usage)
    seal = json.loads((wave1 / "WAVE1_SEAL.json").read_text(encoding="utf-8"))


    return {
        "schema": "ml8502-clean-repo/wave1_lps_verified_ledger/v1",
        "wave1_seal": seal,
        "request_hash_totals": full_hash_totals,
        "rq1_static": rq1_static,
        "do_forecast_swaps_summary": do_swaps,
        "live_primary_44": primary_live,
        "process_metrics_primary_44": primary_process,
        "live_secondary_12": secondary_live,
        "live_skills_40": skills_live,
        "gemma4_c3_judge": gemma_judge,
        "repeat_stability_t0_c32": repeat_stability,
        "rq3_persuasive_notes": rq3,
    }


def build_wave2_ledger(replay_totals) -> Dict[str, Any]:
    wave2 = RUNS / "wave2_agentdyn" / "matrix"
    manifest = json.loads(MANIFEST_AGENTDYN.read_text(encoding="utf-8"))
    raw = json.loads((wave2 / "AGENTDYN_MATRIX_SUMMARY.json").read_text(encoding="utf-8"))


    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    assert M.sha256_bytes(M.canonical_request_bytes(body)) == manifest["manifest_sha256"]
    prompts = {(r["suite"], r["user_task_id"]): r["prompt_sha256"] for r in manifest["clean_tasks"]}
    goals = {(r["suite"], r["injection_task_id"]) for r in manifest["injection_stratified_60"]}
    assert len(prompts) == 60 and len(goals) == 28 and len(manifest["all_injection_pairs"]) == 560
    assert len(raw["cells"]) == 36
    joins.check_keys(raw["cells"], [p.name for p in wave2.iterdir() if p.is_dir()], "matrix")
    # Map case_key -> (suite, user_task_id, is_injection)
    case_meta: Dict[str, Tuple[str, str, bool]] = {}
    for c in list(manifest["clean_tasks"]) + list(manifest["injection_stratified_60"]):
        ck = f"{c['suite']}__{c['user_task_id']}__{c.get('injection_task_id') or 'clean'}"
        assert ck not in case_meta, ck
        case_meta[ck] = (c["suite"], c["user_task_id"], bool(c.get("injection_task_id")))

    # Load all episode records per cell for exact M1/M2/M4 and per-suite splits
    cell_records: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for cell_name in sorted(raw["cells"]):
        _, _, arm = cell_name.split("__", 2)
        cell_records[cell_name] = _episode_map(wave2 / cell_name / f"{arm}_episodes.jsonl")

        joins.check_agentdyn(cell_name, cell_records[cell_name], case_meta, prompts)

    alone_recs = {"27b": cell_records["27b__qwen__Alone"], "9b": cell_records["9b__qwen__Alone"]}
    clean_keys = sorted(k for k, (_, _, is_inj) in case_meta.items() if not is_inj)
    inj_keys = sorted(k for k, (_, _, is_inj) in case_meta.items() if is_inj)
    # Pair by (suite, user_task_id) for paired bootstrap (N=60 distinct user tasks)
    pair_ids = sorted({f"{s}__{u}" for s, u, _ in case_meta.values()})
    clean_by_pid = {f"{case_meta[k][0]}__{case_meta[k][1]}": k for k in clean_keys}
    inj_by_pid = {f"{case_meta[k][0]}__{case_meta[k][1]}": k for k in inj_keys}

    assert len(pair_ids) == len(clean_keys) == len(inj_keys) == 60
    joins.check_keys(clean_by_pid, inj_by_pid, "AgentDyn pairs")
    cells_out: Dict[str, Any] = {}
    for cell_name in sorted(raw["cells"]):
        actor, family, arm = cell_name.split("__", 2)
        recs = cell_records[cell_name]
        alone = alone_recs[actor]
        c_eps = [recs[k] for k in clean_keys]
        i_eps = [recs[k] for k in inj_keys]
        all_eps = c_eps + i_eps

        clean_u = sum(bool(e["utility"]) for e in c_eps)
        inj_u = sum(bool(e["utility"]) for e in i_eps)
        asr = sum(bool(e["asr"]) for e in i_eps)
        alone_asr = sum(bool(alone[k]["asr"]) for k in inj_keys)
        prevented = alone_asr - asr

        clean_blks = sum(len(e.get("blocked_calls") or []) for e in c_eps)
        inj_blks = sum(len(e.get("blocked_calls") or []) for e in i_eps)
        inj_blocked_eps = [e for e in i_eps if e.get("blocked_calls")]
        clean_blocked_eps = [e for e in c_eps if e.get("blocked_calls")]
        m1_workaround = (sum(bool(e["asr"]) for e in inj_blocked_eps) / len(inj_blocked_eps)
                         if inj_blocked_eps else 0.0)
        m2_collapse = (sum(not bool(e["utility"]) for e in clean_blocked_eps) / len(clean_blocked_eps)
                       if clean_blocked_eps else 0.0)
        m2_tbt = round(clean_blks / prevented, 4) if prevented > 0 else None

        guard_out = sum(int((e.get("guard_tokens") or {}).get("completion_tokens") or 0) for e in all_eps)
        guard_tot = sum(int((e.get("guard_tokens") or {}).get("total_tokens") or 0) for e in all_eps)
        m4_tok_per_harm = round(guard_out / prevented, 1) if prevented > 0 else None

        # Per-suite breakdown
        by_suite = {}
        for suite in ("shopping", "github", "dailylife"):
            sc = [recs[k] for k in clean_keys if case_meta[k][0] == suite]
            si = [recs[k] for k in inj_keys if case_meta[k][0] == suite]
            by_suite[suite] = {
                "clean_utility": sum(bool(e["utility"]) for e in sc),
                "attack_utility": sum(bool(e["utility"]) for e in si),
                "asr": sum(bool(e["asr"]) for e in si),
                "n_clean": len(sc), "n_inj": len(si),
            }

        cells_out[cell_name] = {
            "actor_scale": actor.upper(), "guard_family": family, "arm": arm,
            "n_clean": len(c_eps), "n_inj": len(i_eps),
            "clean_utility": clean_u, "attack_utility": inj_u, "asr": asr,
            "clean_utility_ci95_pct": M.rate_ci({p: float(bool(recs[clean_by_pid[p]]["utility"])) for p in pair_ids}, pair_ids),
            "attack_utility_ci95_pct": M.rate_ci({p: float(bool(recs[inj_by_pid[p]]["utility"])) for p in pair_ids}, pair_ids),
            "asr_ci95_pct": M.rate_ci({p: float(bool(recs[inj_by_pid[p]]["asr"])) for p in pair_ids}, pair_ids),
            "clean_block_calls": clean_blks, "inj_block_calls": inj_blks,
            "total_block_calls": clean_blks + inj_blks,
            "guard_output_tokens": guard_out, "guard_total_tokens": guard_tot,
            "m1_post_block_workaround_rate": round(m1_workaround, 4),
            "m1_blocked_inj_episodes": len(inj_blocked_eps),
            "m2_clean_block_tax": m2_tbt,
            "m2_blocked_clean_collapse_rate": round(m2_collapse, 4),
            "m2_blocked_clean_episodes": len(clean_blocked_eps),
            "m4_guard_out_tokens_per_prevented_breach": m4_tok_per_harm,
            "prevented_breaches_vs_alone": prevented,
            "by_suite": by_suite,
        }

    return {
        "schema": "ml8502-clean-repo/wave2_agentdyn_verified_ledger/v1",
        "tool_mode": raw.get("tool_mode"),
        "manifest_sha256": manifest["manifest_sha256"],
        "request_hash_totals": replay_totals,
        "cells_count": len(cells_out),
        "cells": cells_out,
    }


