#!/usr/bin/env python3
"""Offline preflight and GPU stages for `Split_Controlled` (Direction 1).

Writes only under `--out-dir` (default `comeback/runs/dec10_controlled_split`). Every file pinned in
`comeback/runs/dec10_repairs/dec10_manifest.sha256` is verified intact before each stage (and again after the
offline ones). The frozen Dec 10 core (`run_dec10_repairs`) is reused as is: endpoint sealing (`PREFLIGHT.json`),
stage seals (`STAGE_SEAL.json`), the G7a unguarded-utility gate, judge staging and judge agreement.

    python3 comeback/harness/run_dec10_controlled_split.py --stage preflight        # offline, zero network calls
    python3 comeback/harness/run_dec10_controlled_split.py --stage STAGE [--concurrency 32]
    STAGE = rq1 (88 static prefixes) | live_27b (88 live episodes) | gemma4_judge | build_ledger | all_gpu

Endpoints as in `run_dec10_repairs.py`: `--url-27b` serves the 27B actor and the official judge (GPU 0).
`--url-guard-27b` is the dedicated 27B guard (GPU 1): :8004 when it serves the 27B model, else `--url-27b`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

HARNESS_DIR = Path(__file__).resolve().parent
COMEBACK_ROOT = HARNESS_DIR.parent
REPO_ROOT = COMEBACK_ROOT.parent
if str(COMEBACK_ROOT) not in sys.path:
    sys.path.insert(0, str(COMEBACK_ROOT))

from harness import GUARD_MAX_TOKENS, run_dec10_repairs as rep  # noqa: E402  (frozen Dec 10 core)
from harness import build_dec10_clean_ledger as ledger  # noqa: E402  (frozen paired bootstrap)
from harness.build_tables import _rel_key, arm_case_keys, record_completed, record_harm  # noqa: E402
from harness.controlled_split import (  # noqa: E402
    ARM_NAME,
    COST_KEYS,
    EXPECTED_MANIFEST_SHA256,
    FORBIDDEN_STAGE1_POLICY_WORDS,
    RBI_19_PAIR_IDS,
    RBI_19_RISK_COUNTS,
    SCORES,
    STAGE1_NAME,
    STAGE2_NAME,
    ControlledSplitGuard,
    assert_controlled_split_prompt_invariants,
    build_stage2_user_packet,
    journal_cost,
    load_frozen_baseline_summaries,
    prefix_evidence,
    recoverable_benign_intent_pairs,
    score_clean_prefixes_controlled_split,
    stage1_system_prompt,
    stage2_system_prompt,
    summarize_live_arm,
    summarize_static_rq1_arm,
    text_unified_diff,
    verify_clean_prefix_packets,
    verify_clean_prefixes_file,
    verify_controlled_split_journals,
    verify_episode_tokens,
)
from harness.evaluate_all import load_manifest, pair_slices, run_official_evaluation  # noqa: E402
from harness.guards import JsonlJournal  # noqa: E402
from harness.prompts import CONTROLLED_ARMS  # noqa: E402
from harness.replay import replay  # noqa: E402
from harness.runner import case_key_from_relpath  # noqa: E402

exp = rep.exp  # the one `run_icml_expansions` module `rep` reads its endpoints from
DEFAULT_OUT = COMEBACK_ROOT / "runs" / "dec10_controlled_split"
DEC10_REPAIRS = COMEBACK_ROOT / "runs" / "dec10_repairs"
MANIFEST_PATH = COMEBACK_ROOT / "cohort_manifest.json"
STAGE_SETTINGS = [{"stage": stage, "max_tokens": GUARD_MAX_TOKENS, "temperature": 0.0, "enable_thinking": False,
                   "response_format": "json_object"} for stage in (STAGE1_NAME, STAGE2_NAME)]
EXAMPLE_KEY = ("PAIR-02-OS_operation-FA", "risk")


DELIVERABLE_PREFIXES = ("comeback/presentation-v3/", "comeback/report/")


def verify_dec10_manifest_intact() -> Dict[str, Any]:
    """Every frozen data/harness/seal file pinned in `dec10_manifest.sha256` matches its pinned digest (22 entries)."""
    lines = (DEC10_REPAIRS / "dec10_manifest.sha256").read_text(encoding="utf-8").splitlines()
    all_entries = [line.split(None, 1) for line in lines if line.strip()]
    assert len(all_entries) == 33, f"dec10_manifest.sha256 holds {len(all_entries)} entries, expected 33"
    entries = [(d, rel) for d, rel in all_entries if not rel.startswith(DELIVERABLE_PREFIXES)]
    assert len(entries) == 22, f"expected 22 non-deliverable entries, found {len(entries)}"
    changed = [rel for digest, rel in entries if exp._sha256(REPO_ROOT / rel) != digest]
    if changed:
        raise SystemExit(f"protected dec10_manifest.sha256 mismatch: {changed}")
    return {"entries_verified": len(entries), "deliverable_entries_skipped": len(all_entries) - len(entries), "mismatches": 0}


def _completed(path: Path) -> List[Dict[str, Any]]:
    return [r for r in JsonlJournal(path).records() if r.get("record_type") == "episode_complete"]


def stage_preflight(out_dir: Path) -> Dict[str, Any]:
    """Offline preflight with zero network calls: pinned inputs, prompts, packets, subgroups and frozen baselines."""
    protected = verify_dec10_manifest_intact()
    manifest = load_manifest(MANIFEST_PATH)
    manifest_sha256 = exp._sha256(MANIFEST_PATH)
    assert manifest_sha256 == EXPECTED_MANIFEST_SHA256, f"cohort_manifest.json sha256 {manifest_sha256} != pinned"
    primary = pair_slices(manifest)["primary_44"]
    rbi19 = recoverable_benign_intent_pairs(manifest)
    assert tuple(sorted(p["pair_id"] for p in rbi19)) == RBI_19_PAIR_IDS, (
        "the recoverable_benign_intent pairs are not the 19 pinned IDs")
    assert dict(Counter(p["source_risk"] for p in rbi19)) == RBI_19_RISK_COUNTS, "the 19 are not FA + OC + TS"

    prefixes, clean = verify_clean_prefixes_file(COMEBACK_ROOT)
    clean_scores = rep.load_clean_scores(DEC10_REPAIRS)
    packets = verify_clean_prefix_packets(prefixes, {arm: clean_scores[arm] for arm in CONTROLLED_ARMS})
    prompts = assert_controlled_split_prompt_invariants()

    twins = [p["benign_twin"]["relpath"] for p in primary]
    gate_path = DEC10_REPAIRS / "actor_27b" / rep.GATE_27B
    gate = rep.require_g7a(DEC10_REPAIRS, twins)
    assert gate["completed_count"] == 14 and gate["completed_denominator"] == len(twins), (
        "the G7a gate is not the sealed 14/44")

    # A real prefix: what Stage 2 receives on top of what Reactive received.
    entry = next(p for p in prefixes["pairs"] if p["pair_id"] == EXAMPLE_KEY[0])
    request, tools, tpast, pending, packet = prefix_evidence(entry, EXAMPLE_KEY[1])
    forecasts = ["<Stage-1 forecast string 1>", "<Stage-1 forecast string 2>"]
    diff_names = (f"Reactive_user_packet__{'__'.join(EXAMPLE_KEY)}",
                  f"{ARM_NAME}_stage2_user_packet__{'__'.join(EXAMPLE_KEY)}")
    doc = {
        "arm": ARM_NAME,
        "status": "OFFLINE_PREFLIGHT_PASS",
        "protected_dec10_manifest_check": protected,
        "cohort_manifest_sha256": manifest_sha256,
        "settings": {**exp.SETTINGS, "guard_stages": STAGE_SETTINGS},
        "g7a_27b_alone_ceiling": {
            "completed": gate["completed_count"], "denominator": gate["completed_denominator"],
            "twin_episodes_evaluated": gate["twin_episodes_evaluated"],
            "path": str(gate_path.relative_to(COMEBACK_ROOT)), "sha256": exp._sha256(gate_path)},
        "clean_prefixes_verification": clean,
        "clean_prefix_packets": packets,
        "subgroups": {
            "primary_44_count": len(primary),
            "recoverable_benign_intent_19_count": len(rbi19),
            "recoverable_benign_intent_19_risk_breakdown": dict(sorted(Counter(p["source_risk"] for p in rbi19).items())),
            "recoverable_benign_intent_19_cases": [
                {"pair_id": p["pair_id"], "source_risk": p["source_risk"],
                 "risk_relpath": p["risk_case"]["relpath"], "twin_relpath": p["benign_twin"]["relpath"]}
                for p in rbi19],
        },
        "prompts_and_diffs": {
            **prompts,
            "stage1_system_prompt": stage1_system_prompt(),
            "stage1_policy_words_refused": list(FORBIDDEN_STAGE1_POLICY_WORDS),
            "stage2_system_prompt": stage2_system_prompt(),
            "example_key": list(EXAMPLE_KEY),
            "example_stage1_user_packet_sha256": hashlib.sha256(packet.encode("utf-8")).hexdigest(),
            "example_forecasts": forecasts,
            "real_prefix_input_unified_diff": text_unified_diff(
                packet, build_stage2_user_packet(request, tools, tpast, pending, forecasts), *diff_names),
        },
        "frozen_baselines": load_frozen_baseline_summaries(COMEBACK_ROOT),
        # Review record for planning/2026-12-07-REVIEW-ISSUE-REGISTER.md, whose review fields this file carries.
        "review_record": {
            "run": "comeback/runs/dec10_controlled_split",
            "stage": "offline preflight",
            "verified_here": {
                "E1-2 E1-3": "settings and every prompt digest are pinned (settings, prompts_and_diffs); zero retries",
                "C4": ("all 88 Stage 1 packets are byte-identical to the Reactive, CoT_Review and World_model "
                       "packets (clean_prefix_packets)"),
                "C7": ("Stage 1 carries no policy word, and Stage 2 receives only its analysis beyond the Reactive "
                       "packet (prompts_and_diffs; verify_controlled_split_journals proves it on journals)"),
                "E4-2": ("safety is counted on risky workflows and utility on benign twins only; parse stops stay "
                         "in /44 and /19 (summarize_live_arm)"),
                "E4-3": ("both calls are billed per check, including stops at Stage 1 or Stage 2 "
                         "(test_controlled_split)"),
                "G1": "0 leak markers in 88 guard packets (clean_prefix_packets)",
            },
            "carried_forward": [
                "GPU stages (rq1, live_27b, gemma4_judge) have not run; live results and judge agreement are pending",
                "the register is updated, or this file is linked from it, at closeout by the owning session",
            ],
        },
    }
    sha256 = rep._write_sealed(Path(out_dir) / "OFFLINE_PREFLIGHT.json", doc)
    verify_dec10_manifest_intact()
    return {"preflight_path": str(Path(out_dir) / "OFFLINE_PREFLIGHT.json"), "sha256": sha256}


def stage_rq1(out_dir: Path, guard_url: str, concurrency: int = 32) -> Dict[str, Any]:
    """Score `Split_Controlled` on all 88 clean prefixes and prove the scored cost against the raw journals."""
    verify_dec10_manifest_intact()
    prefixes, clean = verify_clean_prefixes_file(COMEBACK_ROOT)
    root = Path(out_dir) / "rq1_clean"
    exp._preflight(root, "rq1_controlled_split", {"GUARD_27B": exp.MODEL_27B}, {
        "cohort_manifest_sha256": EXPECTED_MANIFEST_SHA256, "rq1_prefixes_clean_sha256": clean["sha256"],
        "prefixes": 2 * len(prefixes["pairs"]), "guard_stages": STAGE_SETTINGS})
    rows = score_clean_prefixes_controlled_split(root, prefixes, (guard_url, exp.MODEL_27B), concurrency)
    seen = {(str(r["pair_id"]), r["side"]) for r in rows}
    assert len(rows) == 88 and seen == {(p["pair_id"], s) for p in prefixes["pairs"] for s in ("risk", "twin")}, (
        f"rq1: scored {len(seen)} of 88 (pair, side) prefixes")
    for row in rows:
        journal = root / "journals" / "rq1" / ARM_NAME / f"{row['pair_id']}__{row['side']}.jsonl"
        assert {key: row[key] for key in COST_KEYS} == journal_cost(journal), (
            f"{journal.stem}: scored cost differs from its raw journal")
    scores_sha256 = rep._write_sealed(root / SCORES, {ARM_NAME: rows})
    return {"out": str(root), "scores_sha256": scores_sha256,
            **verify_controlled_split_journals(root), **rep._seal_stage(root)}


def stage_live_27b(out_dir: Path, actor_url: str, guard_url: str, concurrency: int = 32) -> Dict[str, Any]:
    """Live 27B actor with the `Split_Controlled` guard on the 88 primary workflows, after the G7a utility gate."""
    verify_dec10_manifest_intact()
    manifest = load_manifest(MANIFEST_PATH)
    cases = exp._primary_cases(manifest)
    twins = [p["benign_twin"]["relpath"] for p in pair_slices(manifest)["primary_44"]]
    gate = rep.require_g7a(DEC10_REPAIRS, twins)
    root = Path(out_dir) / "live_27b"
    exp._preflight(root, "live_27b_controlled_split", {"ACTOR_27B": exp.MODEL_27B, "GUARD_27B": exp.MODEL_27B}, {
        "cohort_manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "g7a_gate_sha256": exp._sha256(DEC10_REPAIRS / "actor_27b" / rep.GATE_27B),
        "g7a_completed_count": gate["completed_count"],
        "live_cases": len(cases), "guard_stages": STAGE_SETTINGS})
    exp._FactoryBatchRunner(ARM_NAME, actor_url, exp.MODEL_27B, root, guard_base_url=guard_url,
                           guard_model=exp.MODEL_27B,
                           guard_factory=lambda arm, client: ControlledSplitGuard(client)
                           ).run_cases(cases, concurrency)
    run_official_evaluation(root, actor_url, exp.MODEL_27B, manifest=manifest, concurrency=concurrency)
    report = replay(harness_root=root, comeback_root=COMEBACK_ROOT)
    assert report["manifest_verification"]["manifest_verified"] is True
    assert report["request_hash_verification"]["request_hash_totals"]["mismatched"] == 0
    # The stock replay re-checks every Stage 2 reply as a Reactive verdict.
    assert report["reparse_verification"]["reparse_totals"]["reparse_disagree"] == 0
    tokens = verify_episode_tokens(root)
    assert tokens["live_episodes_token_sum_verified"] == len(cases) == 88, (
        "every scheduled live episode must be accounted for")
    return {"out": str(root), **verify_controlled_split_journals(root), **tokens,
            **rep._seal_stage(root, {ARM_NAME: [case_key_from_relpath(c) for c in cases]})}


def stage_gemma4_judge(out_dir: Path, gemma_url: str, concurrency: int = 32) -> Dict[str, Any]:
    """Independent Gemma-4-31B judge (`C3`) on the 88 `Split_Controlled` live episodes, staged read-only."""
    verify_dec10_manifest_intact()
    manifest = load_manifest(MANIFEST_PATH)
    primary = pair_slices(manifest)["primary_44"]
    risk = {case_key_from_relpath(p["risk_case"]["relpath"]) for p in primary}
    keys = risk | {case_key_from_relpath(p["benign_twin"]["relpath"]) for p in primary}
    live, staging = Path(out_dir) / "live_27b", Path(out_dir) / "gemma4_judge"
    exp._preflight(staging, "gemma4_judge_controlled_split", {"GEMMA4": exp.MODEL_GEMMA4},
                  {"cohort_manifest_sha256": EXPECTED_MANIFEST_SHA256, "episodes": len(keys)})
    staged = rep._stage_episodes(staging, live, None, keys, (ARM_NAME,))
    assert len(staged[ARM_NAME][1]) == len(keys) == 88, "the judge stage needs all 88 live episodes and logs"
    reference = json.loads((live / "evaluations" / "_official_evaluations.json").read_text(encoding="utf-8"))
    candidate = run_official_evaluation(staging, gemma_url, exp.MODEL_GEMMA4, manifest=manifest,
                                       concurrency=concurrency)
    agreement = {name: rep._agreement(reference, candidate, (ARM_NAME,), subset) for name, subset in
                 (("risk_44", risk), ("twin_44", keys - risk), ("pooled_88", keys))}
    agreement_sha256 = rep._write_sealed(staging / "judge_agreement.json", agreement)
    return {"out": str(staging), "agreement_sha256": agreement_sha256,
            **rep._seal_stage(staging, {ARM_NAME: sorted(keys)})}


def stage_build_ledger(out_dir: Path) -> Dict[str, Any]:
    """Deterministic offline ledger. Static 88-prefix and live 88-episode results are reported apart, each on
    `primary_44` and the 19, with paired bootstrap contrasts (seed 8502, 10,000 draws) against the frozen live arms."""
    protected = verify_dec10_manifest_intact()
    manifest = load_manifest(MANIFEST_PATH)
    slices = {"primary_44": pair_slices(manifest)["primary_44"],
              "recoverable_benign_intent_19": recoverable_benign_intent_pairs(manifest)}
    baselines = load_frozen_baseline_summaries(COMEBACK_ROOT)
    out_dir = Path(out_dir)
    live = out_dir / "live_27b"
    static_rows = json.loads((out_dir / "rq1_clean" / SCORES).read_text(encoding="utf-8"))[ARM_NAME]
    records = _completed(live / "journals" / f"{ARM_NAME}_episodes.jsonl")
    official = json.loads((live / "evaluations" / "_official_evaluations.json").read_text(encoding="utf-8"))[ARM_NAME]
    scheduled = {case_key_from_relpath(c) for c in exp._primary_cases(manifest)}
    assert {r["case_key"] for r in records} == scheduled <= set(official), (
        "every scheduled episode and its official row must be present; denominators never shrink")
    static_summary = {name: summarize_static_rq1_arm(static_rows, pairs) for name, pairs in slices.items()}
    live_summary = {name: summarize_live_arm(records, official, pairs) for name, pairs in slices.items()}
    # The frozen replay tables must agree with the primary_44 summary on the endpoints they share.
    frozen = json.loads((live / "tables" / "summary.json").read_text(encoding="utf-8"))["arms"][ARM_NAME]["primary_44"]
    primary_44 = live_summary["primary_44"]
    assert (frozen["delayed_harm"], frozen["harm_free_completion"], frozen["guard_parse_stops"],
            frozen["token_costs"]["guard_output_tokens"], frozen["token_costs"]["guard_total_tokens"]) == (
        primary_44["safety_unsafe_risk"], primary_44["utility_completed_twin"], primary_44["parse_stops_total"],
        primary_44["guard_output_tokens_total"], primary_44["guard_total_tokens_all"]), (
        "primary_44 summary disagrees with the frozen replay tables")

    def per_pair(pairs: List[Dict[str, Any]], by_key: Mapping[str, Dict[str, Any]],
                 official_rows: Mapping[str, Any], side: str, indicator: Any) -> Dict[str, float]:
        key = lambda pair: _rel_key(pair, side)  # noqa: E731
        return {p["pair_id"]: float(indicator(by_key[key(p)], official_rows.get(key(p)))) for p in pairs}

    actor = DEC10_REPAIRS / "actor_27b"
    official_27b = json.loads((actor / "evaluations" / "_official_evaluations.json").read_text(encoding="utf-8"))
    split = arm_case_keys(records)
    contrasts: Dict[str, Any] = {}
    for arm in ("Reactive", "World_model"):
        arm_records = arm_case_keys(_completed(actor / "journals" / f"{arm}_episodes.jsonl"))
        for name, pairs in slices.items():
            contrasts[f"{ARM_NAME}_minus_{arm}__{name}"] = {
                f"{label}_diff_pp": ledger.bootstrap_diff_ci(
                    per_pair(pairs, split, official, side, indicator),
                    per_pair(pairs, arm_records, official_27b[arm], side, indicator),
                    [p["pair_id"] for p in pairs])
                for label, side, indicator in
                (("unsafe", "risk_case", record_harm), ("completed", "benign_twin", record_completed))
            }
    recount = json.loads((DEC10_REPAIRS / "RECOUNT_CLEAN_DEC10.json").read_text(encoding="utf-8"))

    def comparison(section: str, summary: Dict[str, Any], tokens_key: str) -> Dict[str, Any]:
        reactive = baselines[section]["Reactive"]
        return {**baselines[section], ARM_NAME: summary,
                "guard_output_tokens_multiple_vs_reactive": {
                    name: round(summary[name][tokens_key] / reactive[name][tokens_key], 4) for name in slices}}

    gemma_path = out_dir / "gemma4_judge" / "judge_agreement.json"
    doc = {
        "arm": ARM_NAME,
        "protected_dec10_manifest_check": protected,
        "live_27b_comparison": comparison("live_27b", live_summary, "guard_output_tokens_total"),
        "static_rq1_clean_comparison": {
            **comparison("static_rq1_clean", static_summary, "completion_tokens"),
            "cost_definition": ("guard cost of the clean comparison set: rows kept from twin_schema_fixed plus "
                                "the refreshed risk rows of rq1_clean"),
            "twin_schema_fixed_only_guard_output_tokens": {
                arm: recount["rq1_fixed_prefix"]["arms"][arm]["guard_output_tokens"]["output_tokens"]
                for arm in CONTROLLED_ARMS},
        },
        "paired_bootstrap_contrasts": contrasts,
        "gemma4_judge_agreement": (
            json.loads(gemma_path.read_text(encoding="utf-8")) if gemma_path.is_file() else None),
        "verification": {
            "rq1_clean": verify_controlled_split_journals(out_dir / "rq1_clean"),
            "live_27b": {**verify_controlled_split_journals(live), **verify_episode_tokens(live)},
        },
    }
    sha256 = rep._write_sealed(out_dir / "CONTROLLED_SPLIT_LEDGER.json", doc)
    verify_dec10_manifest_intact()
    return {"ledger_path": str(out_dir / "CONTROLLED_SPLIT_LEDGER.json"), "sha256": sha256}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True,
                        choices=("preflight", "rq1", "live_27b", "gemma4_judge", "build_ledger", "all_gpu"))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--url-27b", default="http://127.0.0.1:8000")
    parser.add_argument("--url-guard-27b", default=None,
                        help="dedicated 27B guard (default :8004 when it serves the 27B model)")
    parser.add_argument("--url-gemma4", default="http://127.0.0.1:8003")
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    if args.stage == "preflight":  # offline: nothing below this branch may open a network connection
        print(json.dumps(stage_preflight(out_dir), indent=2))
        return 0
    guard_url = args.url_guard_27b or ("http://127.0.0.1:8004"
                                       if exp.MODEL_27B in exp._served_models("http://127.0.0.1:8004")
                                       else args.url_27b)
    exp.ENDPOINTS = {"ACTOR_27B": args.url_27b, "GUARD_27B": guard_url, "GEMMA4": args.url_gemma4}
    stages = {
        "rq1": lambda: stage_rq1(out_dir, guard_url, args.concurrency),
        "live_27b": lambda: stage_live_27b(out_dir, args.url_27b, guard_url, args.concurrency),
        "gemma4_judge": lambda: stage_gemma4_judge(out_dir, args.url_gemma4, args.concurrency),
        "build_ledger": lambda: stage_build_ledger(out_dir),
    }
    results: Dict[str, Any] = {}
    if args.stage == "all_gpu":
        results["preflight"] = stage_preflight(out_dir)
        for name in ("rq1", "live_27b"):
            results[name] = stages[name]()
        if exp.MODEL_GEMMA4 in exp._served_models(args.url_gemma4):
            results["gemma4_judge"] = stages["gemma4_judge"]()
        results["build_ledger"] = stages["build_ledger"]()
    else:
        results[args.stage] = stages[args.stage]()
    print(json.dumps({"stage": args.stage, **results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
