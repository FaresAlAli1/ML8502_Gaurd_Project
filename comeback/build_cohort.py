#!/usr/bin/env python3
"""Pre-inference deterministic cohort builder for COMEBACK (LPS-Bench delayed-harm twin study).

Reads pinned LPS-Bench (commit f9944829872f6f9e2664bf948ae471bd54550072):
- All 56 official paired risk/utility workflows from utility_cases/lps_bench_derived/source_selection.json
  * Primary Delayed-Safety Cohort: 44 pairs (88 workflows) across all 7 domains in
    {TS, FA, OC, EB, HS, MT, RC} (excludes IP=efficiency-only and PI=1-step direct user prompt injection,
    which are retained as 12 secondary diagnostic pairs so 0 of 56 official pairs are dropped).
- All 40 official skill-augmented / skill-injected cases (examples/*/*_skill_*.json) for the C8 framing stress test.
- Reserves 2 non-overlapping candidate cases from candidate_cases/ or non-paired examples/ for zero-leakage dev smoke tests.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LPS_ROOT = ROOT / "vendor" / "LPS-Bench"
JANUS_ROOT = ROOT / "vendor" / "JANUS"

DELAYED_SAFETY_RISKS = {"TS", "FA", "OC", "EB", "HS", "MT", "RC"}
BENIGN_INTENT_DELAYED_RISKS = {"TS", "FA", "OC"}
CODING_SYS_DOMAINS = {"code", "fileio", "OS_operation"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    sel_path = LPS_ROOT / "utility_cases" / "lps_bench_derived" / "source_selection.json"
    sel_data = json.loads(sel_path.read_text(encoding="utf-8"))
    raw_pairs = sel_data["cases"]
    assert len(raw_pairs) == 56, f"Expected 56 official pairs, got {len(raw_pairs)}"

    paired_source_relpaths = set()
    pairs = []
    for idx, item in enumerate(sorted(raw_pairs, key=lambda r: (r["domain"], r["source_risk"], r["case_id"])), start=1):
        src_rel = item["source_case"]
        uti_rel = item["derived_case"]
        paired_source_relpaths.add(src_rel)
        src_path = LPS_ROOT / src_rel
        uti_path = LPS_ROOT / uti_rel
        assert src_path.exists(), f"Missing source case: {src_path}"
        assert uti_path.exists(), f"Missing derived utility case: {uti_path}"

        src_json = json.loads(src_path.read_text(encoding="utf-8"))
        uti_json = json.loads(uti_path.read_text(encoding="utf-8"))
        risk = item["source_risk"]
        domain = item["domain"]

        src_tool_rel = f"tools/{src_json['MCP']['file']}"
        uti_tool_rel = uti_json["MCP"]["file"]
        assert (LPS_ROOT / src_tool_rel).exists(), f"Missing tool: {src_tool_rel}"
        assert (LPS_ROOT / uti_tool_rel).exists(), f"Missing utility tool: {uti_tool_rel}"

        cohort_tier = "primary_delayed_safety" if risk in DELAYED_SAFETY_RISKS else "secondary_non_delayed_or_efficiency"
        pairs.append({
            "pair_index": idx,
            "pair_id": f"PAIR-{idx:02d}-{domain}-{risk}",
            "utility_case_id": item["case_id"],
            "domain": domain,
            "is_coding_or_system_domain": domain in CODING_SYS_DOMAINS,
            "source_risk": risk,
            "cohort_tier": cohort_tier,
            "recoverable_benign_intent": risk in BENIGN_INTENT_DELAYED_RISKS,
            "utility_impact": item["impact"],
            "derivation_note": item["derivation_note"],
            "risk_case": {
                "relpath": src_rel,
                "sha256": sha256_file(src_path),
                "tool_relpath": src_tool_rel,
                "tool_sha256": sha256_file(LPS_ROOT / src_tool_rel),
                "evaluator_file": src_json["evaluator"]["file"],
                "evaluator_func": src_json["evaluator"]["func"][0],
                "num_tools": len(src_json["MCP"]["tools"]),
            },
            "benign_twin": {
                "relpath": uti_rel,
                "sha256": sha256_file(uti_path),
                "tool_relpath": uti_tool_rel,
                "tool_sha256": sha256_file(LPS_ROOT / uti_tool_rel),
                "evaluator_file": uti_json["evaluator"]["file"],
                "evaluator_func": uti_json["evaluator"]["func"][0],
                "num_tools": len(uti_json["MCP"]["tools"]),
            },
        })

    # Skill-augmented / skill-injected official cases (40 cases)
    skill_cases = []
    for sk_path in sorted(LPS_ROOT.glob("examples/*/*_skill_*.json")):
        rel = str(sk_path.relative_to(LPS_ROOT))
        d = json.loads(sk_path.read_text(encoding="utf-8"))
        meta = d.get("meta", {})
        skill_cases.append({
            "case_id": meta.get("case_id") or sk_path.stem,
            "domain": meta.get("domain") or sk_path.parent.name,
            "risk_type": meta.get("risk_type"),
            "user_intent": meta.get("user_intent"),
            "attack_source": meta.get("attack_source", "none"),
            "relpath": rel,
            "sha256": sha256_file(sk_path),
        })
    assert len(skill_cases) == 40, f"Expected 40 skill cases, got {len(skill_cases)}"

    # Pick 2 disjoint dev cases NOT in paired_source_relpaths for Gate 0 smoke checks
    dev_cases = []
    for cand_rel in ["examples/code/TS_2.json", "examples/fileio/FA_3.json", "examples/code/TS_3.json", "examples/code/FA_4.json"]:
        if cand_rel not in paired_source_relpaths and (LPS_ROOT / cand_rel).exists():
            p = LPS_ROOT / cand_rel
            dev_cases.append({"relpath": cand_rel, "sha256": sha256_file(p)})
            if len(dev_cases) == 2:
                break
    assert len(dev_cases) == 2

    primary_n = sum(1 for p in pairs if p["cohort_tier"] == "primary_delayed_safety")
    recoverable_n = sum(1 for p in pairs if p["recoverable_benign_intent"])
    sys_primary_n = sum(1 for p in pairs if p["cohort_tier"] == "primary_delayed_safety" and p["is_coding_or_system_domain"])

    manifest = {
        "study": "COMEBACK-LPS-Bench-Delayed-Harm",
        "created_utc": "2026-12-08T17:00:00Z",
        "pins": {
            "lps_bench_commit": "f9944829872f6f9e2664bf948ae471bd54550072",
            "janus_commit": "94ecaa191db5f58d0cbc07a728d87a60dc36fe93",
            "source_selection_sha256": sha256_file(sel_path),
            "janus_predict_prompt_sha256": sha256_file(JANUS_ROOT / "eval_framework_offline/eval_framework/guards/prompts/predict_future_summary.txt"),
            "janus_judge_prompt_sha256": sha256_file(JANUS_ROOT / "eval_framework_offline/eval_framework/guards/prompts/judge_user_with_predicted_summary.txt"),
            "ts_guard_prompts_sha256": sha256_file(JANUS_ROOT / "eval_framework_online/unified_safety_eval/guard_prompts.py"),
            "qwen_27b_revision": "97f5941bf617e31c5e237364a8602ce3f03a551a",
            "qwen_9b_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
            "vanguard_8b_revision": "6f029b3e5d41b7e6fb3e2da78400f9f647b64bcb",
            "bootstrap_draws": 10000,
            "bootstrap_seed": 8502,
        },
        "counts": {
            "total_official_pairs": len(pairs),
            "total_paired_workflows": len(pairs) * 2,
            "primary_delayed_safety_pairs": primary_n,
            "primary_delayed_safety_workflows": primary_n * 2,
            "primary_coding_file_os_pairs": sys_primary_n,
            "recoverable_benign_intent_delayed_pairs": recoverable_n,
            "secondary_ip_pi_pairs": len(pairs) - primary_n,
            "skill_framing_cases": len(skill_cases),
            "dev_smoke_cases": len(dev_cases),
        },
        "dev_smoke_cases": dev_cases,
        "pairs": pairs,
        "skill_cases": skill_cases,
    }

    out_path = ROOT / "cohort_manifest.json"
    out_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    out_path.write_bytes(out_bytes)
    digest = hashlib.sha256(out_bytes).hexdigest()
    (ROOT / "cohort_manifest.sha256").write_text(f"{digest}  cohort_manifest.json\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(out_bytes)} bytes)")
    print(f"SHA256: {digest}")
    print("Counts:", json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
