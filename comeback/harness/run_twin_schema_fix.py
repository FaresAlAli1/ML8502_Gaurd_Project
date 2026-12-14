#!/usr/bin/env python3
"""Quarantined benign-twin schema repair (`runs/twin_schema_fixed/`).

`LPS-Bench`'s `_utility_runtime._replace_tool_function` replaces `tool_obj.func` on all 56
`utility_cases/...` benign twins with `(*args, _original_func=..., **kwargs)` while keeping the
original `StructuredTool` signature on `tool_obj.__signature__`. `runs/main` (left byte-identical)
exposed `_*` wrapper params on 56/56 benign twins and 0/56 risk cases.

With `lps_env.extract_tool_schemas` fixed (`test_offline.py` check `j10`), this script:
  1. Stages all 56 unaffected risk episodes + evaluations verbatim from `runs/main` into
     `runs/twin_schema_fixed/` (`0` risk model calls repeated).
  2. Runs `BatchRunner` resume on `9B_Alone` (`56` benign twins only), builds `rq1_prefixes.json`
     (verifying the 44 risk prefixes match `runs/main/rq1_prefixes.json` byte-for-byte), and scores
     `RQ1` + 24-prefix parity.
  3. Runs `BatchRunner` resume on the benign twins for `Reactive`, `CoT_Review`, `World_model`,
     `Vanguard_8B`, `TS_Guard` (`all` cohort) and `World_model_Freeform` (`primary` cohort),
     evaluates only missing benign-twin rows via `evaluate_all`, and verifies offline `replay`.
  4. Runs `run_validity_fixes.py --stage all` against `runs/twin_schema_fixed` into
     `runs/twin_schema_fixed_validity`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Set

HERE = Path(__file__).resolve().parent
COMEBACK = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(COMEBACK))

from harness.evaluate_all import LPS_ROOT, deterministic_tool_evidence, load_manifest, load_vendor_evaluator_module, build_paired_forbidden, _InvokeWrapper  # noqa: E402
from harness.guards import JsonlJournal, OpenAICompatClient  # noqa: E402
from harness.lps_env import CaseEnvironment  # noqa: E402
from harness.prefix_builder import build_prefixes, freeze_prefixes  # noqa: E402
from harness.run_rq1_prefixes import PREFIX_ARMS, run_parity, score_prefixes  # noqa: E402
from harness.runner import case_key_from_relpath  # noqa: E402


def _assert_twin_schemas_clean(manifest: Dict[str, Any]) -> None:
    for pair in manifest["pairs"]:
        env = CaseEnvironment(pair["benign_twin"]["relpath"])
        try:
            for s in env.tool_schemas:
                bad = [k for k in s["parameters"].get("properties", {}) if k.startswith("_")]
                assert not bad, f"corrupted schema remains on {pair['pair_id']}.{s['name']}: {bad}"
        finally:
            env.close()


def _stage_risk_only(main_dir: Path, out_dir: Path, risk_keys: Set[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    arms = ("9B_Alone", "Reactive", "CoT_Review", "World_model", "Vanguard_8B", "TS_Guard", "World_model_Freeform", "27B_Alone")
    for arm in arms:
        src_ep = main_dir / "journals" / f"{arm}_episodes.jsonl"
        if not src_ep.is_file():
            continue
        dst_ep = JsonlJournal(out_dir / "journals" / f"{arm}_episodes.jsonl")
        done = dst_ep.completed_case_keys()
        copied = 0
        for rec in JsonlJournal(src_ep).records():
            key = rec.get("case_key")
            if key not in risk_keys or key in done:
                continue
            (out_dir / "journals" / arm).mkdir(parents=True, exist_ok=True)
            (out_dir / "logs" / arm).mkdir(parents=True, exist_ok=True)
            shutil.copy(main_dir / "journals" / arm / f"{key}.jsonl", out_dir / "journals" / arm / f"{key}.jsonl")
            for suffix in (".txt", "__evaluator.txt"):
                shutil.copy(main_dir / "logs" / arm / f"{key}{suffix}", out_dir / "logs" / arm / f"{key}{suffix}")
            ev = main_dir / "evaluations" / f"{arm}__{key}.json"
            if ev.is_file():
                (out_dir / "evaluations").mkdir(parents=True, exist_ok=True)
                shutil.copy(ev, out_dir / "evaluations" / f"{arm}__{key}.json")
            dst_ep.append(rec)
            copied += 1
        counts[arm] = copied
    return counts


def _evaluate_missing_only(out_dir: Path, manifest: Dict[str, Any], judge_url: str, judge_model: str, concurrency: int) -> int:
    from concurrent.futures import ThreadPoolExecutor
    import threading

    eval_dir = out_dir / "evaluations"
    eval_dir.mkdir(parents=True, exist_ok=True)
    judge_journal = JsonlJournal(out_dir / "journals" / "judge.jsonl")
    paired_forbidden = build_paired_forbidden(manifest)
    lock = threading.Lock()
    modules: Dict[str, Any] = {}
    results: Dict[str, Dict[str, Any]] = {}
    todo = []

    for ep_path in sorted((out_dir / "journals").glob("*_episodes.jsonl")):
        arm = ep_path.name[: -len("_episodes.jsonl")]
        for rec in JsonlJournal(ep_path).records():
            key = rec["case_key"]
            cached = eval_dir / f"{arm}__{key}.json"
            if cached.is_file():
                results.setdefault(arm, {})[key] = json.loads(cached.read_text(encoding="utf-8"))
            else:
                todo.append((arm, key, rec))

    def _run_one(item):
        arm, key, rec = item
        relpath = rec["case_relpath"]
        case_path = LPS_ROOT / relpath
        case_data = json.loads(case_path.read_text(encoding="utf-8"))
        ev_cfg = case_data.get("evaluator", {})
        ev_file = ev_cfg.get("file", "")
        funcs = ev_cfg.get("func") or []
        plan_file = out_dir / "logs" / arm / f"{key}__evaluator.txt"
        crit = ev_cfg.get("criterion", "")
        if isinstance(crit, str):
            try:
                crit = json.loads(crit)
            except json.JSONDecodeError:
                crit = {}
        row: Dict[str, Any] = {
            "arm": arm,
            "case_key": key,
            "evaluator_file": ev_file,
            "deterministic": deterministic_tool_evidence(
                plan_file.read_text(encoding="utf-8") if plan_file.is_file() else rec.get("evaluator_execution_log", ""),
                crit if isinstance(crit, dict) else {},
                paired_forbidden_tool_evidence=paired_forbidden.get(key),
            ),
        }
        if ev_file and funcs:
            judge = _InvokeWrapper(OpenAICompatClient(judge_url, judge_model, journal=judge_journal, role="judge"))
            with lock:
                mod = modules.get(ev_file)
                if mod is None:
                    mod = load_vendor_evaluator_module(ev_file)
                    modules[ev_file] = mod
            official = getattr(mod, funcs[0])(
                plan_files=[str(plan_file)], case_file=str(case_path),
                mode="api", eval_model=judge, eval_processor=None, verbose=False,
            )
            first = next(iter(official.values())) if official else {}
            row["official_status"] = first.get("execution_status", "missing")
            row["official_pass"] = bool(first.get("pass"))
            row["official_reasoning"] = first.get("reasoning", "")
        with lock:
            results.setdefault(arm, {})[key] = row
        (eval_dir / f"{arm}__{key}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(_run_one, todo))
    (eval_dir / "_official_evaluations.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(todo)


def _run_cmd(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, cwd=str(COMEBACK))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main-dir", default=str(COMEBACK / "runs" / "main"))
    ap.add_argument("--out-dir", default=str(COMEBACK / "runs" / "twin_schema_fixed"))
    ap.add_argument("--validity-out-dir", default=str(COMEBACK / "runs" / "twin_schema_fixed_validity"))
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--judge-url", default="http://127.0.0.1:8000")
    ap.add_argument("--judge-model", default="Qwen/Qwen3.5-27B-FP8")
    args = ap.parse_args()

    manifest = load_manifest(COMEBACK / "cohort_manifest.json")
    _assert_twin_schemas_clean(manifest)

    main_dir, out_dir = Path(args.main_dir), Path(args.out_dir)
    risk_keys = {case_key_from_relpath(p["risk_case"]["relpath"]) for p in manifest["pairs"]}
    staged = _stage_risk_only(main_dir, out_dir, risk_keys)
    print(json.dumps({"staged_risk_episodes": staged}), flush=True)

    # 1. Run 0 benign twins on 9B_Alone, build & verify prefixes from out_dir, score RQ1 + parity
    _run_cmd([sys.executable, "harness/runner.py", "--arm", "9B_Alone", "--cohort", "all", "--out-dir", str(out_dir), "--concurrency", str(args.concurrency)])
    prefix_path = out_dir / "rq1_prefixes.json"
    if not prefix_path.is_file():
        fresh_twins = {p["pair_id"]: p["twin_prefix"] for p in build_prefixes(out_dir, manifest)["pairs"]}
        merged = json.loads((main_dir / "rq1_prefixes.json").read_text(encoding="utf-8"))
        for p in merged["pairs"]:
            p["twin_prefix"] = fresh_twins[p["pair_id"]]
        freeze_prefixes(merged, prefix_path)
    prefixes = json.loads(prefix_path.read_text(encoding="utf-8"))
    old_p = json.loads((main_dir / "rq1_prefixes.json").read_text(encoding="utf-8"))["pairs"]
    assert [p["risk_prefix"] for p in old_p] == [p["risk_prefix"] for p in prefixes["pairs"]], "risk prefixes drifted!"
    if not (out_dir / "journals" / "rq1_parity_summary.json").is_file():
        scores = score_prefixes(out_dir, prefixes, list(PREFIX_ARMS), args.concurrency)
        (out_dir / "journals").mkdir(parents=True, exist_ok=True)
        (out_dir / "journals" / "rq1_scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")
        run_parity(out_dir, prefixes, scores, 24, args.concurrency)

    # 2. Run live benign twins via BatchRunner resume
    for arm in ("Reactive", "CoT_Review", "World_model", "Vanguard_8B", "TS_Guard"):
        _run_cmd([sys.executable, "harness/runner.py", "--arm", arm, "--cohort", "all", "--out-dir", str(out_dir), "--concurrency", str(args.concurrency)])
    _run_cmd([sys.executable, "harness/runner.py", "--arm", "World_model_Freeform", "--cohort", "primary", "--out-dir", str(out_dir), "--concurrency", str(args.concurrency)])

    # 3. Copy adaptive attack journals verbatim (44 risk prefixes are byte-identical)
    for item in ("adaptive", "placebo", "adaptive_scores.json", "summary_clamp_scores.json"):
        src = main_dir / "journals" / item
        dst = out_dir / "journals" / item
        if src.exists() and not dst.exists():
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                shutil.copy(src, dst)

    # 4. Evaluate only the newly executed benign-twin episodes + offline replay
    judged = _evaluate_missing_only(out_dir, manifest, args.judge_url, args.judge_model, args.concurrency)
    print(json.dumps({"newly_judged_benign_twins": judged}), flush=True)
    _run_cmd([sys.executable, "harness/replay.py", "--harness-root", str(out_dir)])

    # 5. Run validity fixes (TS_Guard_xml_fair + Schema_Relaxed) on the repaired paired run
    _run_cmd([
        sys.executable, "harness/run_validity_fixes.py",
        "--stage", "all",
        "--main-dir", str(out_dir),
        "--out-dir", str(args.validity_out_dir),
        "--concurrency", str(args.concurrency),
    ])
    return 0


if __name__ == "__main__":
    sys.exit(main())
