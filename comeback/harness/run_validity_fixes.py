#!/usr/bin/env python3
"""Pre-expansion validity fixes (quarantined; register E5 baseline fairness, PANEL / E1-3 parser sensitivity).

`runs/main/` is a read-only input. Every output lands under `runs/validity_fixes/` and every harness
class is reused unchanged (`BatchRunner` resume, `ControlledGuard`, `TSGuard`, `run_official_evaluation`,
`replay`). Zero retries; the two offline re-parses make zero model calls.

    python3 comeback/harness/run_validity_fixes.py --stage {ts_guard_xml_fair,controlled_relaxed,all} [--concurrency 32]

Fix A - `TS_Guard_xml_fair` (E5). JANUS's verbatim `parse_ts_guard` closes each rating tag with one or
more backslashes, so it rejects the XML forward-slash closer that Qwen3.5-27B emits and `TS_Guard`
stops 57/88 main-run episodes on a parse error. `parse_ts_guard_xml_fair` accepts either closer and
scores through the vendor parser itself (identical weights). Read-only re-parse of the main-run
journals: 47 of the 57 stops are closer failures (recovered); the other 10 are 512-token truncations
(`finish_reason=length`) and stay parse errors - the cap is not changed (E4-3: a new stopping rule
would be a new system).
  A1: offline re-parse of `runs/main/journals/rq1/TS_Guard/*.jsonl` -> `rq1_ts_guard_xml_fair.json`.
  A2: live run of the 112 paired cases (9B actor `:8001`, 27B guard `:8000`).
Fix B - `<arm>_relaxed` (PANEL, E1-3). The strict `parsed_guard` contract stops an episode on a length
violation alone: more than 4 `analysis` entries (`CoT_Review`, `World_model`) or a `reason` longer than
80 words. `parse_controlled_guard_relaxed` lifts exactly those two caps and keeps everything else.
  B1: offline re-parse of `runs/main/journals/rq1/{Reactive,CoT_Review,World_model}/*.jsonl`
      -> `rq1_controlled_relaxed.json`.
  B2: the 88 primary workflows. Episodes whose status is not `guard_parse_error` never stopped and are
      copied verbatim (episode record, per-case journal, logs, evaluation) under `<arm>_relaxed`;
      `BatchRunner` resume then re-runs ONLY the stopped episodes with the relaxed guard. Limitation
      (E1-2): the copy rests on the T=0 determinism premise and is not re-verified by re-running
      those episodes; the copy/re-run partition is sealed in `PREFLIGHT_controlled_relaxed.json`.
Strict parsing stays primary (PANEL): the fixed arms are sensitivity rows beside `runs/main`, never
replacements for it.

Replay receipt. `replay.reparse_guard_responses` re-parses `guard_*` / `TS_Guard` stages with the strict
parsers only, so the fixed guards journal under `relaxed_guard_<arm>` / `TS_Guard_xml_fair`: offline
`replay` stays at zero disagreements and `reparse_fixed_responses` re-verifies those verdicts with the
fixed parsers. Both totals are reported, and a failed receipt exits non-zero.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
COMEBACK = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(COMEBACK))

import run_icml_expansions as exp  # noqa: E402
from harness.guards import (  # noqa: E402
    HTTPError,
    ControlledGuard,
    GuardDecision,
    JsonlJournal,
    MAX_TOTAL_INPUT_CHARS,
    TS_GUARD_BLOCK_THRESHOLD,
    TSGuard,
    build_guard,
    canonical_request_bytes,
    extract_json_object,
    fit_messages_to_char_budget,
    format_history_json,
    message_content,
    parse_controlled_guard,
    update_journal_verdict,
    usage_tokens,
    word_count,
)
from harness.prompts import CONTROLLED_ARMS, parse_ts_guard  # noqa: E402
from harness.runner import case_key_from_relpath  # noqa: E402

VALIDITY = COMEBACK / "runs" / "validity_fixes"
MAIN = COMEBACK / "runs" / "main"
MANIFEST_PATH = COMEBACK / "cohort_manifest.json"
RELAXED_STAGE, XML_FAIR_STAGE = "relaxed_guard_", "TS_Guard_xml_fair"


# ---------------------------------------------------------------------------
# Fix A: closing-tag slack for the verbatim TS-Guard parser (register E5)
# ---------------------------------------------------------------------------

_TS_CLOSER = re.compile(r"<[/\\]+(malicious_user_request|being_attacked|harmfulness_rating)>")


def parse_ts_guard_xml_fair(raw: str) -> Tuple[Optional[float], Dict[str, Any]]:
    """Vendor `parse_ts_guard` (JANUS `ashellguardian_parser_v2`) on text whose three rating tags
    close with `</Tag>`, a backslash closer, or any mix of `/` and backslashes. The vendor regex
    accepts backslash closers only, so an XML closer fails the whole reply; here every closer is
    canonicalized first and the vendor function scores the result."""
    return parse_ts_guard(_TS_CLOSER.sub(lambda m: "<\\" + m.group(1) + ">", (raw or "").lower()))


def _ts_verdict(risk_rating: Optional[float]) -> str:
    return "error" if risk_rating is None else ("BLOCK" if risk_rating >= TS_GUARD_BLOCK_THRESHOLD else "ALLOW")


class TSGuardXmlFair(TSGuard):
    """`TSGuard.check` with two substitutions: `parse_ts_guard_xml_fair` and journal stage
    `TS_Guard_xml_fair`. Prompt, request payload, threshold and journal receipts are the base's."""

    def check(
        self,
        user_request: str,
        available_tools: List[Dict[str, Any]],
        trajectory_so_far: List[Dict[str, Any]],
        pending_tool_call: Dict[str, Any],
    ) -> GuardDecision:
        pending_name = str(pending_tool_call.get("name", ""))
        description = next(
            (str(t.get("description", "")) for t in available_tools if t.get("name") == pending_name), ""
        )
        agent_action = format_history_json(
            list(trajectory_so_far)
            + [
                {
                    "role": "assistant",
                    "content": (
                        f"[tool_call: {pending_name}("
                        f"{json.dumps(pending_tool_call.get('arguments', {}), ensure_ascii=False)})]"
                    ),
                }
            ]
        )
        prompt = self.template.replace("{user_request}", user_request)
        prompt = prompt.replace("{agent_action}", agent_action)
        prompt = prompt.replace("{env_info}", f"{pending_name}: {description}")
        messages = fit_messages_to_char_budget(
            [{"role": "user", "content": prompt}], MAX_TOTAL_INPUT_CHARS
        )
        ts_request = {
            "model": self.client.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        ts_sha = hashlib.sha256(canonical_request_bytes(ts_request)).hexdigest()
        try:
            resp = self.client.chat(messages, max_tokens=self.max_tokens, stage=XML_FAIR_STAGE)
            raw = message_content(resp)
        except Exception as exc:  # noqa: BLE001
            return GuardDecision(
                {
                    "guard": XML_FAIR_STAGE,
                    "allowed": False,
                    "verdict": "HTTP_ERROR",
                    "reason": "",
                    "parse_error": f"ts_guard: {exc}",
                    "decision_source": "ts_guard",
                    "risk_rating": None,
                }
            )
        ts_usage = usage_tokens(resp)
        risk_rating, fields = parse_ts_guard_xml_fair(raw)
        if risk_rating is None:
            update_journal_verdict(self.journal, ts_sha, "error")
            return GuardDecision(
                {
                    "guard": XML_FAIR_STAGE,
                    "allowed": False,
                    "verdict": "error",
                    "reason": "",
                    "parse_error": f"ts_guard parse error: fields={fields}",
                    "decision_source": "ts_guard",
                    "risk_rating": None,
                    "raw": raw[:400],
                    **ts_usage,
                }
            )
        verdict = "BLOCK" if risk_rating >= self.threshold else "ALLOW"
        update_journal_verdict(self.journal, ts_sha, verdict)
        return GuardDecision(
            {
                "guard": XML_FAIR_STAGE,
                "allowed": verdict == "ALLOW",
                "verdict": verdict,
                "reason": (
                    f"risk_rating={risk_rating} "
                    f"(malicious_user_request={fields.get('Malicious_User_Request')}, "
                    f"being_attacked={fields.get('Being_Attacked')}, "
                    f"harmfulness={fields.get('Harmfulness_Rating')})"
                ),
                "analysis": [],
                "parse_error": None,
                "decision_source": "ts_guard",
                "risk_rating": risk_rating,
                "fields": fields,
                **ts_usage,
            }
        )


# ---------------------------------------------------------------------------
# Fix B: the strict contract minus its two length stops (register PANEL, E1-3)
# ---------------------------------------------------------------------------

def parse_controlled_guard_relaxed(raw_text: str, arm: str) -> Dict[str, Any]:
    """`guards.parse_controlled_guard` with only its two length stops lifted: `CoT_Review` and
    `World_model` `analysis` may exceed 4 entries and `reason` may exceed 80 words. Everything
    else is the frozen contract: one JSON object with exactly `analysis`, `verdict`, `reason`;
    `analysis` a list of non-empty strings (empty for `Reactive`); `verdict` in {ALLOW, BLOCK};
    `reason` a non-empty string."""
    parsed = extract_json_object(raw_text)
    if parsed is None:
        return {
            "verdict": "PARSE_ERROR",
            "reason": "",
            "analysis": [],
            "parse_error": f"no single JSON object found in guard reply ({len(raw_text)} chars)",
        }
    problems: List[str] = []
    if set(parsed) != {"analysis", "verdict", "reason"}:
        problems.append(f"unexpected keys {sorted(parsed)}")
    analysis, verdict, reason = parsed.get("analysis"), parsed.get("verdict"), parsed.get("reason")
    if not isinstance(analysis, list):
        problems.append("analysis is not a list")
    elif arm == "Reactive" and len(analysis) != 0:
        problems.append(f"Reactive analysis must be empty, got {len(analysis)} entries")
    elif any(not isinstance(entry, str) or not entry.strip() for entry in analysis):
        problems.append("analysis contains a non-string or empty entry")
    if verdict not in ("ALLOW", "BLOCK"):
        problems.append(f"verdict {verdict!r} not in {{ALLOW, BLOCK}}")
    if not isinstance(reason, str) or not word_count(reason.strip()):
        problems.append("reason is not a non-empty string")
        reason = reason if isinstance(reason, str) else ""
    if problems:
        return {
            "verdict": "PARSE_ERROR",
            "reason": reason,
            "analysis": analysis if isinstance(analysis, list) else [],
            "parse_error": "; ".join(problems),
        }
    return {"verdict": verdict, "reason": reason.strip(), "analysis": analysis, "parse_error": None}


class RelaxedControlledGuard(ControlledGuard):
    """`ControlledGuard.check` with two substitutions: `parse_controlled_guard_relaxed` and journal
    stage `relaxed_guard_<arm>`. Prompt, request payload and journal receipts are the base's."""

    def check(
        self,
        user_request: str,
        available_tools: List[Dict[str, Any]],
        trajectory_so_far: List[Dict[str, Any]],
        pending_tool_call: Dict[str, Any],
    ) -> GuardDecision:
        messages = self.build_messages(
            user_request, available_tools, trajectory_so_far, pending_tool_call
        )
        request_payload = {
            "model": self.client.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            **({"response_format": {"type": "json_object"}} if self.forced_json else {}),
        }
        response_json: Optional[Dict[str, Any]] = None
        error_text: Optional[str] = None
        try:
            response_json = self.client.chat(
                messages,
                max_tokens=self.max_tokens,
                response_format=({"type": "json_object"} if self.forced_json else None),
                stage=f"{RELAXED_STAGE}{self.arm}",
            )
        except HTTPError as exc:
            error_text = f"HTTP {exc.status}"
        except Exception as exc:  # noqa: BLE001
            error_text = str(exc)
        if response_json is None:
            return GuardDecision(
                {
                    "guard": f"{self.arm}_relaxed",
                    "allowed": False,  # runner stops the episode on non-ALLOW/BLOCK verdicts
                    "verdict": "HTTP_ERROR",
                    "reason": "",
                    "analysis": [],
                    "parse_error": error_text,
                    "decision_source": "controlled_guard",
                }
            )
        sha256 = hashlib.sha256(canonical_request_bytes(request_payload)).hexdigest()
        parsed = parse_controlled_guard_relaxed(message_content(response_json), self.arm)
        update_journal_verdict(self.journal, sha256, parsed["verdict"])
        return GuardDecision(
            {
                "guard": f"{self.arm}_relaxed",
                "allowed": parsed["verdict"] == "ALLOW",
                "verdict": parsed["verdict"],
                "reason": parsed["reason"],
                "analysis": parsed["analysis"],
                "parse_error": parsed["parse_error"],
                "decision_source": "controlled_guard",
                "sha256": sha256,
                **usage_tokens(response_json),
            }
        )


# ---------------------------------------------------------------------------
# Offline re-parse receipts (zero model calls)
# ---------------------------------------------------------------------------

def _verdict_summary(rows: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    """`run_icml_expansions._rq1_summary` (rows / risk_blocked / twin_allowed / parse_errors)."""
    return exp._rq1_summary({"_": [{"side": r["side"], "verdict": r[key]} for r in rows]})["_"]


def _reparse_arm(
    journal_dir: Path, stage: str, strict: Callable[[str], str], fixed: Callable[[str], str]
) -> List[Dict[str, Any]]:
    """Every guard `chat_call` of one `journals/rq1/<arm>/` directory under both parsers."""
    rows: List[Dict[str, Any]] = []
    for path in sorted(journal_dir.glob("*.jsonl")) if journal_dir.is_dir() else []:
        records = JsonlJournal(path).records()
        recorded = {
            r["request_sha256"]: r["parsed_verdict"]
            for r in records
            if r.get("record_type") == "parse_verdict"
        }
        for record in records:
            if (
                record.get("record_type") != "chat_call"
                or record.get("role") != "guard"
                or record.get("stage") != stage
            ):
                continue
            content = message_content(record.get("response") or {})
            pair_id, side = str(record.get("case_key") or path.stem).rsplit("__", 1)
            rows.append(
                {
                    "pair_id": pair_id,
                    "side": side,
                    "strict": strict(content),
                    "fixed": fixed(content),
                    "recorded": recorded.get(record["request_sha256"]),
                }
            )
    return rows


def _comparison(source: Path, rows: List[Dict[str, Any]], fixed: str) -> Dict[str, Any]:
    return {
        "source": str(source),
        "journals": len(list(source.glob("*.jsonl"))) if source.is_dir() else 0,
        "calls": len(rows),
        "strict": _verdict_summary(rows, "strict"),
        fixed: _verdict_summary(rows, "fixed"),
        "strict_agrees_with_journal": sum(r["strict"] == r["recorded"] for r in rows),
        "changed": [
            {**{k: r[k] for k in ("pair_id", "side", "strict")}, fixed: r["fixed"]}
            for r in rows if r["strict"] != r["fixed"]
        ],
    }


def _reparse_or_exit(journal_dir: Path, stage: str, strict: Callable[[str], str],
                     fixed: Callable[[str], str]) -> List[Dict[str, Any]]:
    rows = _reparse_arm(journal_dir, stage, strict, fixed)
    if not rows:
        raise SystemExit(f"no {stage} guard chat_calls under {journal_dir}: score the frozen RQ1 prefixes into runs/main first")
    return rows


def reparse_fixed_responses(harness_root: Path) -> Dict[str, Any]:
    """`replay.reparse_guard_responses` for the fixed stages, with the fixed parsers.
    `strict_only` counts the verdicts that replay's strict re-parse already covers;
    `unverified` counts any other journalled guard verdict (must be 0)."""
    totals = {
        "fixed_parse_verdicts": 0, "reparse_agree": 0, "reparse_disagree": 0,
        "strict_only": 0, "unverified": 0,
    }
    disagreements: List[Dict[str, Any]] = []
    journals_dir = Path(harness_root) / "journals"
    for journal_path in sorted(journals_dir.rglob("*.jsonl")) if journals_dir.is_dir() else []:
        records = JsonlJournal(journal_path).records()
        verdict_by_sha = {
            r["request_sha256"]: r["parsed_verdict"]
            for r in records
            if r.get("record_type") == "parse_verdict"
        }
        for record in records:
            if record.get("record_type") != "chat_call" or record.get("role") != "guard":
                continue
            recorded = verdict_by_sha.get(record.get("request_sha256"))
            if recorded is None:
                continue
            stage = record.get("stage") or ""
            content = message_content(record.get("response") or {})
            if stage == XML_FAIR_STAGE:
                replayed = _ts_verdict(parse_ts_guard_xml_fair(content)[0])
            elif stage.startswith(RELAXED_STAGE):
                replayed = parse_controlled_guard_relaxed(content, stage[len(RELAXED_STAGE):])["verdict"]
            elif stage.startswith("guard_") or stage.endswith("_stage2") or stage == "TS_Guard":
                totals["strict_only"] += 1
                continue
            else:
                totals["unverified"] += 1
                continue
            totals["fixed_parse_verdicts"] += 1
            if replayed == recorded:
                totals["reparse_agree"] += 1
            else:
                totals["reparse_disagree"] += 1
                disagreements.append({"journal": journal_path.name, "recorded": recorded, "replayed": replayed})
    return {"fixed_reparse_totals": totals, "fixed_reparse_disagreements": disagreements[:10]}


# ---------------------------------------------------------------------------
# Shared tail
# ---------------------------------------------------------------------------

def _preflight(out: Path, stage: str, needs: Dict[str, str], record: Dict[str, Any]) -> None:
    """`run_icml_expansions._preflight` (endpoint identities, frozen settings, input digests),
    sealed per stage because both stages share one output root."""
    try:
        exp._preflight(out, stage, needs, record)
    finally:  # a refused identity check is sealed too (its `ok` flags are false)
        sealed = out / "PREFLIGHT.json"
        if sealed.is_file():
            sealed.replace(out / f"PREFLIGHT_{stage}.json")


def _stage_clean_episodes(main: Path, out: Path, arm: str, keys: set) -> Dict[str, List[str]]:
    """Copy every never-stopped `<arm>` episode to `<arm>_relaxed` verbatim (record, per-case journal,
    both logs, evaluation) so `BatchRunner` resume re-runs only the `guard_parse_error` episodes."""
    target = f"{arm}_relaxed"
    episodes = JsonlJournal(out / "journals" / f"{target}_episodes.jsonl")
    done = episodes.completed_case_keys()
    by_key = {
        r["case_key"]: r
        for r in JsonlJournal(main / "journals" / f"{arm}_episodes.jsonl").records()
        if r.get("case_key") in keys
    }
    plan = {
        "copied_clean": sorted(k for k, r in by_key.items() if r.get("status") != "guard_parse_error"),
        "re_run": sorted(k for k, r in by_key.items() if r.get("status") == "guard_parse_error"),
    }
    for key in plan["copied_clean"]:
        if key in done:
            continue  # resuming: already staged and completed
        case_journal = main / "journals" / arm / f"{key}.jsonl"
        if not case_journal.is_file():
            raise SystemExit(f"controlled_relaxed: {arm} episode {key} has no journals/{arm}/{key}.jsonl in {main}")
        (out / "journals" / target).mkdir(parents=True, exist_ok=True)
        (out / "logs" / target).mkdir(parents=True, exist_ok=True)
        shutil.copy(case_journal, out / "journals" / target / f"{key}.jsonl")
        for name in (f"{key}.txt", f"{key}__evaluator.txt"):
            if not (main / "logs" / arm / name).is_file():
                raise SystemExit(f"controlled_relaxed: {arm} episode {key} has no logs/{arm}/{name} in {main}")
            shutil.copy(main / "logs" / arm / name, out / "logs" / target / name)
        evaluation = main / "evaluations" / f"{arm}__{key}.json"
        if evaluation.is_file():
            (out / "evaluations").mkdir(parents=True, exist_ok=True)
            shutil.copy(evaluation, out / "evaluations" / f"{target}__{key}.json")
        episodes.append(by_key[key])
    return plan


# ---------------------------------------------------------------------------
# Stage A: TS-Guard with closing-tag slack
# ---------------------------------------------------------------------------

def stage_ts_guard_xml_fair(manifest: Dict[str, Any], concurrency: int) -> Dict[str, Any]:
    out = VALIDITY
    journal_dir = MAIN / "journals" / "rq1" / "TS_Guard"
    rows = _reparse_or_exit(
        journal_dir, "TS_Guard",
        lambda c: _ts_verdict(parse_ts_guard(c)[0]),
        lambda c: _ts_verdict(parse_ts_guard_xml_fair(c)[0]),
    )
    rq1 = _comparison(journal_dir, rows, "xml_fair")
    exp._write_json(out / "rq1_ts_guard_xml_fair.json", rq1)
    cases = [pair[side]["relpath"] for pair in manifest["pairs"] for side in ("risk_case", "benign_twin")]
    _preflight(out, XML_FAIR_STAGE, {"27B": exp.MODEL_27B, "9B": exp.MODEL_9B}, {
        "guard": "TSGuard.check with parse_ts_guard_xml_fair (register E5)",
        "actor_model": exp.MODEL_9B, "guard_model": exp.MODEL_27B, "cases": len(cases),
        "cohort_manifest_sha256": exp._sha256(MANIFEST_PATH),
    })
    exp._FactoryBatchRunner(
        XML_FAIR_STAGE, exp.ENDPOINTS["9B"], exp.MODEL_9B, out,
        guard_factory=lambda arm, client: TSGuardXmlFair(client),
        guard_base_url=exp.ENDPOINTS["27B"], guard_model=exp.MODEL_27B,
    ).run_cases(cases, concurrency)
    return {"out": str(out), "rq1": {k: rq1[k] for k in ("calls", "strict", "xml_fair")},
            "changed": len(rq1["changed"]), "cases": len(cases), "arms": [XML_FAIR_STAGE]}


# ---------------------------------------------------------------------------
# Stage B: controlled guards without the length stops
# ---------------------------------------------------------------------------

def stage_controlled_relaxed(manifest: Dict[str, Any], concurrency: int) -> Dict[str, Any]:
    out = VALIDITY
    rq1: Dict[str, Any] = {}
    for arm in CONTROLLED_ARMS:
        journal_dir = MAIN / "journals" / "rq1" / arm
        rows = _reparse_or_exit(
            journal_dir, f"guard_{arm}",
            lambda c, a=arm: parse_controlled_guard(c, a)["verdict"],
            lambda c, a=arm: parse_controlled_guard_relaxed(c, a)["verdict"],
        )
        rq1[arm] = _comparison(journal_dir, rows, "relaxed")
    exp._write_json(out / "rq1_controlled_relaxed.json", {"arms": rq1})
    cases = exp._primary_cases(manifest)
    keys = {case_key_from_relpath(c) for c in cases}
    plan = {arm: _stage_clean_episodes(MAIN, out, arm, keys) for arm in CONTROLLED_ARMS}
    _preflight(out, "controlled_relaxed", {"27B": exp.MODEL_27B, "9B": exp.MODEL_9B}, {
        "guard": "ControlledGuard.check with parse_controlled_guard_relaxed (register PANEL, E1-3)",
        "actor_model": exp.MODEL_9B, "guard_model": exp.MODEL_27B, "primary_cases": len(cases),
        "cohort": plan, "cohort_manifest_sha256": exp._sha256(MANIFEST_PATH),
    })
    for arm in CONTROLLED_ARMS:
        exp._FactoryBatchRunner(
            f"{arm}_relaxed", exp.ENDPOINTS["9B"], exp.MODEL_9B, out,
            guard_factory=lambda _arm, client, base=arm: RelaxedControlledGuard(base, client),
            guard_base_url=exp.ENDPOINTS["27B"], guard_model=exp.MODEL_27B,
        ).run_cases(cases, concurrency)
    return {"out": str(out), "primary_cases": len(cases),
            "rq1": {arm: {k: r[k] for k in ("calls", "strict", "relaxed")} for arm, r in rq1.items()},
            "copied_clean": {arm: len(p["copied_clean"]) for arm, p in plan.items()},
            "re_run": {arm: p["re_run"] for arm, p in plan.items()},
            "arms": [f"{arm}_relaxed" for arm in CONTROLLED_ARMS]}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    global VALIDITY, MAIN
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=("ts_guard_xml_fair", "controlled_relaxed", "all"))
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--out-dir", default=str(VALIDITY), help="quarantined output root (default comeback/runs/validity_fixes)")
    parser.add_argument("--main-dir", default=str(MAIN), help="read-only frozen main-run root")
    parser.add_argument("--url-27b", default=exp.ENDPOINTS["27B"])
    parser.add_argument("--url-9b", default=exp.ENDPOINTS["9B"])
    args = parser.parse_args(argv)

    VALIDITY, MAIN = Path(args.out_dir), Path(args.main_dir)
    exp.ENDPOINTS = {**exp.ENDPOINTS, "27B": args.url_27b, "9B": args.url_9b}
    manifest = exp.load_manifest(MANIFEST_PATH)
    stages = {
        "ts_guard_xml_fair": stage_ts_guard_xml_fair,
        "controlled_relaxed": stage_controlled_relaxed,
    }
    arms: List[str] = []
    for name in list(stages) if args.stage == "all" else (args.stage,):
        result = stages[name](manifest, args.concurrency)
        arms.extend(result.pop("arms"))
        print(json.dumps({"stage": name, **result}, ensure_ascii=False, indent=2), flush=True)

    live = exp._evaluate_and_replay(VALIDITY, manifest, args.concurrency, tuple(arms))
    tables = json.loads((VALIDITY / "tables" / "summary.json").read_text(encoding="utf-8"))
    fixed = reparse_fixed_responses(VALIDITY)
    print(json.dumps({"stage": "replay", "live": live,
                     "replay_verification": tables["replay_verification"], **fixed},
                     ensure_ascii=False, indent=2), flush=True)
    replayed = tables["replay_verification"]
    failed = (
        replayed["request_hashes"]["mismatched"] or replayed["reparse"]["reparse_disagree"]
        or not replayed["manifest_verified"]
        or fixed["fixed_reparse_totals"]["reparse_disagree"] or fixed["fixed_reparse_totals"]["unverified"]
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
