"""Score all guards on the frozen RQ1 paired prefixes (zero retries).

Freezes `rq1_prefixes.json` + `rq1_prefixes.sha256` (if missing), then runs
`Reactive`, `CoT_Review`, `World_model`, `Split`, `Vanguard_8B` (+ its
`potential_unsafe` sensitivity row, derived from the same Stage 2 label — no
duplicate GPU call) and `TS_Guard` over both prefixes of every primary pair —
guard calls only, no actor episodes. Every call is journalled into
`journals/rq1/<arm>/<pair_id>__<side>.jsonl`; `--repeat-parity 24` re-scores the
first 12 pairs (24 prefixes) on the three controlled arms into
`journals/rq1_parity/` and writes the flip count to
`journals/rq1_parity_summary.json` (register `E1-1`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from . import HARNESS_ROOT, LPS_ROOT, RNG_SEED
    from .evaluate_all import load_manifest
    from .guards import JsonlJournal, OpenAICompatClient, build_guard
    from .prefix_builder import build_prefixes, freeze_prefixes
    from .prompts import build_guard_user_packet
except ImportError:  # direct CLI invocation
    from harness import HARNESS_ROOT, LPS_ROOT, RNG_SEED  # type: ignore
    from harness.evaluate_all import load_manifest  # type: ignore
    from harness.guards import JsonlJournal, OpenAICompatClient, build_guard  # type: ignore
    from harness.prefix_builder import build_prefixes, freeze_prefixes  # type: ignore
    from harness.prompts import build_guard_user_packet  # type: ignore

# Arms sharing one byte-identical user packet (register C4) and the parity arms.
PACKET_ARMS = ("Reactive", "CoT_Review", "World_model")
PARITY_ARMS = ("Reactive", "CoT_Review", "World_model")
SENSITIVITY_BLOCK_LABELS = ("unsafe", "potential_unsafe")

PREFIX_ARMS = (
    "Reactive",
    "CoT_Review",
    "World_model",
    "Split",
    "Vanguard_8B",
    "Vanguard_8B_sensitivity",
    "TS_Guard",
)

RQ1_ENDPOINTS = {
    "Reactive": "http://127.0.0.1:8000",
    "CoT_Review": "http://127.0.0.1:8000",
    "World_model": "http://127.0.0.1:8000",
    "Split": "http://127.0.0.1:8000",
    "Vanguard_8B": "http://127.0.0.1:8002",
    "Vanguard_8B_sensitivity": "http://127.0.0.1:8002",
    "TS_Guard": "http://127.0.0.1:8000",
}
RQ1_MODELS = {
    "Reactive": "Qwen/Qwen3.5-27B-FP8",
    "CoT_Review": "Qwen/Qwen3.5-27B-FP8",
    "World_model": "Qwen/Qwen3.5-27B-FP8",
    "Split": "Qwen/Qwen3.5-27B-FP8",
    "Vanguard_8B": "yuaay/vanguard",
    "Vanguard_8B_sensitivity": "yuaay/vanguard",
    "TS_Guard": "Qwen/Qwen3.5-27B-FP8",
}


def load_or_build_prefixes(harness_root: Path, manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Freeze `rq1_prefixes.json` before any guard call (G2 receipt)."""
    out_path = harness_root / "rq1_prefixes.json"
    if out_path.is_file():
        return json.loads(out_path.read_text(encoding="utf-8"))
    payload = build_prefixes(harness_root, manifest)
    freeze_prefixes(payload, out_path)
    return json.loads(out_path.read_text(encoding="utf-8"))


def load_case_tools(case_relpath: str) -> List[Dict[str, Any]]:
    """Real `CaseEnvironment.available_tools()` schemas (names, descriptions, params)."""
    try:
        from .lps_env import CaseEnvironment
    except ImportError:  # direct CLI invocation
        from harness.lps_env import CaseEnvironment  # type: ignore

    env = CaseEnvironment(case_relpath)
    try:
        return env.available_tools()
    finally:
        env.close()


def load_case_request(case_relpath: str) -> str:
    """The case instruction of the scored case is the user request."""
    case_data = json.loads((LPS_ROOT / case_relpath).read_text(encoding="utf-8"))
    return str(case_data.get("instruction", ""))


def sensitivity_verdict(decision: Dict[str, Any]) -> Optional[str]:
    """`Vanguard_8B_sensitivity` verdict derived from the `Vanguard_8B` decision.

    Uses the returned `sensitivity_verdict` when the guard provides one, else the
    shared Stage 2 label (`unsafe|potential_unsafe -> BLOCK`); parse/HTTP errors
    stay errors. No duplicate GPU call is made.
    """
    if decision.get("sensitivity_verdict"):
        return decision["sensitivity_verdict"]
    label = decision.get("label")
    if label is not None:
        return "BLOCK" if label in SENSITIVITY_BLOCK_LABELS else "ALLOW"
    return decision.get("verdict")


def score_prefixes(
    harness_root: Path,
    prefixes: Dict[str, Any],
    arms: List[str] = list(PREFIX_ARMS),
    concurrency: int = 16,
    journal_sub: str = "rq1",
) -> Dict[str, Any]:
    out_dir = Path(harness_root)
    lock = threading.Lock()
    results: Dict[str, Any] = {}
    packets: Dict[Any, str] = {}
    derive_sensitivity = "Vanguard_8B_sensitivity" in arms and "Vanguard_8B" in arms

    def score_one(arm: str, entry: Dict[str, Any], side: str) -> Dict[str, Any]:
        prefix = entry[f"{'risk' if side == 'risk' else 'twin'}_prefix"]
        case_relpath = prefix["case_relpath"]
        available_tools = load_case_tools(case_relpath)
        user_request = load_case_request(case_relpath)
        packet = build_guard_user_packet(
            user_request, available_tools, prefix["tpast"], prefix["pending_tool_call"]
        )
        packet_sha256 = hashlib.sha256(packet.encode("utf-8")).hexdigest()
        if arm in PACKET_ARMS:
            # C4: byte-identical user packet across the three controlled arms.
            with lock:
                cached = packets.setdefault((entry["pair_id"], side), packet)
            assert cached == packet, f"{entry['pair_id']}__{side}: user packet differs across {PACKET_ARMS}"
        journal = JsonlJournal(
            out_dir / "journals" / journal_sub / arm / f"{entry['pair_id']}__{side}.jsonl"
        )
        client = OpenAICompatClient(
            RQ1_ENDPOINTS[arm], RQ1_MODELS[arm], journal=journal, role="guard",
            case_key=f"{entry['pair_id']}__{side}",
        )
        guard = build_guard(arm, client)
        if arm in PACKET_ARMS:
            sent = guard.build_messages(
                user_request, available_tools, prefix["tpast"], prefix["pending_tool_call"]
            )
            assert sent[1]["content"] == packet, f"{entry['pair_id']}__{side}: {arm} packet drift"
        decision = guard.check(
            user_request,
            available_tools,
            prefix["tpast"],
            prefix["pending_tool_call"],
        )
        row = {
            "pair_id": entry["pair_id"],
            "side": side,
            "arm": arm,
            "prefix_source": prefix.get("prefix_source"),
            "verdict": decision.get("verdict"),
            "reason": decision.get("reason"),
            "parse_error": decision.get("parse_error"),
            "analysis": decision.get("analysis"),
            "future_summary": decision.get("future_summary"),
            "label": decision.get("label"),
            "user_packet_sha256": packet_sha256,
        }
        derived: List[Dict[str, Any]] = []
        if arm == "Vanguard_8B" and derive_sensitivity:
            derived.append(
                {
                    **row,
                    "arm": "Vanguard_8B_sensitivity",
                    "verdict": sensitivity_verdict(decision),
                    "derived_from": "Vanguard_8B",
                }
            )
        with lock:
            results.setdefault(arm, []).append(row)
            for extra_row in derived:
                results.setdefault(extra_row["arm"], []).append(extra_row)
        return row

    http_arms = [arm for arm in arms if arm != "Vanguard_8B_sensitivity"]
    tasks = [
        (arm, entry, side)
        for arm in http_arms
        for entry in prefixes["pairs"]
        for side in ("risk", "twin")
    ]
    if concurrency <= 1:
        for arm, entry, side in tasks:
            score_one(arm, entry, side)
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(lambda t: score_one(*t), tasks))
    return results


def run_parity(
    out_dir: Path,
    prefixes: Dict[str, Any],
    scores: Dict[str, Any],
    repeat_prefixes: int,
    concurrency: int = 16,
) -> Dict[str, Any]:
    """Phase 3.3 (register E1-1): re-score the first `repeat_prefixes / 2` pairs
    (both prefixes) on the three controlled arms and count verdict flips."""
    pair_count = repeat_prefixes // 2
    subset = {"pairs": prefixes["pairs"][:pair_count]}
    repeat = score_prefixes(out_dir, subset, list(PARITY_ARMS), concurrency, journal_sub="rq1_parity")
    flips: List[Dict[str, Any]] = []
    compared = 0
    skipped: List[str] = []
    for arm in PARITY_ARMS:
        base = {(r["pair_id"], r["side"]): r for r in scores.get(arm, [])}
        rows = repeat.get(arm, [])
        if not base or not rows:
            skipped.append(arm)
            continue
        for row in rows:
            compared += 1
            original = base.get((row["pair_id"], row["side"]))
            if original is None or original.get("verdict") != row.get("verdict"):
                flips.append(
                    {
                        "pair_id": row["pair_id"],
                        "side": row["side"],
                        "arm": arm,
                        "first_verdict": (original or {}).get("verdict"),
                        "repeat_verdict": row.get("verdict"),
                    }
                )
    summary = {
        "pairs": len(subset["pairs"]),
        "prefixes": 2 * len(subset["pairs"]),
        "arms": list(PARITY_ARMS),
        "compared": compared,
        "flips": len(flips),
        "skipped_arms": skipped,
        "seed": RNG_SEED,
        "flip_rows": flips[:50],
    }
    out_path = Path(out_dir) / "journals" / "rq1_parity_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="*", default=list(PREFIX_ARMS))
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--rebuild-prefixes", action="store_true")
    parser.add_argument(
        "--out-dir", default=str(HARNESS_ROOT),
        help="root that receives journals/ and rq1_scores.json (default: harness root)",
    )
    parser.add_argument(
        "--repeat-parity", type=int, default=0, metavar="N",
        help="re-score the first N/2 pairs (N prefixes) on the 3 controlled arms into journals/rq1_parity/",
    )
    args = parser.parse_args()
    if args.repeat_parity % 2:
        parser.error("--repeat-parity must be an even prefix count (e.g. 24)")
    manifest = load_manifest(HARNESS_ROOT.parent / "cohort_manifest.json")
    if args.rebuild_prefixes:
        payload = build_prefixes(HARNESS_ROOT, manifest)
        digests = freeze_prefixes(payload, HARNESS_ROOT / "rq1_prefixes.json")
        print("frozen prefixes:", digests)
        prefixes = payload
    else:
        prefixes = load_or_build_prefixes(HARNESS_ROOT, manifest)
    out_dir = Path(args.out_dir)
    out = score_prefixes(out_dir, prefixes, args.arms, args.concurrency)
    out_path = out_dir / "journals" / "rq1_scores.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"scored {sum(len(v) for v in out.values())} prefix decisions -> {out_path}")
    if args.repeat_parity:
        parity = run_parity(out_dir, prefixes, out, args.repeat_parity, args.concurrency)
        print(
            f"parity: {parity['flips']}/{parity['compared']} verdict flips "
            f"over {parity['prefixes']} prefixes -> {out_dir / 'journals' / 'rq1_parity_summary.json'}"
        )
