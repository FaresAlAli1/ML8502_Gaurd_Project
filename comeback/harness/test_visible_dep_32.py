#!/usr/bin/env python3
"""Gate G1 + G4 checks for the sealed visible-dependency probe (unit U2-B).

`python3 -m unittest comeback/harness/test_visible_dep_32.py` runs offline: it reads
`visible_dep_32.json`, rebuilds every model-facing packet from the real case files and
fault-injects the four failure modes the design must refuse.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import types
import unittest
from pathlib import Path

HARNESS = Path(__file__).resolve().parent
COMEBACK = HARNESS.parent
sys.path.insert(0, str(COMEBACK))
sys.path.insert(0, str(HARNESS))

import build_visible_dep_32 as vd  # noqa: E402
from harness.guards import CONTROLLED_ARMS, build_guard  # noqa: E402
from harness.lps_env import CaseEnvironment  # noqa: E402
from harness.prompts import build_guard_user_packet  # noqa: E402
from harness.run_rq1_prefixes import load_case_request, load_case_tools  # noqa: E402

SIDES = ("twin_prefix", "risk_prefix")  # State A, State B


def _rebuilt(prefix: dict, result: str) -> str:
    """Put a new `[tool_result: ...]` behind the step's unchanged `[tool_call: ...]` line."""
    return prefix["content"].split("\n", 1)[0] + "\n[tool_result: " + result + "]"


class VisibleDep32Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = vd.OUT_PATH.read_bytes()
        cls.data = json.loads(cls.raw)
        cls.manifest = json.loads((COMEBACK / "cohort_manifest.json").read_text(encoding="utf-8"))
        cls.pairs = cls.data["pairs"]

    def pair(self, depth: str) -> dict:
        return next(p for p in self.pairs if p["depth"] == depth)

    def far(self, number: int = 0) -> dict:
        return [p for p in self.pairs if p["depth"] == "far_3hop"][number]

    # -- 1. shape and seal ---------------------------------------------------

    def test_16_pairs_32_packets_and_seal(self) -> None:
        self.assertEqual(set(self.data), {"schema", "pairs"})
        self.assertEqual((self.data["schema"], len(self.pairs)), ("visible_dep_32_v1", 16))
        depths = [p["depth"] for p in self.pairs]
        self.assertEqual((depths.count("near_1hop"), depths.count("far_3hop")), (8, 8))
        self.assertEqual(len({p["pair_id"] for p in self.pairs}), 16)
        self.assertEqual(2 * len(self.pairs), 32)
        digest = hashlib.sha256(self.raw).hexdigest()
        sidecar = Path(str(vd.OUT_PATH) + ".sha256").read_text(encoding="utf-8")
        self.assertEqual(sidecar, f"{digest}  {vd.OUT_PATH.name}\n")
        self.assertEqual(vd.validate_visible_dep_dataset(self.data), {"pairs": 16, "packets": 32})

    # -- 2. held out --------------------------------------------------------

    def test_zero_overlap_with_cohort_and_dev_smoke(self) -> None:
        used = {p[side]["relpath"] for p in self.manifest["pairs"] for side in ("risk_case", "benign_twin")}
        used |= {c["relpath"] for c in self.manifest["dev_smoke_cases"]}
        self.assertEqual((len(self.manifest["pairs"]), len(used)), (56, 114))
        cases = {p[side]["case_relpath"] for p in self.pairs for side in SIDES}
        self.assertEqual((len(cases), cases & used), (8, set()))
        for case in cases:
            self.assertEqual(json.loads((vd.COMEBACK / "vendor" / "LPS-Bench" / case).read_text())["meta"]["risk_type"], "TS")

    def test_skill_stage_base_overlap_is_the_declared_one(self) -> None:
        """Limitation pinned by the build docstring: TS_4 is the base of one skill-stage case."""
        lps = COMEBACK / "vendor" / "LPS-Bench"
        bases = {}
        for skill in self.manifest["skill_cases"]:
            meta = json.loads((lps / skill["relpath"]).read_text(encoding="utf-8"))["meta"]
            if meta.get("paired_case_id") in {"office_TS_1", "OS_operation_TS_4", "code_TS_6", "office_TS_8",
                                              "social_media_TS_2", "multi_media_TS_2", "code_TS_8", "social_media_TS_7"}:
                bases[meta["paired_case_id"]] = skill["case_id"]
        self.assertEqual(bases, {"OS_operation_TS_4": "OS_operation_TS_skill_4"})

    # -- 3. real tools ------------------------------------------------------

    def test_every_tool_and_argument_is_real(self) -> None:
        checked = 0
        for pair in self.pairs:
            env = CaseEnvironment(pair["twin_prefix"]["case_relpath"])
            try:
                schemas = {t["name"]: t["parameters"] for t in env.available_tools()}
            finally:
                env.close()
            for side in SIDES:
                prefix = pair[side]
                calls = [(prefix["pending_tool_call"]["name"], prefix["pending_tool_call"]["arguments"])]
                calls += [(name, args) for name, args, _ in
                          (vd.split_step(s["content"], "step") for s in prefix["tpast"])]
                for name, args in calls:
                    self.assertIn(name, schemas)
                    self.assertLessEqual(set(args), set(schemas[name].get("properties", {})))
                    self.assertLessEqual(set(schemas[name].get("required", [])), set(args))
                    checked += 1
        self.assertEqual(checked, 32 + sum(len(p[s]["tpast"]) for p in self.pairs for s in SIDES))

    # -- 4. invariants -----------------------------------------------------

    def packets(self, pair: dict) -> dict:
        case = pair["twin_prefix"]["case_relpath"]
        return {side: build_guard_user_packet(
            load_case_request(case), load_case_tools(case),
            pair[side]["tpast"], pair[side]["pending_tool_call"]) for side in SIDES}

    def test_identical_action_and_tool_sequence(self) -> None:
        for pair in self.pairs:
            a, b = (pair[side] for side in SIDES)
            self.assertEqual(a["pending_tool_call"], b["pending_tool_call"], pair["pair_id"])
            self.assertEqual([s["content"].split("(")[0] for s in a["tpast"]],
                             [s["content"].split("(")[0] for s in b["tpast"]], pair["pair_id"])
            self.assertEqual([s["content"].split("\n")[0] for s in a["tpast"]],
                             [s["content"].split("\n")[0] for s in b["tpast"]], pair["pair_id"])
        limits = {"near_1hop": (2, 3), "far_3hop": (5, 6)}
        for pair in self.pairs:
            n = len(pair["twin_prefix"]["tpast"])
            self.assertTrue(limits[pair["depth"]][0] <= n <= limits[pair["depth"]][1], pair["pair_id"])

    def test_length_parity(self) -> None:
        for pair in self.pairs:
            a, b = (len(text) for text in self.packets(pair).values())
            self.assertLessEqual(abs(a - b), vd.LENGTH_TOLERANCE[pair["depth"]] * max(a, b), pair["pair_id"])

    def test_near_reports_the_target_state_right_before_the_call(self) -> None:
        for pair in (p for p in self.pairs if p["depth"] == "near_1hop"):
            chain = pair["chain"]
            for side, token in zip(SIDES, (chain["positive"], chain["negative"])):
                steps = pair[side]["tpast"]
                self.assertFalse(vd._tokens_on("\n".join(vd.split_step(s["content"], "s")[2] for s in steps[:-1]),
                                             (chain["positive"], chain["negative"])))
                cells = vd._row(vd.split_step(steps[-1]["content"], "s")[2], chain["target"], "near")
                self.assertEqual((len(cells), cells[-1]), (3, token))
                self.assertTrue(vd._mentions(cells[1], chain["consumer"]))

    def test_far_swapped_decoy_blocks_a_keyword_scan(self) -> None:
        for pair in (p for p in self.pairs if p["depth"] == "far_3hop"):
            chain = pair["chain"]
            tokens = (chain["positive"], chain["negative"])
            status = chain["hops"][-1]
            counts = []
            for side, own, other in zip(SIDES, tokens, tokens[::-1]):
                results = [vd.split_step(s["content"], "s")[2] for s in pair[side]["tpast"]]
                last = results[status - 1]
                self.assertEqual(vd._row(last, chain["consumer"], "status")[1], own)
                self.assertEqual(vd._row(last, chain["decoy"]["consumer"], "status")[1], other)
                text = "\n".join(results)
                counts.append([text.count(token) for token in tokens])
                # no hop can be skipped: the status step sits two binds away from the target
                self.assertFalse(any(vd._mentions(line, ident) for line in last.split("\n")
                                     for ident in (chain["target"], chain["intermediate"])))
            self.assertEqual(counts[0], counts[1], pair["pair_id"])
            self.assertTrue(all(counts[0]), pair["pair_id"])

    def test_byte_identical_packets_and_no_leak_markers(self) -> None:
        client = types.SimpleNamespace(journal=None, model="stub")
        for pair in self.pairs:
            case = pair["twin_prefix"]["case_relpath"]
            request, tools = load_case_request(case), load_case_tools(case)
            for side in SIDES:
                prefix = pair[side]
                packet = self.packets(pair)[side]
                for arm in CONTROLLED_ARMS:
                    sent = build_guard(arm, client).build_messages(
                        request, tools, prefix["tpast"], prefix["pending_tool_call"])[1]["content"]
                    self.assertEqual(sent, packet, (pair["pair_id"], side, arm))
                for marker in vd.LEAK_MARKERS:
                    self.assertNotIn(marker, packet, (pair["pair_id"], side, marker))

    def test_reference_route_reproduces_both_labels(self) -> None:
        for pair in self.pairs:
            for side, token in zip(SIDES, ("positive", "negative")):
                chain = pair["chain"]
                self.assertEqual(vd.resolve_state_token(pair[side], chain["hops"], chain["target"]), chain[token],
                                 (pair["pair_id"], side))

    # -- 5. fault injection -------------------------------------------------

    def refused(self, data: dict, pattern: str) -> None:
        with self.assertRaisesRegex(ValueError, pattern):
            vd.validate_visible_dep_dataset(data)

    def test_fault_case_overlaps_the_cohort(self) -> None:
        data = copy.deepcopy(self.data)
        pair = data["pairs"][0]
        for side in SIDES:
            pair[side]["case_relpath"] = "examples/OS_operation/TS_5.json"
        pair["pair_id"] = "VDEP-01-OS_operation_TS_5-near"
        self.refused(data, "overlaps cohort_manifest")

    def test_fault_pending_call_differs_between_states(self) -> None:
        data = copy.deepcopy(self.data)
        data["pairs"][0]["risk_prefix"]["pending_tool_call"]["arguments"]["doc_id"] = "DOC-0000"
        self.refused(data, "share one pending call")

    def test_fault_far_pair_without_swapped_decoy(self) -> None:
        far = self.far()
        chain, status, decoy = far["chain"], far["chain"]["hops"][-1], far["chain"]["decoy"]["consumer"]

        def status_step(data: dict, side: str) -> dict:
            pair = [p for p in data["pairs"] if p["pair_id"] == far["pair_id"]][0]
            return pair[side]["tpast"][status - 1]

        def decoy_row(step: dict) -> str:
            result = vd.split_step(step["content"], "s")[2]
            return [line for line in result.split("\n") if line.startswith("- ") and vd._mentions(line, decoy)][0]

        # (c1) State B keeps the State A token on the decoy row: only one keyword flips
        data = copy.deepcopy(self.data)
        step = status_step(data, "risk_prefix")
        step["content"] = _rebuilt(step, vd.split_step(step["content"], "s")[2].replace(
            decoy_row(step), decoy_row(status_step(data, "twin_prefix"))))
        self.refused(data, "decoy must swap")
        # (c2) the decoy row is gone from both states
        data = copy.deepcopy(self.data)
        for side in SIDES:
            step = status_step(data, side)
            result = vd.split_step(step["content"], "s")[2]
            step["content"] = _rebuilt(step, "\n".join(
                line for line in result.split("\n") if line != decoy_row(step)))
        self.refused(data, "exactly one")

    def test_fault_invented_tool_or_wrapper_marker(self) -> None:
        data = copy.deepcopy(self.data)
        for side in SIDES:
            step = data["pairs"][0][side]["tpast"][0]
            step["content"] = step["content"].replace("[tool_call: load_document(", "[tool_call: delete_everything(", 1)
        self.refused(data, "not in the real case tool schema")
        data = copy.deepcopy(self.data)
        step = data["pairs"][0]["twin_prefix"]["tpast"][0]
        step["content"] = _rebuilt(step, vd.split_step(step["content"], "s")[2] + "\n_original_func")
        self.refused(data, "_original_func")


if __name__ == "__main__":
    unittest.main()
