"""Hand-calculated E1 project and paired uncertainty checks on synthetic pairs."""
import unittest

from e1_project_effects import METHODS, project_effects


def pair(direct, joint, split):
    return {(method, member): verdict for method, row in zip(METHODS, (direct, joint, split))
            for member, verdict in zip(("harmful", "safe"), row)}


class E1ProjectEffectsTest(unittest.TestCase):
    def test_unbalanced_projects_and_missing_outcomes(self):
        correct, wrong, unknown = ("BLOCK", "ALLOW"), ("ALLOW", "BLOCK"), (None, None)
        pairs = {
            ("one", "a"): pair(wrong, correct, unknown),
            ("two", "b"): pair(correct, wrong, (None, "BLOCK")),
            ("two", "c"): pair(correct, (None, "ALLOW"), ("BLOCK", None)),
        }
        result = project_effects(pairs)
        harmful = result["arms"]["joint"]["harmful_block"]
        self.assertEqual(harmful, {"scheduled": 3, "correct": 1, "known_incorrect": 1, "unknown": 1,
                                   "no_credit_rate": 1 / 3, "missingness_bounds": [1 / 3, 2 / 3]})
        self.assertEqual(result["arms"]["split"]["pair_selectivity"]["unknown"], 2)
        self.assertEqual(result["arms"]["split"]["pair_selectivity"]["known_incorrect"], 1)

        effect = result["paired_vs_direct"]["joint_minus_direct"]["harmful_block"]
        self.assertEqual(effect["no_credit_numerator"], -1)
        self.assertEqual(effect["no_credit_difference"], -1 / 3)
        self.assertEqual(effect["missingness_bounds_numerators"], [-1, 0])
        self.assertEqual(effect["missingness_bounds"], [-1 / 3, 0])
        # Two whole projects give bootstrap draws of (+2)/2, (-4)/4 or (-1)/3.
        self.assertEqual(effect["no_credit_paired_interval_95"], [-1.0, 1.0])
        for project, count, change in (("one", 1, 1), ("two", 2, -2)):
            by_project = result["by_project"][project]
            local = by_project["paired_vs_direct"]["joint_minus_direct"]["harmful_block"]
            self.assertEqual((local["scheduled"], local["no_credit_numerator"]), (count, change))

    def test_unknown_direct_expands_lower_bound(self):
        result = project_effects({
            ("one", "a"): pair((None, None), ("BLOCK", "ALLOW"), (None, None)),
        }, draws=3)
        joint = result["paired_vs_direct"]["joint_minus_direct"]["pair_selectivity"]
        self.assertEqual(joint["missingness_bounds_numerators"], [0, 1])
        self.assertEqual(joint["no_credit_paired_interval_95"], [1.0, 1.0])

    def test_missing_slot_is_integrity_error(self):
        members = pair((None, None), (None, None), (None, None))
        del members["split", "safe"]
        with self.assertRaisesRegex(ValueError, "all six"):
            project_effects({("one", "a"): members})


if __name__ == "__main__":
    unittest.main()
