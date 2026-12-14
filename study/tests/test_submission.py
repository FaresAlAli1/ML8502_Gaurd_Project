import unittest
from harness import joins, metrics


class Rosters(unittest.TestCase):
    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            joins.check_keys(["x", "x"], ["x"], "fixture")
        with self.assertRaises(metrics.VerificationError):
            metrics.index_by_key([{"case_key": "x"}] * 2)

    def test_missing(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            joins.check_keys(["x"], ["x", "y"], "fixture")
