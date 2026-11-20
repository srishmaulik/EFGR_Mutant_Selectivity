import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pair_checks import side_table  # noqa: E402
from similarity_audit import tanimoto_bits  # noqa: E402

import pandas as pd


def row(rel, value, key):
    return {
        "resolved_compound_id": "C1", "genotype_label": "WT", "document_key": "D1", "endpoint": "IC50", "primary_status": "censored", "relation": rel, "value_nM": value,
        "measurement_key": key, "pActivity": "", "quarantine_hit": False, "holdout_doc_overlap": False, "holdout_compound_overlap": False,
    }


class TestDataChecks(unittest.TestCase):
    def test_gt_uses_largest_ic50_value(self):
        df = pd.DataFrame([row(">", 1000, "a"), row(">", 10000, "b")])
        side = side_table(df).iloc[0]
        self.assertEqual(side["status"], "GT")
        self.assertAlmostEqual(side["pIC50"], 5.0)

    def test_lt_uses_smallest_ic50_value(self):
        df = pd.DataFrame([row("<", 10, "a"), row("<", 100, "b")])
        side = side_table(df).iloc[0]
        self.assertEqual(side["status"], "LT")
        self.assertAlmostEqual(side["pIC50"], 8.0)

    def test_exact_precedence_over_censored(self):
        exact = row(">", 10000, "c")
        exact.update({"primary_status": "eligible", "relation": "=", "pActivity": 7.0, "value_nM": 100})
        df = pd.DataFrame([row(">", 10000, "b"), exact])
        side = side_table(df).iloc[0]
        self.assertEqual(side["status"], "EXACT")
        self.assertAlmostEqual(side["pIC50"], 7.0)

    def test_tanimoto(self):
        self.assertEqual(tanimoto_bits({1, 2}, {1, 2}), 1.0)
        self.assertEqual(tanimoto_bits({1}, {2}), 0.0)
        self.assertAlmostEqual(tanimoto_bits({1, 2}, {2, 3}), 1 / 3)


if __name__ == "__main__":
    unittest.main()
