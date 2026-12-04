import tempfile
import unittest
from pathlib import Path

from h3_selectivity.models import tune_h1_report as r


class TestTuneH1Report(unittest.TestCase):
    def test_verdict_edges_and_seed_rule(self):
        inc = {"M": 0.84, "val_mse": 1.20}
        self.assertEqual(r.verdict({"M": 0.825, "val_mse": 1.21}, inc,
                                   [0.82, 0.83, 0.825], [0.84, 0.83, 0.85]), "IMPROVED")
        self.assertEqual(r.verdict({"M": 0.825, "val_mse": 1.25}, inc,
                                   [0.82, 0.83, 0.825], [0.84, 0.83, 0.85]), "MIXED")
        self.assertEqual(r.verdict({"M": 0.856, "val_mse": 1.20}, inc), "WORSE")
        self.assertEqual(r.verdict({"M": 0.83, "val_mse": 1.20}, inc), "NEUTRAL")

    def test_regime_and_jaggedness(self):
        self.assertEqual(r.regime(0.1, 1.0)[1], "OVERFIT")
        self.assertEqual(r.regime(0.6, 1.0)[1], "BALANCED")
        self.assertEqual(r.regime(0.9, 1.0)[1], "UNDERFIT")
        self.assertAlmostEqual(r.jaggedness([1.0, 1.02, 1.01]), 0.015)

    def test_report_writer(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            r.update_outputs(p, [{"run_id": "R01", "encoder": "morgan", "M": 1, "SE": 0,
                                  "val_mse": 1, "pearson": 0, "WT_mae": 1,
                                  "unseen_mae": 1, "r": 0.1, "J": 0.1, "verdict": "INC"}], ["## R01"])
            self.assertTrue((p / "ledger.csv").exists())
            self.assertTrue((p / "leaderboard.md").exists())
            self.assertTrue((p / "h1_tuning_report.md").exists())


if __name__ == "__main__":
    unittest.main()
