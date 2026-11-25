import unittest

import numpy as np
import pandas as pd

from h3_selectivity.models import metrics

def toy():
    return pd.DataFrame({
        "document_key": ["a", "a", "b", "c"],
        "delta": [1.0, 2.0, 0.0, 3.0],
        "pred": [1.5, 2.0, -1.0, 3.0],      # errors: 0.5, 0, 1, 0
        "perfect": [1.0, 2.0, 0.0, 3.0],
    })


class TestMetrics(unittest.TestCase):
    def test_point_estimates_by_hand(self):
        s = metrics.summarize(toy(), "pred")
        self.assertAlmostEqual(s["mae"], 0.375)            # 1.5 / 4 pairs, pooled
        self.assertNotAlmostEqual(s["mae"], (0.25 + 1 + 0) / 3)  # not mean of doc MAEs
        self.assertAlmostEqual(s["rmse"], np.sqrt(1.25 / 4))
        self.assertAlmostEqual(s["bias"], -0.125)
        self.assertEqual((s["n_pairs"], s["n_docs"]), (4, 3))

    def test_paired_self_difference_is_zero(self):
        d, lo, hi = metrics.paired_mae_diff(toy(), "pred", "pred")
        self.assertEqual((d, lo, hi), (0.0, 0.0, 0.0))

    def test_paired_sign(self):
        d, _, _ = metrics.paired_mae_diff(toy(), "perfect", "pred")
        self.assertAlmostEqual(d, -0.375)                   # perfect model is better

    def test_one_document_gives_nan_ci_not_crash(self):
        one = toy()[toy()["document_key"] == "a"]
        s = metrics.summarize(one, "pred")
        self.assertTrue(np.isnan(s["mae_lo"]))
        self.assertAlmostEqual(s["mae"], 0.25)

    def test_empty_and_constant(self):
        self.assertEqual(metrics.summarize(toy().iloc[0:0], "pred")["n_pairs"], 0)
        c = toy().assign(const=1.0)
        self.assertTrue(np.isnan(metrics.summarize(c, "const")["spearman"]))

    def test_reproducible_and_ordered(self):
        a = metrics.summarize(toy(), "pred")
        b = metrics.summarize(toy(), "pred")
        self.assertEqual(a, b)
        self.assertLessEqual(a["mae_lo"], a["mae_hi"])


if __name__ == "__main__":
    unittest.main()