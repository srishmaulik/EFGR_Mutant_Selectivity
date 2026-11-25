import unittest

import numpy as np
import pandas as pd

from h3_selectivity.models import baselines


class TestMeans(unittest.TestCase):
    def test_fallback_chain(self):
        train = pd.DataFrame({"class": ["A", "A", "B"],
                              "mutant_genotype": ["g1", "g2", "g3"],
                              "delta": [1.0, 3.0, 10.0]})
        means = baselines.fit_means(train)
        test = pd.DataFrame({"class": ["A", "A", "C"],
                             "mutant_genotype": ["g1", "g_new", "g_x"]})
        out = baselines.predict_means(test, means)
        self.assertEqual(list(out["geno_fallback"]), ["genotype", "class", "global"])
        np.testing.assert_allclose(out["pred_genotype_mean"], [1.0, 2.0, 14 / 3])
        np.testing.assert_allclose(out["pred_class_mean"], [2.0, 2.0, 14 / 3])

        