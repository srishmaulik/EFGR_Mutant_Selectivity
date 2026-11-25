import unittest

import numpy as np

from h3_selectivity.models import features


def fake(raw):
    raw = np.array(raw, dtype=np.float32)
    ids = [f"c{i}" for i in range(len(raw))]
    return features.Features(ids, {k: i for i, k in enumerate(ids)},
                             np.zeros((len(raw), 4), np.float32), raw)


class TestFeatures(unittest.TestCase):
    def test_salt_gives_same_features_as_parent(self):
        a = features.standardize("CC(=O)Oc1ccccc1C(=O)O")
        b = features.standardize("CC(=O)Oc1ccccc1C(=O)O.Cl")
        np.testing.assert_array_equal(features.morgan_bits(a), features.morgan_bits(b))
        np.testing.assert_allclose(features.physchem(a), features.physchem(b))

    def test_stereoisomers_get_identical_features(self):
        a = features.standardize("C[C@H](N)C(=O)O")
        b = features.standardize("C[C@@H](N)C(=O)O")
        np.testing.assert_array_equal(features.morgan_bits(a), features.morgan_bits(b))

    def test_ethanol_by_hand(self):
        p = dict(zip(features.cfg.PHYSCHEM_COLS,
                     features.physchem(features.standardize("CCO"))))
        self.assertAlmostEqual(p["MolWt"], 46.07, places=1)
        self.assertAlmostEqual(p["TPSA"], 20.23, places=1)
        self.assertEqual((p["NumHDonors"], p["NumHAcceptors"], p["NumRotatableBonds"]),
                         (1, 1, 0))
        self.assertAlmostEqual(p["FractionCSP3"], 1.0)

    def test_scaler_ignores_non_train_compounds(self):
        raw = [[1.0] * 7, [3.0] * 7, [5.0] * 7]
        s1 = features.fit_scaler(fake(raw), ["c0", "c1"])
        raw[2] = [999.0] * 7                      # change a val/test-only compound
        s2 = features.fit_scaler(fake(raw), ["c0", "c1"])
        np.testing.assert_array_equal(s1["mean"], s2["mean"])
        np.testing.assert_array_equal(s1["std"], s2["std"])

    def test_duplicate_train_ids_count_once(self):
        f = fake([[1.0] * 7, [3.0] * 7])
        s = features.fit_scaler(f, ["c0", "c0", "c1"])
        self.assertEqual(s["n_train_compounds"], 2)
        np.testing.assert_allclose(s["mean"], 2.0)

    def test_clipping(self):
        f = fake([[0.0] * 7] * 9 + [[100.0] * 7])
        s = features.fit_scaler(f, [f"c{i}" for i in range(9)])   # train std=0 -> guard to 1
        z = features.apply_scaler(f.phys_raw, s)
        self.assertLessEqual(float(np.abs(z).max()), features.cfg.CLIP_Z)


if __name__ == "__main__":
    unittest.main()