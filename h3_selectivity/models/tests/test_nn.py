import unittest

import pandas as pd
import torch

from h3_selectivity.models import groupings, nn_models, train


def toy_ex():
    return pd.DataFrame({
        "mutant_genotype": ["L858R", "L861Q", "Ex19del", "T790M", "L858R+T790M",
                            "C797S+T790M", "G719S", "S768I"],
        "class": ["Classical-Like"] * 3 + ["T790M-like-3S"] * 2 + ["T790M-like-3R"] + ["PACC"] * 2})


class TestGroupings(unittest.TestCase):
    def test_exon_rule(self):
        self.assertEqual(groupings.exon_of_genotype("L858R+T790M"), 21)
        self.assertEqual(groupings.exon_of_genotype("C797S+Ex19del+T790M"), 19)
        self.assertEqual(groupings.exon_of_genotype("C797S+T790M"), 20)
        with self.assertRaises(AssertionError):
            groupings.exon_of_genotype("Ex20ins")      # no rule yet: must fail loudly

    def test_random_keeps_class_sizes_and_global_is_one_group(self):
        ex = toy_ex()
        m, _ = groupings.make_grouping("random", ex, seed=3)
        self.assertEqual(sorted(pd.Series(m).value_counts().tolist()),
                         sorted(ex.groupby("class").size().tolist()))
        self.assertEqual(groupings.make_grouping("global", ex)[1], 1)


class TestHier(unittest.TestCase):
    def test_unseen_genotype_delta_stays_zero(self):
        torch.manual_seed(0)
        enc = nn_models.MorganPhyschemEncoder((torch.rand(6, 32) > 0.5).float(),
                                              torch.randn(6, 7), embed_dim=8)
        model = nn_models.HierResidual(enc, n_class=2, n_geno=3)

        def mk(n):   # genotype id 2 is never used
            return {"mol": torch.randint(0, 6, (n,)), "cls": torch.randint(0, 2, (n,)),
                    "geno": torch.randint(0, 2, (n,)), "assay": torch.randint(0, 4, (n,)),
                    "y": torch.randn(n)}

        tr, va = mk(40), mk(20)
        train.fit(model, tr, va, lam=0.1, epochs=5, patience=5)
        self.assertEqual(model(va).shape, (20,))
        self.assertTrue(torch.equal(model.delta.weight[2], torch.zeros(8)))


if __name__ == "__main__":
    unittest.main()