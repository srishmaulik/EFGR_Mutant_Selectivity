import unittest

import numpy as np
import torch

from h3_selectivity.models import tune_h1_v2 as v2


class TuneH1V2Tests(unittest.TestCase):
    def test_one_change_allows_bracketed_lr_settings(self):
        parent = v2.config_for_track("M")
        child = dict(parent)
        child.update({"lr": 3e-4, "patience": 50, "max_epochs": 400})
        v2.one_change(parent, child, "lr")

    def test_one_change_rejects_two_independent_changes(self):
        parent = v2.config_for_track("U")
        child = dict(parent)
        child.update({"lr": 3e-4, "batch": 128})
        with self.assertRaises(AssertionError):
            v2.one_change(parent, child, "lr")

    def test_default_model_path_only_for_neutral_options(self):
        c = v2.config_for_track("M")
        self.assertTrue(v2.is_default_model_path(c))
        c["activation"] = "gelu"
        self.assertFalse(v2.is_default_model_path(c))

    def test_l2_embedding_scaling_is_finite_and_unit_norm(self):
        raw = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
        feats = type("F", (), {"index": {"a": 0, "b": 1}})()
        out = v2.apply_embedding_scaling(raw, feats, ["a"], "l2norm")
        self.assertTrue(np.isfinite(out).all())
        self.assertAlmostEqual(float(np.linalg.norm(out[0])), 1.0)
        self.assertEqual(float(np.linalg.norm(out[1])), 0.0)

    def test_flexible_encoder_shape(self):
        bits = torch.randn(5, 12)
        phys = torch.randn(5, 7)
        enc = v2.FlexibleEncoder(bits, phys, d=16, widths=(8,), input_dropout=0.0,
                                 phys_hidden=4, activation="gelu", normalization="layernorm_encoder")
        out = enc(torch.tensor([0, 1, 2]))
        self.assertEqual(tuple(out.shape), (3, 16))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
