import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from h3_selectivity.models import features_unimol, nn_models, compare_h1_unimol
from h3_selectivity.models.nn_models_unimol import DeepUniMolPhyschemEncoder


class TestUniMolPath(unittest.TestCase):
    def test_alignment_and_scaler_train_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "u.npz"
            np.savez(path, ik14=np.array(["b", "a", "c"]),
                     emb=np.array([[10., 10.], [1., 2.], [100., 200.]], dtype=np.float32),
                     smiles=np.array(["B", "A", "C"]))
            feats = SimpleNamespace(ids=["a", "b", "c"], index={"a": 0, "b": 1, "c": 2})
            emb = features_unimol.align_embeddings(feats, path)
            self.assertTrue(np.allclose(emb[0], [1., 2.]))
            scaler1 = features_unimol.fit_scaler(feats, emb, ["a", "b"])
            emb_changed = emb.copy(); emb_changed[2] = [999., 999.]
            scaler2 = features_unimol.fit_scaler(feats, emb_changed, ["a", "b"])
            self.assertTrue(np.allclose(scaler1["mean"], scaler2["mean"]))
            self.assertTrue(np.allclose(scaler1["std"], scaler2["std"]))

    def test_encoder_shape_param_count_and_finite(self):
        bits_m = torch.randn(7, 2048)
        bits_u = torch.randn(7, 12)
        phys = torch.randn(7, 7)
        m = nn_models.DeepMorganPhyschemEncoder(bits_m, phys, d=128, widths=(256, 128))
        u = DeepUniMolPhyschemEncoder(bits_u, phys, d=128, widths=(256, 128))
        out = u(torch.tensor([0, 2, 4]))
        self.assertEqual(tuple(out.shape), (3, 128))
        self.assertTrue(torch.isfinite(out).all())
        m_params = sum(p.numel() for p in m.parameters())
        u_params = sum(p.numel() for p in u.parameters())
        self.assertEqual(m_params - u_params, (2048 - 12) * 256)

    def test_paired_mae_bootstrap_smoke(self):
        a = pd.DataFrame({"document_key": ["d1", "d1", "d2"], "y_true": [1., 2., 3.],
                          "y_pred": [1., 2., 3.]})
        b = pd.DataFrame({"document_key": ["d1", "d1", "d2"], "y_true": [1., 2., 3.],
                          "y_pred": [2., 3., 4.]})
        diff, ci = compare_h1_unimol.paired_mae_bootstrap(a, b, B=20, seed=0)
        self.assertLess(diff, 0)
        self.assertEqual(len(ci), 2)


if __name__ == "__main__":
    unittest.main()
