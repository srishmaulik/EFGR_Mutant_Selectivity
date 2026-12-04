import unittest

import pandas as pd
import torch
from torch import nn

from h3_selectivity.models import config as cfg, data_h1, groupings, nn_data_h1, nn_models, run_h1


class CountingEncoder(nn.Module):
    def __init__(self, z):
        super().__init__()
        self.embed_dim = z.shape[1]
        self.z = z
        self.calls = 0

    def forward(self, mol_idx):
        self.calls += 1
        return self.z[mol_idx]


def toy_rows():
    return pd.DataFrame([
        {"resolved_compound_id": "C1", "genotype_label": "WT", "document_key": "D1", "pIC50": 6.0,
         "class": "WT", "split": "train", "assay_format": "biochemical", "relation": "=", "units_raw": "nM",
         "measurement_key": "m1", "task_key": "t1"},
        {"resolved_compound_id": "C1", "genotype_label": "WT", "document_key": "D1", "pIC50": 8.0,
         "class": "WT", "split": "train", "assay_format": "cellular", "relation": "=", "units_raw": "nM",
         "measurement_key": "m2", "task_key": "t1"},
        {"resolved_compound_id": "C2", "genotype_label": "L858R", "document_key": "D2", "pIC50": 7.0,
         "class": "Classical-Like", "split": "val", "assay_format": "cellular", "relation": "=", "units_raw": "nM",
         "measurement_key": "m3", "task_key": "t2"},
    ])


class H1Tests(unittest.TestCase):
    def test_collapse_replicates_toy(self):
        out = data_h1.collapse_replicates(toy_rows()).sort_values(cfg.H1_KEY_COLS).reset_index(drop=True)
        wt = out[out["genotype_label"].eq("WT")].iloc[0]
        self.assertEqual(wt["pIC50"], 7.0)
        self.assertEqual(wt["n_rep"], 2)
        self.assertEqual(wt["spread"], 2.0)
        self.assertEqual(wt["assay_format"], "unknown_or_mixed")

    def test_grouping_wt_separate_and_random_sizes(self):
        df = pd.DataFrame({"genotype_label": ["WT", "L858R", "T790M", "Ex19del"],
                           "class": ["WT", "Classical-Like", "T790M-like-3S", "Classical-Like"]})
        for arm in ["singleton", "class", "exon", "random", "global"]:
            mapping, _ = groupings.make_grouping(arm, df, seed=1, col="genotype_label")
            self.assertNotIn(mapping["WT"], {mapping[g] for g in mapping if g != "WT"})
        rnd, _ = groupings.make_grouping("random", df, seed=1, col="genotype_label")
        sizes = pd.Series({g: v for g, v in rnd.items() if g != "WT"}).value_counts().sort_values().tolist()
        self.assertEqual(sizes, [1, 2])

    def test_exon_unknown_asserts_and_tokens(self):
        df = pd.DataFrame({"genotype_label": ["WT", "BOGUS"], "class": ["WT", "Classical-Like"]})
        with self.assertRaises(AssertionError):
            groupings.make_grouping("exon", df, col="genotype_label")
        tok = groupings.token_map(pd.DataFrame({"genotype_label": ["WT", "L858R+T790M"]}))
        self.assertTrue((groupings.genotype_token_vector("WT", tok) == 0).all())
        self.assertEqual(groupings.genotype_token_vector("L858R+T790M", tok).sum(), 2.0)

    def test_paper_map_train_only(self):
        df = pd.DataFrame({"document_key": ["D1", "D2"], "split": ["train", "train"]})
        paper_map = nn_data_h1.build_paper_map(df)
        self.assertEqual(set(paper_map.values()), {1, 2})
        rows = toy_rows()
        rows.loc[rows["split"].eq("val"), "document_key"] = "D3"
        feats = type("F", (), {"index": {"IK1": 0, "IK2": 1}})()
        rows["ik14"] = ["IK1", "IK1", "IK2"]
        group_map = {"WT": 0, "L858R": 1}
        geno_map = {"WT": 0, "L858R": 1}
        tok_map = {"L858R": 0}
        tensors = nn_data_h1.split_tensors_h1(rows, feats, group_map, geno_map, tok_map, paper_map)
        self.assertEqual(tensors["paper"][-1].item(), 0)

    def test_deep_encoder_shapes_and_counts(self):
        bits = torch.randn(5, cfg.MORGAN_BITS)
        phys = torch.randn(5, len(cfg.PHYSCHEM_COLS))
        for widths in run_h1.ENC_WIDTHS:
            enc = nn_models.DeepMorganPhyschemEncoder(bits, phys, d=run_h1.D_EMBED, widths=widths)
            n_params = sum(p.numel() for p in enc.parameters())
            print(f"encoder widths={widths} params={n_params}")
            out = enc(torch.tensor([0, 1, 2]))
            self.assertEqual(tuple(out.shape), (3, run_h1.D_EMBED))
            self.assertEqual(enc.embed_dim, run_h1.D_EMBED)
            linears = [m for m in enc.modules() if isinstance(m, nn.Linear)]
            self.assertEqual(len(linears), 4)  # 3 drug-path linears plus physchem linear.

    def test_gated_head_shapes_gradients_and_delta(self):
        bits = torch.randn(4, 8)
        phys = torch.randn(4, 7)
        for n_hidden in [1, 2, 3]:
            enc = nn_models.DeepMorganPhyschemEncoder(bits, phys, d=16, widths=(8, 4))
            model = nn_models.GatedHeadMLP(enc, n_gates=3, n_geno=4, n_tokens=2, n_papers=2,
                                          hidden_dim=16, n_hidden=n_hidden)
            self.assertIsInstance(model.mlp[0], nn.Linear)
            b = {"mol": torch.tensor([0, 1]), "gate": torch.tensor([0, 2]),
                 "geno": torch.tensor([1, 2]), "tokens": torch.zeros(2, 2),
                 "assay": torch.tensor([0, 1]), "paper": torch.tensor([0, 2])}
            self.assertEqual(tuple(model(b).shape), (2,))
        model.zero_grad()
        for module in model.mlp:
            if isinstance(module, nn.Linear):
                nn.init.constant_(module.bias, 1.0)
        one = {k: v[:1] for k, v in b.items()}
        model(one).sum().backward()
        grad = model.readout.weight.grad
        self.assertGreater(grad[0].abs().sum().item(), 0)
        self.assertEqual(grad[1].abs().sum().item(), 0)
        self.assertEqual(grad[2].abs().sum().item(), 0)
        old_delta = model.delta.weight.detach().clone()
        self.assertTrue(torch.equal(model.delta.weight[3], old_delta[3]))
        self.assertEqual(model.paper.weight.grad[0].abs().sum().item(), 0)

    def test_predict_delta_once_and_matches_gathered_difference(self):
        z = torch.randn(3, 5)
        enc = CountingEncoder(z)
        model = nn_models.GatedHeadMLP(enc, n_gates=2, n_assay=3, hidden_dim=8, n_hidden=1)
        model.eval()
        pair = {"mol": torch.tensor([0, 1]), "mut_gate": torch.tensor([0, 1]),
                "mut_geno": torch.zeros(2, dtype=torch.long), "mut_tokens": torch.zeros(2, 0),
                "mut_assay": torch.tensor([0, 1]), "wt_gate": torch.tensor([1, 0]),
                "wt_geno": torch.zeros(2, dtype=torch.long), "wt_tokens": torch.zeros(2, 0),
                "wt_assay": torch.tensor([2, 2])}
        delta = model.predict_delta(pair)
        self.assertEqual(enc.calls, 1)
        z_drug = z[pair["mol"]]
        expected = (model.forward_gate(z_drug, pair["mut_gate"], pair["mut_geno"], pair["mut_tokens"], pair["mut_assay"])
                    - model.forward_gate(z_drug, pair["wt_gate"], pair["wt_geno"], pair["wt_tokens"], pair["wt_assay"]))
        self.assertTrue(torch.allclose(delta, expected))

    def test_unpivot_h3_pairs_drops_nonexact_individual_rows(self):
        pairs = pd.DataFrame([
            {"resolved_compound_id": "C1", "document_key": "D1", "mutant_genotype": "L858R",
             "class": "Classical-Like", "split": "val", "ik14": "IK1", "smiles": "CC",
             "delta_kind": "LOWER_BOUND_ON_SELECTIVITY", "pIC50_mut": 8.0, "pIC50_wt": 6.0,
             "status_mut": "EXACT", "status_wt": "GT", "assay_format_mut": "cellular",
             "assay_format_wt": "cellular", "n_side_rows_mut": 1, "n_side_rows_wt": 1,
             "measurement_keys_mut": "m1", "measurement_keys_wt": "m2"},
            {"resolved_compound_id": "C2", "document_key": "D2", "mutant_genotype": "T790M",
             "class": "T790M-like-3S", "split": "test", "ik14": "IK2", "smiles": "CCC",
             "delta_kind": "UPPER_BOUND_ON_SELECTIVITY", "pIC50_mut": 7.0, "pIC50_wt": 5.0,
             "status_mut": "LT", "status_wt": "EXACT", "assay_format_mut": "biochemical",
             "assay_format_wt": "biochemical", "n_side_rows_mut": 1, "n_side_rows_wt": 1,
             "measurement_keys_mut": "m3", "measurement_keys_wt": "m4"},
        ])
        single = data_h1.unpivot_h3_pairs_to_single_rows(pairs)
        self.assertEqual(len(single), 4)
        exact = data_h1.exact_h3_single_rows(single)
        self.assertEqual(len(exact), 2)
        self.assertEqual(set(exact["role"]), {"mutant", "wt"})
        self.assertEqual(set(exact["relation"]), {"="})
        self.assertIn("L858R", set(exact["genotype_label"]))
        self.assertIn("WT", set(exact["genotype_label"]))

    def test_h3_unpivoted_eval_doc_separation_overlap_cap_and_seed(self):
        h1 = data_h1.load()
        capped_a, audit_a = data_h1.build_h3_unpivoted_eval_splits(h1, max_overlap=0.15, seed=0)
        capped_b, audit_b = data_h1.build_h3_unpivoted_eval_splits(h1, max_overlap=0.15, seed=0)
        h1_train_docs = set(h1.rows.loc[h1.rows["split"].eq("train"), "document_key"].astype(str))
        self.assertEqual(len(set(capped_a["document_key"].astype(str)) & h1_train_docs), 0)
        self.assertLessEqual(audit_a["unique_overlap_ratio"], 0.15)
        self.assertLessEqual(audit_a["row_overlap_ratio"], 0.15)
        self.assertEqual(audit_a["kept_seen_ik14"], audit_b["kept_seen_ik14"])
        self.assertEqual(capped_a[["pair_key", "role", "split"]].to_dict("records"),
                         capped_b[["pair_key", "role", "split"]].to_dict("records"))
        self.assertTrue(set(capped_a["split"]).issubset({"val", "test"}))


if __name__ == "__main__":
    unittest.main()
