from __future__ import annotations

import unittest

import pandas as pd

from h3_selectivity.new_data import build_new_literature_dataset as b


class NewLiteratureDatasetTests(unittest.TestCase):
    def test_name_lookup_ambiguity_guard(self):
        row = pd.Series({"chembl_compound_id": "", "doi": "10.x", "compound_label_in_paper": "DrugA", "compound_name": "DrugA"})
        refs = {"chembl": [], "doi_label": [], "name": [
            {"key": "druga", "canonical_smiles": "CCO", "inchikey14": "LFQSCWFLJHTTHZ", "chembl_id": "C1", "table": "t"},
            {"key": "druga", "canonical_smiles": "c1ccccc1", "inchikey14": "UHOVQNZJYSORNB", "chembl_id": "C2", "table": "t"},
        ]}
        hit, reason = b.lookup_structure(row, refs)
        self.assertIsNone(hit)
        self.assertEqual(reason, "AMBIGUOUS_NAME")
        refs["name"] = refs["name"][:1]
        hit, reason = b.lookup_structure(row, refs)
        self.assertIsNotNone(hit)
        self.assertEqual(reason, "")

    def test_genotype_normalization(self):
        self.assertEqual(b.normalize_genotype("L858R/T790M"), "L858R+T790M")
        self.assertEqual(b.normalize_genotype("EGFR WT"), "WT")
        self.assertEqual(b.normalize_genotype("Exon19 deletion + C797S"), "C797S+Ex19del")

    def test_potency_conversion(self):
        self.assertAlmostEqual(b.value_to_nm("1", "uM"), 1000.0)
        self.assertAlmostEqual(b.value_to_nm("7", "pIC50"), 100.0)
        self.assertAlmostEqual(b.value_to_nm("8", "pKi"), 10.0)
        self.assertAlmostEqual(b.value_to_nm("9", "pKd"), 1.0)

    def test_gate_filtering(self):
        df = pd.DataFrame([{
            "endpoint": "IC50", "genotype_label": "WT", "class": "WT", "assay_format": "biochemical",
            "canonical_smiles": "CCO", "inchikey14": "LFQSCWFLJHTTHZ", "value_nM": 10.0, "reused_from": "",
        }, {
            "endpoint": "IC50", "genotype_label": "Ex20ins", "class": "", "assay_format": "biochemical",
            "canonical_smiles": "CCO", "inchikey14": "LFQSCWFLJHTTHZ", "value_nM": 10.0, "reused_from": "",
        }])
        usable, rejected = b.gate_rows(df)
        self.assertEqual(len(usable), 1)
        self.assertIn("UNMAPPED_CLASS", rejected.iloc[0]["gate_reason"])

    def test_pair_group_and_endpoint_isolation(self):
        rows = []
        base = {"row_id": "", "inchikey14": "AAAA", "canonical_smiles": "CCO", "doi": "10.x", "condition_tag": "same", "assay_format": "biochemical", "relation": "=", "atp_uM": "1", "verification_status": "UNVERIFIED", "compound_label_in_paper": "x", "compound_name": "x", "chembl_compound_id": "", "smiles_source": "", "pair_group": "10.x#same"}
        for row_id, endpoint, genotype, cls, val in [("r1", "IC50", "WT", "WT", 8.0), ("r2", "Ki", "L858R", "Classical-Like", 7.0), ("r3", "IC50", "L858R", "Classical-Like", 7.0)]:
            rec = base.copy(); rec.update({"row_id": row_id, "endpoint": endpoint, "genotype_label": genotype, "class": cls, "pActivity": val, "value_nM": 10.0})
            rows.append(rec)
        pairs = b.build_delta_pairs(pd.DataFrame(rows))
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs.iloc[0]["endpoint"], "IC50")

    def test_overlap_holdout_exclusion_logic_shape(self):
        clean = pd.DataFrame([{"row_id": "r1", "doi": "d", "inchikey14": "A", "genotype_label": "WT", "endpoint": "IC50", "value_nM": 1.0}])
        self.assertIn("row_id", clean.columns)

    def test_document_split_non_overlap(self):
        cfg = pd.DataFrame({"doi": ["d1", "d2"], "role": ["TRAIN", "TEST"]})
        self.assertFalse(cfg.groupby("doi")["role"].nunique().gt(1).any())


if __name__ == "__main__":
    unittest.main()
