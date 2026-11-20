import sys
import unittest
from pathlib import Path
import math

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selectivity_builder import build_delta_pairs, collapse_side_precedence, collapse_side_replicates, delta_kind  # noqa: E402


def row(compound="C1", genotype="WT", doc="D1", status="eligible", relation="=",
        value=100.0, p=7.0, assay="biochemical", key="m1", assay_id="A1", q=False, hd=False, hc=False):
    return {
        "resolved_compound_id": compound,
        "genotype_label": genotype,
        "document_key": doc,
        "primary_status": status,
        "endpoint": "IC50",
        "relation": relation,
        "value_nM": value,
        "pActivity": p,
        "assay_format": assay,
        "measurement_key": key,
        "condition_metadata": f'{{"assay_chembl_id": "{assay_id}"}}' if assay_id is not None else "{}",
        "quarantine_hit": q,
        "holdout_doc_overlap": hd,
        "holdout_compound_overlap": hc,
    }


CLASS_MAP = pd.DataFrame([
    {"genotype_label": "WT", "class": "WT", "evidence": "reference"},
    {"genotype_label": "L858R", "class": "Classical-Like", "evidence": "exact"},
    {"genotype_label": "Ex20ins", "class": "", "evidence": "unmapped"},
])


class TestSelectivityBuilder(unittest.TestCase):
    def test_delta_kind_matrix(self):
        self.assertEqual(delta_kind("EXACT", "EXACT"), "EXACT")
        self.assertEqual(delta_kind("EXACT", "GT"), "LOWER_BOUND_ON_SELECTIVITY")
        self.assertEqual(delta_kind("LT", "EXACT"), "LOWER_BOUND_ON_SELECTIVITY")
        self.assertEqual(delta_kind("EXACT", "LT"), "UPPER_BOUND_ON_SELECTIVITY")
        self.assertEqual(delta_kind("GT", "EXACT"), "UPPER_BOUND_ON_SELECTIVITY")
        self.assertEqual(delta_kind("GT", "LT"), "SKIP")

    def test_exact_pair_and_assay_match(self):
        df = pd.DataFrame([
            row(genotype="WT", p=7.0, key="wt"),
            row(genotype="L858R", p=8.0, key="mut"),
        ])
        pairs = build_delta_pairs(df, CLASS_MAP)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs.loc[0, "delta_kind"], "EXACT")
        self.assertEqual(pairs.loc[0, "delta"], 1.0)
        self.assertTrue(pairs.loc[0, "assay_format_match"])

    def test_replicates_collapse_by_median(self):
        df = pd.DataFrame([
            row(genotype="WT", p=7.0, key="wt1"),
            row(genotype="WT", p=9.0, key="wt2"),
            row(genotype="L858R", p=8.0, key="mut1"),
            row(genotype="L858R", p=10.0, key="mut2"),
        ])
        sides = collapse_side_replicates(df.assign(status="EXACT", pIC50=df["pActivity"]))
        wt = sides[sides["genotype_label"].eq("WT")].iloc[0]
        mut = sides[sides["genotype_label"].eq("L858R")].iloc[0]
        self.assertEqual(wt["pIC50"], 8.0)
        self.assertEqual(mut["pIC50"], 9.0)

    def test_missing_wt_drops_pair(self):
        df = pd.DataFrame([row(genotype="L858R", p=8.0, key="mut")])
        self.assertTrue(build_delta_pairs(df, CLASS_MAP).empty)

    def test_blank_class_mutant_excluded(self):
        df = pd.DataFrame([
            row(genotype="WT", p=7.0, key="wt"),
            row(genotype="Ex20ins", p=8.0, key="mut"),
        ])
        self.assertTrue(build_delta_pairs(df, CLASS_MAP).empty)

    def test_exclusion_flags_remove_rows(self):
        df = pd.DataFrame([
            row(genotype="WT", p=7.0, key="wt"),
            row(genotype="L858R", p=8.0, key="mut", q=True),
        ])
        self.assertTrue(build_delta_pairs(df, CLASS_MAP).empty)

    def test_censored_wt_gt_exact_mut_is_lower_bound(self):
        df = pd.DataFrame([
            row(genotype="WT", status="censored", relation=">", value=100.0, key="wt"),
            row(genotype="L858R", p=8.0, key="mut"),
        ])
        pairs = build_delta_pairs(df, CLASS_MAP)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs.loc[0, "status_wt"], "GT")
        self.assertEqual(pairs.loc[0, "delta_kind"], "LOWER_BOUND_ON_SELECTIVITY")

    def test_both_censored_is_skip(self):
        df = pd.DataFrame([
            row(genotype="WT", status="censored", relation=">", value=100.0, key="wt"),
            row(genotype="L858R", status="censored", relation="<", value=10.0, key="mut"),
        ])
        pairs = build_delta_pairs(df, CLASS_MAP)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs.loc[0, "delta_kind"], "SKIP")

    def test_exact_takes_precedence_over_censored_same_side(self):
        df = pd.DataFrame([
            row(genotype="WT", p=7.0, key="wt_exact"),
            row(genotype="WT", status="censored", relation=">", value=10000.0, key="wt_cens"),
            row(genotype="L858R", p=8.0, key="mut"),
        ])
        sides = collapse_side_precedence(df)
        wt = sides[sides["genotype_label"].eq("WT")].iloc[0]
        self.assertEqual(wt["status"], "EXACT")
        self.assertEqual(wt["pIC50"], 7.0)

    def test_gt_uses_largest_ic50_for_smallest_pic50_upper_bound(self):
        df = pd.DataFrame([
            row(genotype="WT", status="censored", relation=">", value=1000.0, key="wt1"),
            row(genotype="WT", status="censored", relation=">", value=10000.0, key="wt2"),
        ])
        side = collapse_side_precedence(df).iloc[0]
        self.assertEqual(side["status"], "GT")
        self.assertAlmostEqual(side["pIC50"], 5.0)

    def test_lt_uses_smallest_ic50_for_largest_pic50_lower_bound(self):
        df = pd.DataFrame([
            row(genotype="WT", status="censored", relation="<", value=10.0, key="wt1"),
            row(genotype="WT", status="censored", relation="<", value=100.0, key="wt2"),
        ])
        side = collapse_side_precedence(df).iloc[0]
        self.assertEqual(side["status"], "LT")
        self.assertAlmostEqual(side["pIC50"], 8.0)

    def test_mixed_censored_side_is_conflict_and_skip_delta_nan(self):
        df = pd.DataFrame([
            row(genotype="WT", status="censored", relation=">", value=1000.0, key="wt1"),
            row(genotype="WT", status="censored", relation="<", value=10.0, key="wt2"),
            row(genotype="L858R", p=8.0, key="mut"),
        ])
        sides = collapse_side_precedence(df)
        wt = sides[sides["genotype_label"].eq("WT")].iloc[0]
        self.assertEqual(wt["status"], "CONFLICT")
        pairs = build_delta_pairs(df, CLASS_MAP)
        self.assertEqual(pairs.loc[0, "delta_kind"], "SKIP")
        self.assertTrue(math.isnan(pairs.loc[0, "delta"]))

    def test_pair_kind_upper_bound_wt_lt_mut_exact(self):
        df = pd.DataFrame([
            row(genotype="WT", status="censored", relation="<", value=10.0, key="wt"),
            row(genotype="L858R", p=7.0, key="mut"),
        ])
        pairs = build_delta_pairs(df, CLASS_MAP)
        self.assertEqual(pairs.loc[0, "delta_kind"], "UPPER_BOUND_ON_SELECTIVITY")
        self.assertTrue(pairs.loc[0, "usable_bound"])

    def test_pair_kind_upper_bound_wt_exact_mut_gt(self):
        df = pd.DataFrame([
            row(genotype="WT", p=7.0, key="wt"),
            row(genotype="L858R", status="censored", relation=">", value=1000.0, key="mut"),
        ])
        pairs = build_delta_pairs(df, CLASS_MAP)
        self.assertEqual(pairs.loc[0, "delta_kind"], "UPPER_BOUND_ON_SELECTIVITY")

    def test_usable_exact_and_multi_assay(self):
        df = pd.DataFrame([
            row(genotype="WT", p=7.0, key="wt1", assay_id="A1"),
            row(genotype="WT", p=7.2, key="wt2", assay_id="A2"),
            row(genotype="L858R", p=8.0, key="mut", assay_id="A3"),
        ])
        pairs = build_delta_pairs(df, CLASS_MAP)
        self.assertEqual(pairs.loc[0, "delta_kind"], "EXACT")
        self.assertTrue(pairs.loc[0, "usable_exact"])
        self.assertFalse(pairs.loc[0, "usable_bound"])
        self.assertEqual(pairs.loc[0, "n_assay_ids_wt"], 2)
        self.assertTrue(pairs.loc[0, "multi_assay"])


if __name__ == "__main__":
    unittest.main()
