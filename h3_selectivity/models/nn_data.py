"""Turns H3 pair tables into model tensors (molecule features, class and assay ids)."""
import torch

from . import config as cfg, features

CLASS_IDX = {c: i for i, c in enumerate(cfg.CLASS_ORDER)}
ASSAY_IDX = {a: i for i, a in enumerate(cfg.ASSAY_FORMATS)}
H1_CLASS_IDX = {c: i for i, c in enumerate(cfg.H1_CLASS_ORDER)}
H1_ASSAY_IDX = {a: i for i, a in enumerate(cfg.H1_FORMATS)}


def mol_tensors(feats, scaler):
    # One row per UNIQUE molecule (1,246), not per pair. Scalars are standardized with
    # the training-only scaler and clipped, exactly as in features.py.
    return (torch.from_numpy(feats.bits),
            torch.from_numpy(features.apply_scaler(feats.phys_raw, scaler)))


def _ids(series, mapping, what):
    out = series.map(mapping)
    assert out.notna().all(), f"unmapped {what}"        # a silent NaN here would corrupt training
    return torch.tensor(out.to_numpy(dtype="int64"), dtype=torch.long)


def split_tensors(df, feats, geno_map, group_map=None):
    # One entry per pair. "mol" indexes into the molecule store, so 2 pairs on the same
    # molecule point at the same row. Pass group_map only for Step 2 arms.
    out = {
        "mol": torch.tensor([feats.index[k] for k in df["ik14"]], dtype=torch.long),
        "cls": _ids(df["class"], CLASS_IDX, "class"),
        "geno": _ids(df["mutant_genotype"], geno_map, "genotype"),
        "assay": _ids(df["assay_format"], ASSAY_IDX, "assay format"),
        "y": torch.tensor(df["delta"].to_numpy(dtype="float32")),
    }
    if group_map is not None:
        out["group"] = _ids(df["mutant_genotype"], group_map, "group")
    return out


def _h1_assay_label(series):
    return series.where(series.isin(cfg.H1_FORMATS), "unknown_or_mixed")


def h1_split_tensors(df, feats, geno_map):
    # Single-potency H1 rows: one target pIC50 per compound/genotype/document key.
    return {
        "mol": torch.tensor([feats.index[k] for k in df["ik14"]], dtype=torch.long),
        "cls": _ids(df["class"], H1_CLASS_IDX, "H1 class"),
        "geno": _ids(df["genotype_label"], geno_map, "H1 genotype"),
        "assay": _ids(_h1_assay_label(df["assay_format"]), H1_ASSAY_IDX, "H1 assay format"),
        "y": torch.tensor(df["pIC50"].to_numpy(dtype="float32")),
    }


def h3_pair_tensors_for_h1(df, feats, geno_map):
    # H3 exact delta rows scored by the H1 single-potency model in Siamese mode.
    wt_geno = geno_map["WT"]
    return {
        "mol": torch.tensor([feats.index[k] for k in df["ik14"]], dtype=torch.long),
        "mut_cls": _ids(df["class"], H1_CLASS_IDX, "H3 mutant class"),
        "mut_geno": _ids(df["mutant_genotype"], geno_map, "H3 mutant genotype"),
        "mut_assay": _ids(_h1_assay_label(df["assay_format_mut"]), H1_ASSAY_IDX, "H3 mutant assay format"),
        "wt_cls": torch.full((len(df),), H1_CLASS_IDX["WT"], dtype=torch.long),
        "wt_geno": torch.full((len(df),), wt_geno, dtype=torch.long),
        "wt_assay": _ids(_h1_assay_label(df["assay_format_wt"]), H1_ASSAY_IDX, "H3 WT assay format"),
        "y": torch.tensor(df["delta"].to_numpy(dtype="float32")),
    }
