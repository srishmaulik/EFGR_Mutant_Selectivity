"""Turns H1 potency tables into model tensors (molecule features, group ids, assay ids)."""
import numpy as np
import torch

from . import config as cfg, groupings


H1_CLASS_IDX = {c: i for i, c in enumerate(cfg.H1_CLASS_ORDER)}
H1_ASSAY_IDX = {a: i for i, a in enumerate(cfg.H1_FORMATS)}


def _ids(series, mapping, what):
    out = series.map(mapping)
    assert out.notna().all(), f"unmapped {what}"
    return torch.tensor(out.to_numpy(dtype="int64"), dtype=torch.long)


def build_paper_map(train_df):
    docs = sorted(set(train_df["document_key"].astype(str)))
    return {doc: i + 1 for i, doc in enumerate(docs)}


def _paper_ids(series, paper_map):
    vals = series.astype(str).map(paper_map).fillna(0)
    assert vals.notna().all(), "unmapped paper id"
    return torch.tensor(vals.to_numpy(dtype="int64"), dtype=torch.long)


def _token_matrix(series, token_map):
    rows = [groupings.genotype_token_vector(g, token_map) for g in series.astype(str)]
    if not rows:
        return torch.zeros((0, len(token_map)), dtype=torch.float32)
    return torch.tensor(np.stack(rows), dtype=torch.float32)


def split_tensors_h1(df, feats, group_map, geno_map, token_map, paper_map):
    out = {
        "mol": torch.tensor([feats.index[k] for k in df["ik14"]], dtype=torch.long),
        "gate": _ids(df["genotype_label"], group_map, "H1 gate"),
        "geno": _ids(df["genotype_label"], geno_map, "H1 genotype"),
        "tokens": _token_matrix(df["genotype_label"], token_map),
        "assay": _ids(df["assay_format"], H1_ASSAY_IDX, "H1 assay"),
        "paper": _paper_ids(df["document_key"], paper_map),
        "y": torch.tensor(df["pIC50"].to_numpy(dtype="float32")),
    }
    return out


def mol_tensors(feats, scaler):
    from . import nn_data

    return nn_data.mol_tensors(feats, scaler)
