"""Molecule features: standardized SMILES, 2,048-bit Morgan fingerprints and 7 RDKit descriptors, with train-only scaling."""
import json
from dataclasses import dataclass

import numpy as np
from rdkit import RDLogger
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from . import config as cfg

RDLogger.DisableLog("rdApp.*")   # silence RDKit warnings; failures are caught by asserts below
_CHOOSER = rdMolStandardize.LargestFragmentChooser()   # keeps the biggest piece (drops salts)
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=cfg.MORGAN_RADIUS,
                                                 fpSize=cfg.MORGAN_BITS)


def standardize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"RDKit could not parse: {smiles}"
    return _CHOOSER.choose(mol)   # no-op for single-fragment molecules, as in your data


def morgan_bits(mol):
    # Chirality is off by default, so stereoisomers share bits, as decided for this project.
    return _GEN.GetFingerprintAsNumPy(mol).astype(np.float32)


def physchem(mol):
    # Order must match cfg.PHYSCHEM_COLS.
    return np.array([
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),               # Crippen logP: how fat-soluble the molecule is
        rdMolDescriptors.CalcTPSA(mol),
        Lipinski.NumHDonors(mol),
        Lipinski.NumHAcceptors(mol),
        rdMolDescriptors.CalcNumRotatableBonds(mol),
        rdMolDescriptors.CalcFractionCSP3(mol),  # fraction of carbons that are sp3 ("3D-ness")
    ], dtype=np.float32)


@dataclass
class Features:
    ids: list            # one connectivity block (ik14) per row
    index: dict          # ik14 -> row number
    bits: np.ndarray     # (N, 2048) Morgan bits
    phys_raw: np.ndarray # (N, 7) unscaled descriptors


def featurize(compounds):
    # compounds = d.compounds from data.load(). Sorting before drop_duplicates makes the
    # SMILES chosen for each ik14 deterministic (the alphabetically smallest).
    uniq = compounds.sort_values(["ik14", "smiles"]).drop_duplicates("ik14")
    ids, bits, phys = [], [], []
    for ik, smi in zip(uniq["ik14"], uniq["smiles"]):
        mol = standardize(smi)
        ids.append(ik)
        bits.append(morgan_bits(mol))
        phys.append(physchem(mol))
    feats = Features(ids, {k: i for i, k in enumerate(ids)}, np.stack(bits), np.stack(phys))
    assert np.isfinite(feats.phys_raw).all(), "non-finite descriptor"
    return feats


def fit_scaler(feats, train_ik14):
    # Statistics come from UNIQUE training compounds only, so repeated compounds don't
    # count twice and val/test molecules cannot influence the mean or std.
    rows = [feats.index[k] for k in sorted(set(train_ik14))]
    X = feats.phys_raw[rows]
    std = X.std(axis=0)
    return {"cols": cfg.PHYSCHEM_COLS, "mean": X.mean(axis=0),
            "std": np.where(std > 0, std, 1.0),   # guard against a constant column
            "clip": cfg.CLIP_Z, "n_train_compounds": len(rows)}


def apply_scaler(phys_raw, scaler):
    z = (phys_raw - scaler["mean"]) / scaler["std"]
    return np.clip(z, -scaler["clip"], scaler["clip"]).astype(np.float32)


def save_scaler(scaler, path):
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in scaler.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))


def matrices(feats, ik14s, scaler):
    rows = [feats.index[k] for k in ik14s]   # KeyError if a compound is missing: good
    return feats.bits[rows], apply_scaler(feats.phys_raw[rows], scaler)


def build(d):
    # d = data.load(). Scaler is fitted on compounds in train EXACT pairs; Step 4 reuses it.
    feats = featurize(d.compounds)
    ex = d.exact
    scaler = fit_scaler(feats, ex.loc[ex["split"] == "train", "ik14"])
    return feats, scaler


def build_h1(h1_train_df, all_compounds_df):
    # all_compounds_df should be the union of compounds needed by H1_train, H3_val, and H3_test.
    # Scaling is still fitted only on H1 training molecules.
    feats = featurize(all_compounds_df)
    scaler = fit_scaler(feats, h1_train_df["ik14"])
    return feats, scaler
