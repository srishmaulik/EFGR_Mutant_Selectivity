"""Loads and verifies the H3 selectivity pairs and the frozen split (hash and count checks)."""
import hashlib
from dataclasses import dataclass

import pandas as pd

from . import config as cfg   # relative import: works when run as a package from h3_selectivity/

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
        return h.hexdigest()

def verify_frozen_files():
    paths = {"pairs_v2": cfg.PAIRS_V2_PATH, "split": cfg.SPLIT_PATH,
             "snapshot":cfg.SNAPSHOT_PATH}
    for name, path in paths.items():
        got = sha256_file(path)
        assert got == cfg.EXPECTED_SHA256[name], f"{name} changed on disk: {got}"

def load_pairs():
    # Plain read_csv on purpose: common.py uses keep_default_na=False, which would
    # turn your SKIP NaNs into empty strings.
    df = pd.read_csv(cfg.PAIRS_V2_PATH)
    assert len(df) == cfg.EXPECTED["n_pairs_v2"], len(df)
    # A pair is unique on (compound, genotype, document); v1 broke this for 21 keys.
    assert not df.duplicated(cfg.KEY_COLS).any(), "repeated pair keys"
    return df

def attach_split(df):
    split = pd.read_csv(cfg.SPLIT_PATH)[["document_key", "split"]]
    n_before = len(df)
    # validate="m:1" = many pairs per document, exactly one split row per document.
    # If the split file repeated a document, pandas would raise instead of duplicating rows.
    out = df.merge(split, on="document_key", how="left", validate="m:1")
    assert len(out) == n_before, "merge changed the row count"
    return out


def drop_unusable(df):
    log = [("v2 rows", len(df))]
    df = df[df["delta_kind"] != cfg.SKIP]
    log.append(("after dropping SKIP", len(df)))
    df = df[df["split"].notna()]                 # the 2 unsplit documents (SKIP-only)
    log.append(("after dropping unsplit documents", len(df)))
    df = df[df["class"].isin(cfg.CLASS_ORDER)]   # blank-class genotypes
    log.append(("after dropping blank/unknown class", len(df)))
    assert df["delta"].notna().all(), "NaN delta survived the SKIP filter"
    assert len(df) == cfg.EXPECTED["n_nonskip"], log
    return df.copy(), log   # .copy() avoids pandas "SettingWithCopy" warnings later


_KNOWN = {"biochemical", "cellular"}


def assay_format_category(mut, wt):
    # Any "a|b" string means the pair mixes formats on that side; unknown means no label.
    if "|" in mut or "|" in wt or mut not in _KNOWN or wt not in _KNOWN:
        return "unknown_or_mixed"
    if mut == wt:
        return "both_" + mut          # both_biochemical or both_cellular
    return "mismatch"                 # exactly one biochemical side and one cellular side


def mismatch_direction(mut, wt):
    # Evaluation-only label: which side was cellular in a mismatched pair.
    if assay_format_category(mut, wt) != "mismatch":
        return "none"
    return "cellular_mut" if mut == "cellular" else "biochemical_mut"


def add_assay_columns(df):
    assert df[["assay_format_mut", "assay_format_wt"]].notna().all().all()
    df = df.copy()
    pairs = list(zip(df["assay_format_mut"], df["assay_format_wt"]))
    df["assay_format"] = [assay_format_category(m, w) for m, w in pairs]
    df["mismatch_direction"] = [mismatch_direction(m, w) for m, w in pairs]
    return df


def build_compound_table(compound_ids):
    ids = set(compound_ids)
    meas = pd.read_csv(cfg.MEASUREMENTS_PATH, low_memory=False,
                       usecols=["resolved_compound_id", "smiles_canonical", "inchikey"])
    meas = meas[meas["resolved_compound_id"].isin(ids)]
    meas = meas.dropna(subset=["smiles_canonical", "inchikey"])
    # An InChIKey is a hashed molecule ID; its first 14 characters encode connectivity
    # only, so stereoisomers share them. SMILES is a text string describing the molecule.
    meas = meas.assign(ik14=meas["inchikey"].str[:14])
    grouped = meas.groupby("resolved_compound_id")
    assert (grouped["ik14"].nunique() == 1).all(), "a compound id spans two molecules"
    table = grouped.agg(ik14=("ik14", "first"),
                        smiles=("smiles_canonical", "min")).reset_index()
    # "min" picks the alphabetically smallest SMILES: deterministic for the 2 compounds with two forms.
    assert len(table) == len(ids), "some compounds are missing from the measurements file"
    return table


def check_frozen_counts(df, compounds):
    exp = cfg.EXPECTED
    ex = df[df["delta_kind"] == cfg.EXACT]
    assert len(compounds) == exp["n_compounds"]
    assert len(ex) == exp["n_exact"], len(ex)
    assert ex["split"].value_counts().to_dict() == exp["exact_by_split"]
    assert ex["class"].value_counts().to_dict() == exp["exact_by_class"]
    mm = ex[ex["assay_format"] == "mismatch"]
    assert mm["split"].value_counts().to_dict() == exp["mismatch_by_split"]
    test = ex[ex["split"] == "test"]
    by_dir = test.loc[test["assay_format"] == "mismatch", "mismatch_direction"]
    assert by_dir.value_counts().to_dict() == exp["test_mismatch_by_direction"]
    matched = test["assay_format"].isin(["both_biochemical", "both_cellular"]).sum()
    assert matched == exp["test_matched"], matched


def check_test_snapshot(df):
    # ASSUMPTION: the snapshot's column is named document_key. Check with `head -1 <file>`.
    snap = set(pd.read_csv(cfg.SNAPSHOT_PATH)["document_key"].astype(str))
    test_docs = set(df.loc[df["split"] == "test", "document_key"].astype(str))
    assert test_docs <= snap, "a test document is missing from the locked snapshot"



@dataclass
class PairData:
    pairs: pd.DataFrame        # all non-SKIP rows with split, assay_format, ik14, smiles
    compounds: pd.DataFrame    # all 1,272 pair compounds, for the feature cache
    log: list                  # row counts after each filter

    @property
    def exact(self):
        return self.pairs[self.pairs["delta_kind"] == cfg.EXACT]

    @property
    def bounds(self):          # kept separate for the Step 4 censored-loss ablation
        return self.pairs[self.pairs["delta_kind"].isin(cfg.BOUND_KINDS)]


def add_compound_keys(df, compounds):
    # compounds = the one-row-per-compound table from build_compound_table
    lookup = compounds.set_index("resolved_compound_id")
    out = df.copy()
    # map() looks each pair's compound id up in the table and fills in its values
    out["ik14"] = out["resolved_compound_id"].map(lookup["ik14"])
    out["smiles"] = out["resolved_compound_id"].map(lookup["smiles"])
    assert out["ik14"].notna().all() and out["smiles"].notna().all()
    # "Unseen" = this molecule (by connectivity block) is in no training EXACT pair.
    train_seen = set(out.loc[(out["split"] == "train")
                             & (out["delta_kind"] == cfg.EXACT), "ik14"])
    out["unseen_compound"] = ~out["ik14"].isin(train_seen)
    return out


def load(verify=True):
    if verify:
        verify_frozen_files()
    raw = attach_split(load_pairs())
    compounds = build_compound_table(raw["resolved_compound_id"].unique())
    pairs, log = drop_unusable(raw)
    pairs = add_compound_keys(add_assay_columns(pairs), compounds)
    if verify:
        check_frozen_counts(pairs, compounds)
        check_test_snapshot(pairs)
    return PairData(pairs.reset_index(drop=True), compounds, log)