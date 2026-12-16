"""Central settings: paths, feature sizes, class order, and expected row counts checked by data.py."""
from pathlib import Path
MORGAN_RADIUS = 2
MORGAN_BITS = 2048
PHYSCHEM_COLS = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
                 "NumRotatableBonds", "FractionCSP3"]
CLIP_Z = 4.0   # standardized values are capped at +/- this many standard deviations

# This file is models/config.py, so parents[0]=models, [1]=h3_selectivity, [2]=repo root.
ROOT = Path(__file__).resolve().parents[2]
FLAGGED_3R_DOC = "CHEMBL6127025"
OUT_DIR = ROOT / "h3_selectivity/outputs/models"   # new folder; v2 and the split file stay untouched
PAIRS_V2_PATH = ROOT / "h3_selectivity/outputs/delta_pic50_pairs_v2.csv"
SPLIT_PATH = ROOT / "h1_real_data/split_assignments.csv"
SNAPSHOT_PATH = ROOT / "h3_selectivity/data_checks/outputs/test_documents_snapshot.csv"
# The folder name really contains a space; keep it in this one constant only.
MEASUREMENTS_PATH = ROOT / "modeling_prep_mtl_20261108_204359 2/measurements_genotype_named.csv"

# sha256 = a fingerprint of the file's bytes; if one byte changes, the hash changes.
EXPECTED_SHA256 = {
    "pairs_v2": "01fe9265c24fdb2b75c560665a23b63431fdbcf0ebca2cdf6ac5a66d28afd90b",
    "split": "4c0b7a40b10c21bab4d623221b219dbc53bbe94f0b0008ce95af5a40a8f9e66b",
    "snapshot": "b3b62c75eaa4fc69a3f464a9d191ef8ed9029badbf9943929c7b857d88ffd979",
}

KEY_COLS = ["resolved_compound_id", "mutant_genotype", "document_key"]  # one row per pair
CLASS_ORDER = ["Classical-Like", "T790M-like-3S", "T790M-like-3R", "PACC"]
H1_CLASS_ORDER = CLASS_ORDER + ["WT"]
H1_KEY_COLS = ["resolved_compound_id", "genotype_label", "document_key"]
H1_FORMATS = ["biochemical", "cellular", "unknown_or_mixed"]
EXACT = "EXACT"
SKIP = "SKIP"
BOUND_KINDS = ["LOWER_BOUND_ON_SELECTIVITY", "UPPER_BOUND_ON_SELECTIVITY"]
ASSAY_FORMATS = ["both_biochemical", "both_cellular", "mismatch", "unknown_or_mixed"]

# Numbers taken from the audits; data.py asserts them so silent changes are caught.
EXPECTED = {
    "n_pairs_v2": 2342,
    "n_nonskip": 2179,
    "n_exact": 1656,
    "n_compounds": 1272,
    "exact_by_split": {"train": 1167, "val": 264, "test": 225},
    "exact_by_class": {"T790M-like-3S": 954, "Classical-Like": 388,
                       "T790M-like-3R": 298, "PACC": 16},
    "mismatch_by_split": {"train": 2, "val": 37, "test": 34},
    "test_mismatch_by_direction": {"cellular_mut": 15, "biochemical_mut": 19},
    "test_matched": 171,
}

EXPECTED_H1 = {
    "n_eligible": 9883,
    "n_keys": 8817,
    "rows_after_class_filter": {"train": 6670, "val": 1002, "test": 959},
    "rows_by_class_split": {
        "Classical-Like": {"train": 1011, "val": 109, "test": 132},
        "T790M-like-3S": {"train": 2627, "val": 387, "test": 330},
        "T790M-like-3R": {"train": 1259, "val": 115, "test": 182},
        "PACC": {"train": 630, "val": 13, "test": 0},
        "WT": {"train": 1143, "val": 378, "test": 315},
    },
}
SEED = 0
