"""
Sanity-check predict_delta: trains ONE seed of the condition-A embed-MLP
(real class gate + per-genotype delta) on H1's own split, then scores it
against Srish's uploaded h3_val/test_unpivoted_exact.csv pairs (role=mutant
vs role=wt, matched by resolved_compound_id + document_key), predicting
delta-pIC50 = y_mut - y_wt and comparing to the actual delta.

This is a feasibility/sanity check only, not a validated benchmark:
  - The model was never trained on a delta objective (same as Srish's), so
    this only tests whether the *inferred* mutant-minus-WT gap is plausible.
  - Coverage is limited to H3 pairs whose BOTH molecules already appear
    somewhere in H1's own fingerprint table (matched by inchikey's first 14
    characters, "ik14") -- we have no rdkit here to compute fresh Morgan
    bits for molecules H1 never saw, so uncovered pairs are skipped and
    reported as such, not silently dropped.
  - This doesn't speak to the earlier H1/H3 train-train overlap question at
    all -- it's just "can the architecture produce a sane delta," using
    whatever split each molecule happened to land in.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from class_map_rulebased import CLASS_MAP, CLASS_BUCKETS
from train_h1_comparison import load_data
from train_h1_embed_mlp import one_hot_assay_format, gate_indices, one_hot, geno_indices, \
    train_one_seed, DEFAULT_SPLIT_FILE
from train_h1_within_doc import demean_within_document

HERE = Path(__file__).resolve().parent
ASSAY_CATEGORIES = ["biochemical", "cellular", "unknown"]
H3_FILES = {
    "val": "/mnt/user-data/uploads/98b613e4-h3_val_unpivoted_exact.csv",
    "test": "/mnt/user-data/uploads/b079b397-h3_test_unpivoted_exact.csv",
}


def fit_condition_a_model():
    X, y, genotype, split, mkey = load_data(split_file=DEFAULT_SPLIT_FILE)
    d = np.load(HERE / "mgn_eligible_fingerprints.npz", allow_pickle=True)
    doc = d["document_key"]
    assay_oh = one_hot_assay_format(d["assay_format"])
    geno_idx, n_geno = geno_indices(genotype)
    geno_oh = one_hot(geno_idx, n_geno)
    uniq_genotypes = sorted(np.unique(genotype).tolist())
    geno_lookup = {g: i for i, g in enumerate(uniq_genotypes)}

    gate_idx = gate_indices(genotype, CLASS_MAP)
    n_gates = len(CLASS_BUCKETS)
    gate_oh = one_hot(gate_idx, n_gates)

    tr, va, te = split == "train", split == "val", split == "test"
    y_train_demeaned = demean_within_document(y, doc, tr)
    grand_mean = y[tr].mean()
    y_val_centered = y[va] - grand_mean

    print("Fitting one seed of condition A (real class + geno delta) for delta scoring...")
    test_pred, best_val, model, grand_mean = train_one_seed(
        X, y_train_demeaned, y_val_centered, assay_oh, geno_oh, gate_oh,
        n_gates, True, n_geno, tr, va, te, grand_mean, seed=0, return_model=True)
    print(f"  best_val_mse={best_val:.4f}")

    ik14_h1 = np.array([k[:14] for k in d["inchikey"]])
    ik14_to_row = {}
    for i, k in enumerate(ik14_h1):
        ik14_to_row.setdefault(k, i)  # first occurrence is fine, bits are per-molecule

    return model, grand_mean, d["X"], ik14_to_row, geno_lookup, n_geno, n_gates


def load_h3_pairs(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["resolved_compound_id"], row["document_key"])].append(row)
    pairs = []
    for key, grp in groups.items():
        wt_rows = [r for r in grp if r["role"] == "wt"]
        mut_rows = [r for r in grp if r["role"] == "mutant"]
        if not wt_rows or not mut_rows:
            continue
        wt = wt_rows[0]
        for mut in mut_rows:
            pairs.append((mut, wt))
    return pairs


def build_row(row, ik14_to_row, bits_table, geno_lookup, n_geno, n_gates):
    ik14 = row["ik14"]
    if ik14 not in ik14_to_row:
        return None
    bits = bits_table[ik14_to_row[ik14]]
    assay = np.zeros(len(ASSAY_CATEGORIES))
    raw_assay = row["assay_format"]
    # some rows collapse multiple source assays into "biochemical|cellular" -- split credit
    # across whichever of our 3 categories are named, else fall back to "unknown".
    parts = [p for p in raw_assay.split("|") if p in ASSAY_CATEGORIES]
    if parts:
        for p in parts:
            assay[ASSAY_CATEGORIES.index(p)] = 1.0 / len(parts)
    else:
        assay[ASSAY_CATEGORIES.index("unknown")] = 1.0
    geno = np.zeros(n_geno)
    if row["genotype_label"] in geno_lookup:
        geno[geno_lookup[row["genotype_label"]]] = 1.0  # else: all-zero -> falls back to class baseline
    cls = CLASS_MAP.get(row["genotype_label"], "") or "Unclassed"
    gate = np.zeros(n_gates)
    gate[CLASS_BUCKETS.index(cls)] = 1.0
    return bits, assay, geno, gate


def score_file(model, bits_table, ik14_to_row, geno_lookup, n_geno, n_gates, path, tag):
    pairs = load_h3_pairs(path)
    bits_mut, assay_mut, geno_mut, gate_mut = [], [], [], []
    bits_wt, assay_wt, geno_wt, gate_wt = [], [], [], []
    actual_delta = []
    n_skipped = 0
    for mut, wt in pairs:
        rm = build_row(mut, ik14_to_row, bits_table, geno_lookup, n_geno, n_gates)
        rw = build_row(wt, ik14_to_row, bits_table, geno_lookup, n_geno, n_gates)
        if rm is None or rw is None:
            n_skipped += 1
            continue
        bits_mut.append(rm[0]); assay_mut.append(rm[1]); geno_mut.append(rm[2]); gate_mut.append(rm[3])
        bits_wt.append(rw[0]); assay_wt.append(rw[1]); geno_wt.append(rw[2]); gate_wt.append(rw[3])
        actual_delta.append(float(mut["pIC50"]) - float(wt["pIC50"]))

    n_total = len(pairs)
    n_scored = len(actual_delta)
    if n_scored == 0:
        print(f"  [{tag}] 0/{n_total} pairs had both molecules in H1's fingerprint table -- nothing to score.")
        return {"n_total_pairs": n_total, "n_scored": 0}

    pred_delta = model.predict_delta(
        np.array(bits_mut), np.array(assay_mut), np.array(geno_mut), np.array(gate_mut),
        np.array(bits_wt), np.array(assay_wt), np.array(geno_wt), np.array(gate_wt))
    actual_delta = np.array(actual_delta)
    err = pred_delta - actual_delta
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    pearson = float(np.corrcoef(pred_delta, actual_delta)[0, 1]) if np.ptp(pred_delta) > 0 else None

    print(f"  [{tag}] scored {n_scored}/{n_total} pairs ({n_skipped} skipped, molecule not in H1's table)")
    print(f"        delta MSE={mse:.4f} MAE={mae:.4f} Pearson(pred,actual)={pearson}")
    print(f"        actual delta: mean={actual_delta.mean():+.3f} std={actual_delta.std():.3f}  "
          f"pred delta: mean={pred_delta.mean():+.3f} std={pred_delta.std():.3f}")
    return {"n_total_pairs": n_total, "n_scored": n_scored, "n_skipped_no_molecule": n_skipped,
            "mse": mse, "mae": mae, "pearson": pearson,
            "actual_mean": float(actual_delta.mean()), "actual_std": float(actual_delta.std()),
            "pred_mean": float(pred_delta.mean()), "pred_std": float(pred_delta.std())}


def main():
    model, grand_mean, bits_table, ik14_to_row, geno_lookup, n_geno, n_gates = fit_condition_a_model()
    print(f"\nH1 fingerprint table covers {len(ik14_to_row)} unique ik14 molecules.\n")

    results = {}
    for tag, path in H3_FILES.items():
        results[tag] = score_file(model, bits_table, ik14_to_row, geno_lookup, n_geno, n_gates, path, tag)

    with open(HERE / "h3_predict_delta_sanity_check.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWritten to {HERE / 'h3_predict_delta_sanity_check.json'}")


if __name__ == "__main__":
    main()
