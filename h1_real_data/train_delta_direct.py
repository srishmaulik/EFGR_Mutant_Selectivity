"""
Trains selectivity (delta-pIC50 = mutant - WT) DIRECTLY, by fine-tuning the
already-trained condition-A H1 model (real class + geno delta, tuned
hyperparams) on paired mutant/WT examples from delta_pic50_pairs_v2.csv,
instead of inferring the delta from a model trained only on absolute
potency (the predict_delta sanity check from before).

Scope/limitations, stated plainly:
  - Only "usable_exact" pairs are used (both sides have a clean "=" pIC50).
    Censored ("<"/">") pairs are skipped -- training on those needs an
    inequality-aware loss, not implemented here.
  - Pairs are only usable if BOTH molecules' bits can be found in H1's own
    fingerprint table via measurement_key -- same rdkit limitation as
    before, so brand-new molecules H1 never saw can't be scored.
  - Val/test document assignment reuses Srish's own h3_val/test_unpivoted
    files (so this is NOT re-litigating the H1/H3 overlap question that was
    deliberately set aside) -- train pairs are whatever's left over.
"""
import csv
import json
from pathlib import Path

import numpy as np

from class_map_rulebased import CLASS_MAP, CLASS_BUCKETS
from train_h1_comparison import load_data
from train_h1_embed_mlp import one_hot_assay_format, gate_indices, one_hot, geno_indices, \
    train_one_seed, DEFAULT_SPLIT_FILE
from train_h1_within_doc import demean_within_document
from nn_models_np import forward_delta, fine_tune_on_deltas

HERE = Path(__file__).resolve().parent
ASSAY_CATEGORIES = ["biochemical", "cellular", "unknown"]
PAIRS_CSV = str(HERE.parent / "h3_selectivity/outputs/delta_pic50_pairs_v2.csv")
H3_FILES = {
    "val": str(HERE.parent / "h3_selectivity/outputs/models/h1_embeddings/h3_val_unpivoted_exact.csv"),
    "test": str(HERE.parent / "h3_selectivity/outputs/models/h1_embeddings/h3_test_unpivoted_exact.csv"),
}


def fit_pretrained_condition_a():
    results = json.load(open(HERE / "h1_embed_mlp_results.json"))
    hp = results["hyperparameter_search"]["winning_hparams"]
    hp = dict(hp)
    hp["enc_widths"] = tuple(hp["enc_widths"])
    hp["hidden_dims"] = tuple(hp["hidden_dims"])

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

    print("Fitting pretrained condition-A model (tuned hyperparams) to warm-start from...")
    test_pred, best_val, model, grand_mean = train_one_seed(
        X, y_train_demeaned, y_val_centered, assay_oh, geno_oh, gate_oh,
        n_gates, True, n_geno, tr, va, te, grand_mean, seed=0, hparams=hp, return_model=True)
    print(f"  pretrained model best_val_mse={best_val:.4f}")

    mkey_to_row = {}
    for i, k in enumerate(d["measurement_key"]):
        mkey_to_row.setdefault(k, i)
    return model, d["X"], mkey_to_row, geno_lookup, n_geno, n_gates


def first_key(s):
    return s.split(";")[0].strip()


def build_assay_onehot(raw):
    assay = np.zeros(len(ASSAY_CATEGORIES))
    parts = [p for p in raw.split("|") if p in ASSAY_CATEGORIES]
    if parts:
        for p in parts:
            assay[ASSAY_CATEGORIES.index(p)] = 1.0 / len(parts)
    else:
        assay[ASSAY_CATEGORIES.index("unknown")] = 1.0
    return assay


def load_pairs(mkey_to_row, bits_table, geno_lookup, n_geno, n_gates):
    val_docs, test_docs = set(), set()
    for tag, docset in [("val", val_docs), ("test", test_docs)]:
        with open(H3_FILES[tag], newline="") as f:
            for row in csv.DictReader(f):
                docset.add(row["document_key"])

    rows = {"train": [], "val": [], "test": []}
    n_skipped_censored, n_skipped_no_molecule = 0, 0
    with open(PAIRS_CSV, newline="") as f:
        for row in csv.DictReader(f):
            if row["usable_exact"] != "True":
                n_skipped_censored += 1
                continue
            mk_mut, mk_wt = first_key(row["measurement_keys_mut"]), first_key(row["measurement_keys_wt"])
            if mk_mut not in mkey_to_row or mk_wt not in mkey_to_row:
                n_skipped_no_molecule += 1
                continue
            tag = "val" if row["document_key"] in val_docs else ("test" if row["document_key"] in test_docs else "train")

            bits_mut = bits_table[mkey_to_row[mk_mut]]
            bits_wt = bits_table[mkey_to_row[mk_wt]]
            assay_mut = build_assay_onehot(row["assay_format_mut"])
            assay_wt = build_assay_onehot(row["assay_format_wt"])
            geno_mut = np.zeros(n_geno)
            if row["mutant_genotype"] in geno_lookup:
                geno_mut[geno_lookup[row["mutant_genotype"]]] = 1.0
            geno_wt = np.zeros(n_geno)
            if "WT" in geno_lookup:
                geno_wt[geno_lookup["WT"]] = 1.0
            gate_mut = np.zeros(n_gates)
            cls = CLASS_MAP.get(row["mutant_genotype"], "") or "Unclassed"
            gate_mut[CLASS_BUCKETS.index(cls)] = 1.0
            gate_wt = np.zeros(n_gates)
            gate_wt[CLASS_BUCKETS.index("WT")] = 1.0
            delta_actual = float(row["pIC50_mut"]) - float(row["pIC50_wt"])

            rows[tag].append(dict(bits_mut=bits_mut, assay_mut=assay_mut, geno_mut=geno_mut, gate_mut=gate_mut,
                                   bits_wt=bits_wt, assay_wt=assay_wt, geno_wt=geno_wt, gate_wt=gate_wt,
                                   delta=delta_actual))

    print(f"Pairs: skipped {n_skipped_censored} censored, {n_skipped_no_molecule} with a molecule not in H1's table")
    out = {}
    for tag, lst in rows.items():
        if not lst:
            out[tag] = None
            continue
        out[tag] = {k: np.array([r[k] for r in lst]) for k in lst[0]}
        print(f"  {tag}: {len(lst)} pairs")
    return out


def eval_delta(model, pairs, tag):
    dp, _, _ = forward_delta(model, pairs["bits_mut"], pairs["assay_mut"], pairs["geno_mut"], pairs["gate_mut"],
                              pairs["bits_wt"], pairs["assay_wt"], pairs["geno_wt"], pairs["gate_wt"], training=False)
    actual = pairs["delta"]
    err = dp - actual
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    pearson = float(np.corrcoef(dp, actual)[0, 1]) if np.ptp(dp) > 0 else None
    print(f"  [{tag}] n={len(actual)} delta MSE={mse:.4f} MAE={mae:.4f} Pearson={pearson}")
    return {"n": len(actual), "mse": mse, "mae": mae, "pearson": pearson}


def main():
    model, bits_table, mkey_to_row, geno_lookup, n_geno, n_gates = fit_pretrained_condition_a()
    pairs = load_pairs(mkey_to_row, bits_table, geno_lookup, n_geno, n_gates)

    print("\n=== BEFORE fine-tuning (infer-only, same as earlier sanity check) ===")
    before = {tag: eval_delta(model, pairs[tag], f"{tag} (pre-finetune)") for tag in ["val", "test"] if pairs[tag]}

    print("\nFine-tuning on paired deltas directly...")
    model, best_val = fine_tune_on_deltas(model, pairs["train"], pairs["val"], lr=1e-4, epochs=200, patience=20)
    print(f"  fine-tune best val delta MSE={best_val:.4f}")

    print("\n=== AFTER fine-tuning directly on delta ===")
    after = {tag: eval_delta(model, pairs[tag], f"{tag} (post-finetune)") for tag in ["val", "test"] if pairs[tag]}

    results = {
        "n_pairs_train": len(pairs["train"]["delta"]) if pairs["train"] else 0,
        "before_finetune": before,
        "after_finetune": after,
        "note": "before = inference only (model trained on absolute pIC50, delta computed by subtraction); "
                "after = same model fine-tuned directly on paired delta loss. "
                "Only usable_exact pairs used; val/test docs match Srish's own h3_val/test_unpivoted files.",
    }
    with open(HERE / "delta_direct_training_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWritten to {HERE / 'delta_direct_training_results.json'}")


if __name__ == "__main__":
    main()
