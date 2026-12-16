"""Builds the H1 potency table: eligible measurements, replicate collapsing, class filtering and H3 overlap filtering."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from h3_selectivity.data_checks import common

from . import config as cfg, data as h3_data


_KNOWN_FORMATS = {"biochemical", "cellular"}


def _join_unique(values):
    vals = sorted({str(v).strip() for v in values if pd.notna(v) and str(v).strip()})
    return "|".join(vals)


def load_eligible():
    data, split, cmap, pairs = common.load_all()
    rows = common.add_class(common.eligible_ic50(data), cmap)
    assert len(rows) == cfg.EXPECTED_H1["n_eligible"], len(rows)
    assert rows["relation"].eq("=").all(), "H1 eligible IC50 includes non-exact relations"
    out = rows.merge(split[["document_key", "split"]], on="document_key", how="left", validate="m:1")
    return out


def _format_label(values):
    vals = [str(v).strip() for v in values if pd.notna(v) and str(v).strip()]
    unique = set(vals)
    if len(unique) == 1 and next(iter(unique)) in _KNOWN_FORMATS:
        return next(iter(unique))
    return "unknown_or_mixed"


def _constant(values, name):
    vals = {v for v in values if pd.notna(v)}
    assert len(vals) <= 1, f"{name} is not constant within an H1 key: {vals}"
    return next(iter(vals)) if vals else ""


def collapse_replicates(rows):
    grouped = rows.groupby(cfg.H1_KEY_COLS, dropna=False)
    out = grouped.agg(
        pIC50=("pIC50", "median"),
        pIC50_min=("pIC50", "min"),
        pIC50_max=("pIC50", "max"),
        n_rep=("pIC50", "size"),
        class_=("class", lambda s: _constant(s, "class")),
        split=("split", lambda s: _constant(s, "split")),
        assay_format=("assay_format", _format_label),
        relation=("relation", _join_unique),
        units_raw=("units_raw", _join_unique),
        measurement_keys=("measurement_key", _join_unique),
        task_keys=("task_key", _join_unique),
    ).reset_index()
    out = out.rename(columns={"class_": "class"})
    out["spread"] = out["pIC50_max"] - out["pIC50_min"]
    return out


def keep_classified(rows):
    out = rows[rows["split"].notna() & rows["class"].isin(cfg.H1_CLASS_ORDER)].copy()
    return out.reset_index(drop=True)


def add_compound_keys(rows, compounds):
    lookup = compounds.set_index("resolved_compound_id")
    out = rows.copy()
    out["ik14"] = out["resolved_compound_id"].map(lookup["ik14"])
    out["smiles"] = out["resolved_compound_id"].map(lookup["smiles"])
    assert out["ik14"].notna().all() and out["smiles"].notna().all()
    train_ik14 = set(out.loc[out["split"].eq("train"), "ik14"])
    out["unseen_compound"] = ~out["ik14"].isin(train_ik14)
    return out


def check_counts(rows, compounds, eligible_rows=None, collapsed_rows=None):
    exp = cfg.EXPECTED_H1
    if eligible_rows is not None:
        assert len(eligible_rows) == exp["n_eligible"], len(eligible_rows)
    if collapsed_rows is not None:
        assert len(collapsed_rows) == exp["n_keys"], len(collapsed_rows)
    assert rows["split"].value_counts().to_dict() == exp["rows_after_class_filter"]
    got = rows.groupby(["class", "split"]).size().unstack(fill_value=0)
    got = got.reindex(index=cfg.H1_CLASS_ORDER, columns=["train", "val", "test"], fill_value=0)
    assert got.to_dict("index") == exp["rows_by_class_split"], got.to_dict("index")
    assert len(compounds) == rows["resolved_compound_id"].nunique(), "compound table mismatch"


@dataclass
class H1Data:
    rows: pd.DataFrame
    compounds: pd.DataFrame
    log: list


def build_h1(h1):
    from . import features

    feats = features.featurize(h1.compounds)
    scaler = features.fit_scaler(feats, h1.rows.loc[h1.rows["split"].eq("train"), "ik14"])
    return feats, scaler


def filter_h3_by_max_ik14_overlap(h3_df, h1_train_ik14, max_overlap=0.20, seed=0):
    h1_train_ik14 = {str(x) for x in h1_train_ik14 if pd.notna(x)}
    out = h3_df.copy()
    out["ik14"] = out["ik14"].astype(str)
    out["h1_train_ik14_overlap"] = out["ik14"].isin(h1_train_ik14)

    unseen = sorted(set(out.loc[~out["h1_train_ik14_overlap"], "ik14"]))
    seen = sorted(set(out.loc[out["h1_train_ik14_overlap"], "ik14"]))
    seen_counts = out.loc[out["h1_train_ik14_overlap"], "ik14"].value_counts().to_dict()
    rng = np.random.default_rng(seed)
    seen_order = pd.DataFrame({"ik14": seen})
    seen_order["row_count"] = seen_order["ik14"].map(seen_counts).astype(int)
    seen_order["tie_breaker"] = rng.random(len(seen_order))
    shuffled_seen = seen_order.sort_values(["row_count", "tie_breaker"])["ik14"].astype(str).tolist()

    kept_seen, kept_seen_rows = [], 0
    unseen_rows = int((~out["h1_train_ik14_overlap"]).sum())
    for ik14 in shuffled_seen:
        next_seen = len(kept_seen) + 1
        next_all = len(unseen) + next_seen
        next_seen_rows = kept_seen_rows + int(seen_counts[ik14])
        next_all_rows = unseen_rows + next_seen_rows
        unique_ratio = next_seen / max(1, next_all)
        row_ratio = next_seen_rows / max(1, next_all_rows)
        if unique_ratio <= max_overlap and row_ratio <= max_overlap:
            kept_seen.append(ik14)
            kept_seen_rows = next_seen_rows

    kept_ik14 = set(unseen) | set(kept_seen)
    kept = out[out["ik14"].isin(kept_ik14)].copy().reset_index(drop=True)
    kept_unique = set(kept["ik14"])
    kept_seen_set = kept_unique & h1_train_ik14
    unique_overlap_ratio = len(kept_seen_set) / max(1, len(kept_unique))
    row_overlap_ratio = float(kept["h1_train_ik14_overlap"].mean()) if len(kept) else 0.0
    assert unique_overlap_ratio <= max_overlap, unique_overlap_ratio
    assert row_overlap_ratio <= max_overlap, row_overlap_ratio

    audit = {
        "max_overlap": float(max_overlap),
        "seed": int(seed),
        "original_rows": int(len(out)),
        "original_unique_ik14": int(out["ik14"].nunique()),
        "original_seen_unique_ik14": int(len(seen)),
        "original_unseen_unique_ik14": int(len(unseen)),
        "original_seen_rows": int(out["h1_train_ik14_overlap"].sum()),
        "kept_rows": int(len(kept)),
        "kept_unique_ik14": int(len(kept_unique)),
        "kept_seen_unique_ik14": int(len(kept_seen_set)),
        "kept_unseen_unique_ik14": int(len(kept_unique - h1_train_ik14)),
        "kept_seen_rows": int(kept["h1_train_ik14_overlap"].sum()),
        "unique_overlap_ratio": float(unique_overlap_ratio),
        "row_overlap_ratio": float(row_overlap_ratio),
        "kept_seen_ik14": sorted(kept_seen_set),
        "kept_unseen_ik14": sorted(kept_unique - h1_train_ik14),
        "dropped_seen_ik14": sorted(set(seen) - kept_seen_set),
    }
    return kept, audit


_STATUS_TO_RELATION = {"EXACT": "=", "GT": ">", "LT": "<"}


def unpivot_h3_pairs_to_single_rows(h3_pairs):
    rows = []
    base_cols = ["resolved_compound_id", "document_key", "class", "split", "ik14", "smiles"]
    optional_cols = ["delta_kind", "assay_format", "mismatch_direction", "unseen_compound"]
    for role, genotype_col, p_col, status_col, assay_col, n_col, key_col, assay_id_col in [
        ("mutant", "mutant_genotype", "pIC50_mut", "status_mut", "assay_format_mut",
         "n_side_rows_mut", "measurement_keys_mut", "assay_chembl_ids_mut"),
        ("wt", None, "pIC50_wt", "status_wt", "assay_format_wt",
         "n_side_rows_wt", "measurement_keys_wt", "assay_chembl_ids_wt"),
    ]:
        side = h3_pairs.copy()
        side["role"] = role
        side["genotype_label"] = side[genotype_col] if genotype_col else "WT"
        side["class"] = side["class"] if role == "mutant" else "WT"
        side["pIC50"] = side[p_col]
        side["status"] = side[status_col]
        side["relation"] = side["status"].map(_STATUS_TO_RELATION).fillna(side["status"].astype(str))
        side["assay_format"] = side[assay_col]
        side["n_side_rows"] = side[n_col] if n_col in side else 0
        side["measurement_keys"] = side[key_col] if key_col in side else ""
        side["assay_chembl_ids"] = side[assay_id_col] if assay_id_col in side else ""
        side["pair_key"] = (side["resolved_compound_id"].astype(str) + "|"
                            + side["document_key"].astype(str) + "|"
                            + side["mutant_genotype"].astype(str) + "|"
                            + side["class"].astype(str))
        keep_cols = base_cols + [c for c in optional_cols if c in side] + [
            "pair_key", "role", "genotype_label", "pIC50", "status", "relation", "assay_format",
            "n_side_rows", "measurement_keys", "assay_chembl_ids",
        ]
        rows.append(side[keep_cols])
    return pd.concat(rows, ignore_index=True)


def exact_h3_single_rows(single_rows):
    out = single_rows[single_rows["relation"].eq("=") & single_rows["pIC50"].notna()].copy()
    return out.reset_index(drop=True)


def build_h3_unpivoted_eval_splits(h1, h3_pairs=None, max_overlap=0.15, seed=0):
    if h3_pairs is None:
        h3_pairs = h3_data.load().pairs
    single = unpivot_h3_pairs_to_single_rows(h3_pairs)
    exact = exact_h3_single_rows(single)

    h1_train = h1.rows[h1.rows["split"].eq("train")]
    h1_train_docs = set(h1_train["document_key"].astype(str))
    h1_train_ik14 = set(h1_train["ik14"].astype(str))
    eval_exact = exact[exact["split"].isin(["val", "test"])].copy()
    eval_exact = eval_exact[~eval_exact["document_key"].astype(str).isin(h1_train_docs)].reset_index(drop=True)
    capped_parts, split_cap_audits = [], {}
    for split in ["val", "test"]:
        part = eval_exact[eval_exact["split"].eq(split)].reset_index(drop=True)
        capped_part, split_audit = filter_h3_by_max_ik14_overlap(part, h1_train_ik14,
                                                                  max_overlap=max_overlap, seed=seed)
        capped_parts.append(capped_part)
        split_cap_audits[split] = split_audit
    capped = pd.concat(capped_parts, ignore_index=True)
    val_ik14 = set(capped.loc[capped["split"].eq("val"), "ik14"].astype(str))
    test_ik14 = set(capped.loc[capped["split"].eq("test"), "ik14"].astype(str))
    split_overlap = sorted(val_ik14 & test_ik14)
    rng = np.random.default_rng(seed)
    drop_mask = pd.Series(False, index=capped.index)
    split_overlap_decisions = []
    for ik14 in split_overlap:
        val_rows = capped["split"].eq("val") & capped["ik14"].astype(str).eq(ik14)
        test_rows = capped["split"].eq("test") & capped["ik14"].astype(str).eq(ik14)
        if val_rows.sum() > test_rows.sum():
            drop_split = "test"
        elif test_rows.sum() > val_rows.sum():
            drop_split = "val"
        else:
            drop_split = "test" if rng.random() < 0.5 else "val"
        drop_mask |= capped["split"].eq(drop_split) & capped["ik14"].astype(str).eq(ik14)
        split_overlap_decisions.append({"ik14": ik14, "dropped_split": drop_split,
                                        "val_rows": int(val_rows.sum()),
                                        "test_rows": int(test_rows.sum())})
    capped = capped.loc[~drop_mask].reset_index(drop=True)
    doc_overlap = len(set(capped["document_key"].astype(str)) & h1_train_docs)
    assert doc_overlap == 0, doc_overlap
    assert not (set(capped.loc[capped["split"].eq("val"), "ik14"].astype(str))
                & set(capped.loc[capped["split"].eq("test"), "ik14"].astype(str)))

    kept_unique = set(capped["ik14"].astype(str))
    kept_seen = kept_unique & h1_train_ik14
    unique_overlap_ratio = len(kept_seen) / max(1, len(kept_unique))
    row_overlap_ratio = float(capped["h1_train_ik14_overlap"].mean()) if len(capped) else 0.0
    assert unique_overlap_ratio <= max_overlap, unique_overlap_ratio
    assert row_overlap_ratio <= max_overlap, row_overlap_ratio

    by_split = {}
    for split in ["val", "test"]:
        part = capped[capped["split"].eq(split)]
        by_split[split] = {
            "rows": int(len(part)),
            "unique_ik14": int(part["ik14"].nunique()),
            "seen_unique_ik14": int(len(set(part["ik14"].astype(str)) & h1_train_ik14)),
            "seen_rows": int(part["ik14"].astype(str).isin(h1_train_ik14).sum()),
        }
    audit = {
        "max_overlap": float(max_overlap),
        "seed": int(seed),
        "raw_h3_pair_rows": int(len(h3_pairs)),
        "unpivoted_rows": int(len(single)),
        "exact_rows_all_splits": int(len(exact)),
        "eval_exact_rows_before_cap": int(len(eval_exact)),
        "document_overlap_count": int(doc_overlap),
        "original_rows": int(len(eval_exact)),
        "original_unique_ik14": int(eval_exact["ik14"].nunique()),
        "kept_rows": int(len(capped)),
        "kept_unique_ik14": int(len(kept_unique)),
        "kept_seen_unique_ik14": int(len(kept_seen)),
        "kept_unseen_unique_ik14": int(len(kept_unique - h1_train_ik14)),
        "kept_seen_rows": int(capped["h1_train_ik14_overlap"].sum()),
        "unique_overlap_ratio": float(unique_overlap_ratio),
        "row_overlap_ratio": float(row_overlap_ratio),
        "kept_seen_ik14": sorted(kept_seen),
        "kept_unseen_ik14": sorted(kept_unique - h1_train_ik14),
        "val_test_overlap_ik14_removed": split_overlap_decisions,
        "split_cap_audits": split_cap_audits,
        "splits": by_split,
    }
    return capped.reset_index(drop=True), audit


def load(verify=True):
    eligible = load_eligible()
    collapsed = collapse_replicates(eligible)
    assert len(collapsed) == cfg.EXPECTED_H1["n_keys"], len(collapsed)
    rows = keep_classified(collapsed)
    compounds = h3_data.build_compound_table(rows["resolved_compound_id"].unique())
    rows = add_compound_keys(rows, compounds)
    log = [("eligible IC50 rows", len(eligible)), ("collapsed keys", len(collapsed)),
           ("after class filter", len(rows)), ("compounds", len(compounds))]
    if verify:
        check_counts(rows, compounds, eligible, collapsed)
    return H1Data(rows.reset_index(drop=True), compounds, log)
