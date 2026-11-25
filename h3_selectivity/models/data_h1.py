from dataclasses import dataclass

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
