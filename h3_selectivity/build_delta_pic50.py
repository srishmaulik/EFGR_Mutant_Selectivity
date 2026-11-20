from __future__ import annotations

from selectivity_builder import (
    ACTIVE_MEASUREMENTS,
    CLASS_MAP,
    build_delta_pairs,
    ensure_output_dir,
    load_class_map,
    load_measurements,
    summarize_pairs,
    verify_measurement_copies,
)

import pandas as pd


def compare_v1_v2(v1: pd.DataFrame, v2: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    key = ["resolved_compound_id", "document_key", "mutant_genotype"]
    merged = v1.merge(v2, on=key, how="outer", suffixes=("_v1", "_v2"), indicator=True)
    only_v1 = merged[merged["_merge"].eq("left_only")]
    only_v2 = merged[merged["_merge"].eq("right_only")]
    both = merged[merged["_merge"].eq("both")].copy()
    d1 = pd.to_numeric(both["delta_v1"], errors="coerce")
    d2 = pd.to_numeric(both["delta_v2"], errors="coerce")
    delta_changed = (d1 - d2).abs().gt(1e-9) | (d1.isna() != d2.isna())
    kind_changed = both["delta_kind_v1"].ne(both["delta_kind_v2"])
    changed = both[delta_changed | kind_changed].copy()
    changed["cause"] = [
        "delta_and_kind_changed" if dc and kc else "delta_changed" if dc else "kind_changed"
        for dc, kc in zip(delta_changed[delta_changed | kind_changed], kind_changed[delta_changed | kind_changed])
    ]
    lines = [
        "H3 delta pIC50 v1 vs v2 comparison",
        f"v1_pairs={len(v1)}",
        f"v2_pairs={len(v2)}",
        f"only_v1={len(only_v1)}",
        f"only_v2={len(only_v2)}",
        f"changed_delta={int(delta_changed.sum())}",
        f"changed_kind={int(kind_changed.sum())}",
        "",
        "Changes by class/cause:",
    ]
    if len(changed):
        class_col = "class_v2" if "class_v2" in changed else "class_v1"
        by_cause = changed.groupby([class_col, "cause"], dropna=False).size().reset_index(name="rows")
        lines.extend(by_cause.to_string(index=False).splitlines())
    else:
        lines.append("none")
    examples = changed.head(20)
    lines += ["", "Examples:"]
    if len(examples):
        cols = key + ["class_v1", "class_v2", "delta_kind_v1", "delta_kind_v2", "delta_v1", "delta_v2", "cause"]
        lines.extend(examples[[c for c in cols if c in examples.columns]].to_string(index=False).splitlines())
    else:
        lines.append("none")
    return "\n".join(lines) + "\n", changed


def main() -> None:
    hashes = verify_measurement_copies()
    df = load_measurements(ACTIVE_MEASUREMENTS)
    class_map = load_class_map(CLASS_MAP)
    pairs = build_delta_pairs(df, class_map)
    summary = summarize_pairs(pairs)
    out_dir = ensure_output_dir()
    pairs_path = out_dir / "delta_pic50_pairs_v2.csv"
    summary_path = out_dir / "delta_pic50_summary_v2.txt"
    compare_path = out_dir / "delta_pic50_v1_vs_v2.txt"
    pairs.to_csv(pairs_path, index=False)

    wt_censored_exact_mut = int((pairs["status_wt"].eq("GT") & pairs["status_mut"].eq("EXACT")).sum()) if len(pairs) else 0
    lines = [
        "H3 delta pIC50 summary",
        f"active_measurements={hashes['active_path']}",
        f"active_sha256={hashes['active_sha256']}",
        f"reference_measurements={hashes['reference_path']}",
        f"reference_sha256={hashes['reference_sha256']}",
        f"pairs_total={len(pairs)}",
        f"documents_any_delta_kind={pairs['document_key'].nunique() if len(pairs) else 0}",
        f"wt_GT_exact_mut_pairs={wt_censored_exact_mut}",
        f"wt_GT_exact_mut_share={wt_censored_exact_mut / len(pairs) if len(pairs) else 0:.4f}",
        f"usable_exact_pairs={int(pairs['usable_exact'].sum()) if len(pairs) else 0}",
        f"usable_bound_pairs={int(pairs['usable_bound'].sum()) if len(pairs) else 0}",
        f"multi_assay_pairs={int(pairs['multi_assay'].sum()) if len(pairs) else 0}",
        "",
        "Counts per class x delta_kind:",
        summary.to_string(index=False) if len(summary) else "none",
        "",
        "Multi-assay counts per class:",
        pairs.groupby('class', dropna=False)['multi_assay'].sum().reset_index(name='multi_assay_pairs').to_string(index=False) if len(pairs) else "none",
    ]
    text = "\n".join(lines) + "\n"
    summary_path.write_text(text)
    v1_path = out_dir / "delta_pic50_pairs.csv"
    if v1_path.exists():
        v1 = pd.read_csv(v1_path)
        compare_text, _ = compare_v1_v2(v1, pairs)
        compare_path.write_text(compare_text)
    else:
        compare_path.write_text("v1 pairs file not found; comparison skipped\n")
    print(text, end="")


if __name__ == "__main__":
    main()
