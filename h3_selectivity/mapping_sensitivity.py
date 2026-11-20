from __future__ import annotations

import sys

import pandas as pd

from selectivity_builder import (
    ACTIVE_MEASUREMENTS,
    CLASS_MAP,
    REPO_ROOT,
    ensure_output_dir,
    eligible_exact_ic50,
    load_class_map,
    load_measurements,
    verify_measurement_copies,
)


CATALOG_PATH = REPO_ROOT / "batch2_curation_tools/task1_catalog_validator/st4_catalog.csv"
CLASS_MAPPER_DIR = REPO_ROOT / "m3_class_aware"
sys.path.insert(0, str(CLASS_MAPPER_DIR))
from class_mapper import classify_genotype  # noqa: E402
sys.path.insert(0, str(REPO_ROOT / "batch2_curation_tools/task1_catalog_validator"))
import catalog_validator as cv  # noqa: E402


def normalize_catalog_bucket(bucket: str) -> str:
    return {
        "WT_reference": "WT",
        "T790Mlike_3S": "T790M-like-3S",
        "T790Mlike_3R": "T790M-like-3R",
        "Other_Unresolved": "",
        "C797S_only": "C797S_only",
        "Ex20ins_NearLoop": "Ex20ins_NearLoop",
        "Ex20ins_FarLoop": "Ex20ins_FarLoop",
    }.get(bucket, bucket)


def main() -> None:
    hashes = verify_measurement_copies()
    df = load_measurements(ACTIVE_MEASUREMENTS)
    class_map = load_class_map(CLASS_MAP)
    _, by_key = cv.load_catalog(CATALOG_PATH)

    exact = eligible_exact_ic50(df)
    exact = exact.merge(class_map[["genotype_label", "class"]], on="genotype_label", how="left", validate="m:1")

    rows = []
    for genotype, grp in exact.groupby("genotype_label", dropna=False):
        shared_class = str(grp["class"].fillna("").iloc[0])
        catalog_raw = classify_genotype(str(genotype), by_key)
        catalog_norm = normalize_catalog_bucket(catalog_raw)
        differs = shared_class != catalog_norm
        rows.append({
            "genotype_label": genotype,
            "shared_class": shared_class,
            "catalog_raw_class": catalog_raw,
            "catalog_normalized_class": catalog_norm,
            "differs": differs,
            "rows": len(grp),
            "compounds": grp["resolved_compound_id"].nunique(),
            "documents": grp["document_key"].nunique(),
        })
    out = pd.DataFrame(rows).sort_values(["differs", "rows", "genotype_label"], ascending=[False, False, True])

    out_dir = ensure_output_dir()
    out_csv = out_dir / "mapping_sensitivity.csv"
    out_txt = out_dir / "mapping_sensitivity_summary.txt"
    out.to_csv(out_csv, index=False)

    lines = [
        "H3 mapping sensitivity summary",
        f"active_measurements={hashes['active_path']}",
        f"active_sha256={hashes['active_sha256']}",
        f"reference_measurements={hashes['reference_path']}",
        f"reference_sha256={hashes['reference_sha256']}",
        f"eligible_exact_ic50_rows={len(exact)}",
        f"genotypes={out['genotype_label'].nunique()}",
        f"differing_genotypes={int(out['differs'].sum())}",
        f"differing_rows={int(out.loc[out['differs'], 'rows'].sum())}",
        f"differing_compounds={int(out.loc[out['differs'], 'compounds'].sum())}",
        f"differing_documents={int(out.loc[out['differs'], 'documents'].sum())}",
        "",
        "Differing genotypes:",
    ]
    if out["differs"].any():
        lines.extend(out[out["differs"]].to_string(index=False).splitlines())
    else:
        lines.append("none")
    text = "\n".join(lines) + "\n"
    out_txt.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
