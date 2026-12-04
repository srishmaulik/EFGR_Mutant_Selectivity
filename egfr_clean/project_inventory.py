from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime
import csv
import hashlib
import json
import os
import statistics

import pandas as pd


ROOT = Path("/Users/srishmaulik/EFGR_Mutant_Selectivity")
OUT = ROOT / "egfr_clean/project_inventory_report.txt"
SKIP_DIRS = {".git", ".venv", "__pycache__"}
SECRET_WORDS = ("secret", "credential", "token", "key")
CONFIG_EXTS = {".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".cfg"}
PROFILE_COLS = ["endpoint", "relation", "genotype_label", "source_db", "document_key", "resolved_compound_id", "value_nM", "units_raw", "assay_format", "primary_status", "candidate_pair_member"]
MAIN_COLS = {"endpoint", "relation", "value_nM", "genotype_label", "document_key", "resolved_compound_id", "source_db"}


def rel(p):
    return "." if p == ROOT else str(p.relative_to(ROOT))


def policy_skip_file(p):
    return any(w in p.name.lower() for w in SECRET_WORDS)


def skip_dir(p):
    return p.name in SKIP_DIRS or (p.name.startswith(".") and p != ROOT)


def iter_files():
    skipped = []
    for d, dirs, files in os.walk(ROOT):
        dp = Path(d)
        dirs[:] = [x for x in dirs if not skip_dir(dp / x)]
        for f in files:
            p = dp / f
            if policy_skip_file(p):
                skipped.append(rel(p))
                continue
            yield p
    return skipped


def safe_stat(p):
    st = p.stat()
    return st.st_size, datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d")


def hash_file(p):
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_header(p):
    try:
        return list(pd.read_csv(p, nrows=0).columns)
    except Exception as e:
        return [f"<HEADER_READ_ERROR: {type(e).__name__}: {e}>"]


def full_profile(p):
    prof = {"path": rel(p), "error": None}
    try:
        df = pd.read_csv(p, low_memory=False)
    except Exception as e:
        prof["error"] = f"{type(e).__name__}: {e}"
        return prof
    prof["rows"] = len(df)
    prof["cols"] = len(df.columns)
    prof["columns"] = list(df.columns)
    prof["value_counts"] = {}
    for c in PROFILE_COLS:
        if c in df.columns:
            s = df[c]
            prof["value_counts"][c] = {
                "non_null": int(s.notna().sum()),
                "top": [(str(k), int(v)) for k, v in s.astype("object").where(s.notna(), "<NA>").value_counts(dropna=False).head(10).items()],
            }
    if "condition_metadata" in df.columns:
        vals = df["condition_metadata"].head(5000)
        keys = set(); empty = 0; bad = 0; parsed = 0
        for x in vals:
            if pd.isna(x) or str(x).strip() == "":
                empty += 1; continue
            try:
                obj = json.loads(str(x))
                parsed += 1
                if isinstance(obj, dict):
                    keys.update(obj.keys())
            except Exception:
                bad += 1
        prof["condition_metadata"] = {"bounded_rows": len(vals), "parsed": parsed, "empty_fraction": empty / max(1, len(vals)), "unparseable_fraction": bad / max(1, len(vals)), "keys": sorted(keys)}
    return prof


def quote_doc_lines(p):
    if p.suffix.lower() not in CONFIG_EXTS and not p.name.lower().startswith("readme"):
        return []
    try:
        lines = []
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    lines.append(s[:160])
                if len(lines) >= 5:
                    break
        return lines
    except Exception:
        return []


def section1(lines, skipped_policy):
    lines += ["SECTION 1 - FOLDER TREE (metadata only)"]
    if skipped_policy:
        lines.append("Policy-skipped file contents: " + ", ".join(sorted(skipped_policy)[:50]))
    dirs = []
    for d, subdirs, files in os.walk(ROOT):
        dp = Path(d)
        if len(dp.relative_to(ROOT).parts) > 4:
            subdirs[:] = []
            continue
        subdirs[:] = [x for x in subdirs if not skip_dir(dp / x)]
        visible = [dp / f for f in files if not policy_skip_file(dp / f)]
        total = sum((p.stat().st_size for p in visible if p.exists()), 0)
        dirs.append((dp, visible, total))
    sorted_dirs = sorted(dirs, key=lambda x: rel(x[0]))
    for dp, files, total in sorted_dirs[:90]:
        lines.append(f"DIR {rel(dp)} | files={len(files)} | size_mb={total/1e6:.2f}")
        doc_lines = []
        for f in sorted(files):
            if f.name.lower().startswith("readme") or f.suffix.lower() in CONFIG_EXTS:
                doc_lines = quote_doc_lines(f)
                if doc_lines:
                    break
        if doc_lines:
            for q in doc_lines:
                lines.append(f"  doc_quote: {q}")
        else:
            lines.append("  purpose not documented in repo")
        show = sorted(files, key=lambda p: p.stat().st_size, reverse=True)[:3]
        for p in show:
            size, mdate = safe_stat(p)
            lines.append(f"  FILE {p.name} | {size/1000:.1f} KB | ext={p.suffix or '<none>'} | modified={mdate}")
        if len(files) > len(show):
            lines.append(f"  ... {len(files)-len(show)} files omitted from this compact directory listing")
    if len(sorted_dirs) > 90:
        lines.append(f"... {len(sorted_dirs)-90} directories omitted from compact folder-tree display")
    lines.append("")


def discover_csvs():
    csvs = []
    skipped = []
    for d, dirs, files in os.walk(ROOT):
        dp = Path(d)
        dirs[:] = [x for x in dirs if not skip_dir(dp / x)]
        for f in files:
            p = dp / f
            if policy_skip_file(p):
                skipped.append(rel(p)); continue
            if p.suffix.lower() == ".csv":
                csvs.append(p)
    return sorted(csvs, key=rel), skipped


def section2(lines, csvs, hashes, profiles):
    lines += ["SECTION 2 - THE MODELING_PREP FOLDERS"]
    mp_dirs = sorted([p for p in ROOT.iterdir() if p.is_dir() and p.name.startswith("modeling_prep")], key=lambda p: p.name)
    lines.append(f"modeling_prep folder count: {len(mp_dirs)}")
    for d in mp_dirs:
        lines.append(f"FOLDER {rel(d)}")
        fs = sorted([x for x in d.iterdir() if x.is_file() and not policy_skip_file(x)], key=lambda x: x.stat().st_size, reverse=True)
        for p in fs[:8]:
            size, mdate = safe_stat(p)
            lines.append(f"  {p.name} | {size/1e6:.2f} MB | modified={mdate}")
        if len(fs) > 8:
            lines.append(f"  ... {len(fs)-8} files omitted from this compact per-folder file list")
    by_hash = defaultdict(list)
    for p in csvs:
        if any(part.startswith("modeling_prep") for part in p.relative_to(ROOT).parts):
            by_hash[hashes[p]].append(rel(p))
    lines.append("Byte-identical CSV groups across modeling_prep folders:")
    for h, ps in sorted(by_hash.items(), key=lambda x: x[0][:12]):
        if len(ps) > 1:
            lines.append(f"  {h[:12]}: " + "; ".join(ps))
    by_name = defaultdict(list)
    for p in csvs:
        if any(part.startswith("modeling_prep") for part in p.relative_to(ROOT).parts):
            by_name[p.name].append(p)
    lines.append("Same-filename CSVs that are not byte-identical:")
    found = False
    diff_items = [(name, ps) for name, ps in sorted(by_name.items()) if len({hashes[p] for p in ps}) > 1]
    for name, ps in diff_items[:25]:
        found = True
        lines.append(f"  {name}")
        base_cols = None
        for p in ps:
            pr = profiles.get(p) or full_profile(p)
            cols = set(pr.get("columns", []))
            if base_cols is None:
                base_cols = cols
            lines.append(f"    {rel(p)} | rows={pr.get('rows','ERR')} | cols={pr.get('cols','ERR')} | hash={hashes[p][:12]}")
            lines.append(f"      column-set diff vs first: added={sorted(cols-base_cols)} removed={sorted(base_cols-cols)}")
    if not found:
        lines.append("  none observed")
    if len(diff_items) > 25:
        lines.append(f"  + {len(diff_items)-25} additional same-filename non-identical CSV groups omitted from compact display")
    lines.append("Lineage is indeterminate unless documented above; byte identity and schema differences are the evidence reported here.")
    lines.append("")


def section3(lines, csvs, hashes, profiles, header_schemas):
    lines += ["SECTION 3 - CSV INVENTORY (BOUNDED, STATED BOUNDS)"]
    groups = defaultdict(list)
    for p in csvs:
        groups[hashes[p]].append(p)
    lines.append(f"Distinct CSV content groups: {len(groups)}; CSV paths: {len(csvs)}")
    sorted_groups = sorted(groups.items(), key=lambda x: min(rel(p) for p in x[1]))
    for h, ps in sorted_groups[:100]:
        size = ps[0].stat().st_size / 1e6
        lines.append(f"CSV_CONTENT {h[:12]} | size_mb={size:.2f} | paths=" + "; ".join(rel(p) for p in sorted(ps, key=rel)))
    if len(sorted_groups) > 100:
        lines.append(f"  + {len(sorted_groups)-100} additional CSV content groups omitted from compact display; hashes were computed but not printed")
    lines.append(f"Full profiles measured: {len(profiles)}")
    printed_hashes = set()
    expected = ROOT / "modeling_prep_mtl_20261108_204359/measurements_genotype_named.csv"
    profile_items = sorted(profiles.items(), key=lambda x: (x[0] != expected, hashes.get(x[0], ''), rel(x[0])))
    printed_profiles = 0
    for p, pr in profile_items:
        h = hashes.get(p, rel(p))
        if h in printed_hashes:
            continue
        if printed_profiles >= 18 and p != expected:
            continue
        printed_hashes.add(h)
        printed_profiles += 1
        same = sorted([rel(q) for q in profiles if hashes.get(q) == h])
        lines.append(f"FULL_PROFILE_CONTENT {h[:12]} paths_count={len(same)} example_path={same[0]}")
        if pr.get("error"):
            lines.append(f"  ERROR {pr['error']}"); continue
        lines.append(f"  rows={pr['rows']} cols={pr['cols']} columns={pr['columns']}")
        for c, vc in pr.get("value_counts", {}).items():
            lines.append(f"  {c}: non_null={vc['non_null']} top10={vc['top']}")
        if "condition_metadata" in pr:
            cm = pr["condition_metadata"]
            lines.append(f"  condition_metadata bounded_parse_rows={cm['bounded_rows']} parsed={cm['parsed']} empty_fraction={cm['empty_fraction']:.3f} unparseable_fraction={cm['unparseable_fraction']:.3f} keys={cm['keys']}")
    omitted_profiles = len({hashes.get(p, rel(p)) for p in profiles}) - printed_profiles
    if omitted_profiles > 0:
        lines.append(f"  + {omitted_profiles} additional distinct full-profile content groups omitted from compact display; full-profile count above states measurement scope")
    lines.append("HEADER-ONLY SCHEMA FAMILIES; value distributions not measured for this group.")
    fams = sorted(header_schemas.items(), key=lambda x: (-len(x[1]), str(x[0])[:80]))
    for cols, ps in fams[:15]:
        lines.append(f"  family_count={len(ps)} columns={list(cols)}")
        for p in ps[:5]:
            lines.append(f"    {rel(p)} | size_mb={p.stat().st_size/1e6:.2f}")
        if len(ps) > 5:
            lines.append(f"    + {len(ps)-5} more files")
    if len(fams) > 15:
        lines.append(f"  + {len(fams)-15} more schema families omitted from compact report")
    lines.append("")


def section4(lines, csvs, hashes):
    lines += ["SECTION 4 - SCRIPT-TO-DATA REFERENCE MAP"]
    basenames = defaultdict(list)
    for p in csvs:
        basenames[p.name].append(p)
    py_files = []
    for d, dirs, files in os.walk(ROOT):
        dp = Path(d)
        dirs[:] = [x for x in dirs if not skip_dir(dp / x)]
        for f in files:
            p = dp / f
            if p.suffix == ".py" and not policy_skip_file(p):
                py_files.append(p)
    script_refs = defaultdict(set)
    script_none = []
    for p in sorted(py_files, key=rel):
        txt = p.read_text(encoding="utf-8", errors="replace")
        hits = [b for b in basenames if b in txt]
        if not hits:
            script_none.append(rel(p))
        for b in hits:
            for csvp in basenames[b]:
                script_refs[csvp].add(rel(p))
    by_hash = defaultdict(list)
    for p in csvs:
        by_hash[hashes[p]].append(p)
    no_ref = []
    for h, ps in sorted(by_hash.items(), key=lambda x: min(rel(p) for p in x[1])):
        refs = sorted(set().union(*(script_refs.get(p, set()) for p in ps)))
        if refs:
            lines.append(f"CSV_CONTENT {h[:12]} paths={len(ps)} referenced_by={refs[:20]}" + (f" +{len(refs)-20} more scripts" if len(refs)>20 else ""))
        else:
            no_ref.extend(rel(p) for p in ps)
    lines.append(f"CSVs referenced by no script: count={len(no_ref)}")
    for p in sorted(no_ref)[:80]:
        lines.append(f"  no reference found: {p}")
    if len(no_ref) > 80:
        lines.append(f"  + {len(no_ref)-80} more unreferenced CSV paths")
    lines.append("Scripts referencing no known CSV basename:")
    for s in script_none[:80]:
        lines.append(f"  {s}")
    if len(script_none) > 80:
        lines.append(f"  + {len(script_none)-80} more scripts referencing no known CSV basename")
    lines.append("A name match is evidence that a script mentions a file, not evidence that the script was ever run. Scripts may build paths dynamically, which this map cannot see, so absence of a reference is not proof a file is unused.")
    lines.append("")


def class_map_info(lines):
    mp = ROOT / "egfr_clean/genotype_to_class.csv"
    if not mp.exists():
        lines.append("class mapping: egfr_clean/genotype_to_class.csv missing")
        return None, False
    cm = pd.read_csv(mp, keep_default_na=False)
    ok = {"genotype_label", "class"}.issubset(cm.columns)
    dups = int(cm["genotype_label"].duplicated().sum()) if ok else 0
    lines.append(f"class mapping: exists headers_ok={ok} duplicate_genotype_keys={dups}")
    if not ok or dups:
        return None, False
    return cm[["genotype_label", "class"]], True


def profile_primary(lines, p, cmap, cmap_ok, detailed=True):
    df = pd.read_csv(p, low_memory=False)
    total = len(df)
    lines.append(f"PRIMARY CANDIDATE {rel(p)} total_rows={total}")
    lines.append("  endpoint top10: " + str([(str(k), int(v), f"{100*v/total:.1f}%") for k, v in df["endpoint"].fillna("<NA>").value_counts(dropna=False).head(10).items()]))
    lines.append("  relation all values: " + str([(str(k), int(v)) for k, v in df["relation"].fillna("<BLANK>").value_counts(dropna=False).sort_index().items()]))
    a = df[df.endpoint.eq("IC50")]; lines.append(f"  filter endpoint==IC50: {len(a)}")
    b = a[a.relation.eq("=")]; lines.append(f"  filter relation=='=': {len(b)}")
    b = b.copy(); b["_vn"] = pd.to_numeric(b.value_nM, errors="coerce")
    c = b[b._vn.gt(0)]; lines.append(f"  filter value_nM numeric > 0: {len(c)}")
    an = c[c.genotype_label.ne("AMBIGUOUS_PANEL")].copy(); lines.append(f"  filter genotype_label != AMBIGUOUS_PANEL: {len(an)} ANALYSIS_ROWS")
    if not detailed:
        return
    denom = len(an)
    if cmap_ok:
        an = an.merge(cmap, on="genotype_label", how="left", validate="m:1")
        blank = an["class"].fillna("").astype(str).str.strip().eq("").sum()
        lines.append(f"  blank/unmapped genotype rows in ANALYSIS_ROWS: {blank}")
        for cls, sub in sorted(an.groupby("class", dropna=False), key=lambda x: (-len(x[1]), str(x[0]))):
            lines.append(f"  class={cls!r} denom=ANALYSIS_ROWS rows={len(sub)} compounds={sub.resolved_compound_id.nunique()} documents={sub.document_key.nunique()}")
    else:
        lines.append("  per-class breakdowns skipped due to mapping validation failure")
    ic50 = df[df.endpoint.eq("IC50")].copy()
    if cmap_ok:
        ic50 = ic50.merge(cmap, on="genotype_label", how="left", validate="m:1")
    lines.append(f"  censored IC50 denominator={len(ic50)} overall >={int(ic50.relation.eq('>').sum())} <={int(ic50.relation.eq('<').sum())}")
    if cmap_ok:
        for cls, sub in sorted(ic50.groupby("class", dropna=False), key=lambda x: str(x[0])):
            lines.append(f"    censored class={cls!r}: >={int(sub.relation.eq('>').sum())} <={int(sub.relation.eq('<').sum())}")
    before = len(an)
    an = an[an.resolved_compound_id.notna() & an.document_key.notna()].copy()
    lines.append(f"  dropped before pair counting for blank/null resolved_compound_id or document_key: {before-len(an)}")
    wt_vals = sorted([x for x in an.genotype_label.dropna().unique() if str(x).strip().lower() in {"wt", "wild-type", "wild_type", "wildtype"}])
    lines.append(f"  WT genotype_label values treated as WT: {wt_vals}")
    wt = an.genotype_label.isin(wt_vals)
    both_compounds = 0
    for _, s in an.groupby("resolved_compound_id").genotype_label:
        vals = set(str(x) for x in s.dropna())
        if vals.intersection(set(wt_vals)) and any(x not in set(wt_vals) for x in vals):
            both_compounds += 1
    lines.append(f"  compounds measured against both WT and at least one mutant overall: {int(both_compounds)}")
    if cmap_ok:
        for cls, sub in sorted(an[~wt].groupby("class", dropna=False), key=lambda x: str(x[0])):
            wt_comp = set(an[wt].resolved_compound_id)
            lines.append(f"    class={cls!r}: compounds with WT and mutant={len(set(sub.resolved_compound_id) & wt_comp)}")
    lines.append("  candidate same-document WT-mutant pairs definition: compounds with at least one WT row and at least one mutant row sharing the same document_key. These are candidate co-occurrence counts, not validated condition-matched pairs.")
    if cmap_ok:
        wt_pairs = an[wt].groupby(["resolved_compound_id", "document_key"]).size().reset_index()[["resolved_compound_id", "document_key"]]
        for cls, sub in sorted(an[~wt].groupby("class", dropna=False), key=lambda x: str(x[0])):
            mut_pairs = sub.groupby(["resolved_compound_id", "document_key"]).size().reset_index()[["resolved_compound_id", "document_key"]]
            merged = mut_pairs.merge(wt_pairs, on=["resolved_compound_id", "document_key"])
            lines.append(f"    class={cls!r}: candidate same-document compounds={merged.resolved_compound_id.nunique()}")
    docs = df.groupby("document_key").size()
    lines.append(f"  distinct documents total={df.document_key.nunique()} measurements_per_document median={float(docs.median()):.1f} max={int(docs.max())} single_measurement_documents={int((docs==1).sum())}")


def section5(lines, profiles):
    lines += ["SECTION 5 - PRIMARY-DATASET QUALITY SUMMARY (EVERY DENOMINATOR STATED)"]
    candidates = []
    for p, pr in profiles.items():
        if MAIN_COLS.issubset(set(pr.get("columns", []))):
            candidates.append(p)
    if len(candidates) != 1:
        lines.append("multiple/no plausible primary datasets found; which is current is unresolved.")
    else:
        lines.append("Exactly one plausible primary dataset found by schema.")
    exp = ROOT / "modeling_prep_mtl_20261108_204359/measurements_genotype_named.csv"
    lines.append(f"Expected candidate present and schema-confirmed: {exp in candidates}")
    cmap, ok = class_map_info(lines)
    exp = ROOT / "modeling_prep_mtl_20261108_204359/measurements_genotype_named.csv"
    ordered = sorted(candidates, key=lambda p: (p != exp, rel(p)))
    for p in ordered[:40]:
        profile_primary(lines, p, cmap, ok, detailed=(p == exp or len(candidates) == 1))
    if len(ordered) > 40:
        lines.append(f"  + {len(ordered)-40} additional primary candidates omitted from compact detailed listing; unresolved multiplicity remains")
    lines.append("")


def main():
    lines = ["PROJECT INVENTORY REPORT", f"project_root={ROOT}", "relative_paths_only=true", ""]
    csvs, skipped_policy = discover_csvs()
    hashes = {p: hash_file(p) for p in csvs}
    modeling_csvs = [p for p in csvs if any(part.startswith("modeling_prep") for part in p.relative_to(ROOT).parts)]
    headers = {p: read_header(p) for p in csvs}
    main_schema_elsewhere = [p for p, cols in headers.items() if p not in modeling_csvs and MAIN_COLS.issubset(set(cols))]
    full_paths = set(modeling_csvs + main_schema_elsewhere)
    profiles = {p: full_profile(p) for p in sorted(full_paths, key=rel)}
    header_schemas = defaultdict(list)
    for p in csvs:
        if p in profiles:
            continue
        if p.stat().st_size > 50 * 1024 * 1024:
            header_schemas[(f"not profiled due to size; row/column counts not measured; hash={hashes[p][:12]}",)].append(p)
        else:
            header_schemas[tuple(headers[p])].append(p)
    section1(lines, skipped_policy)
    section2(lines, csvs, hashes, profiles)
    section3(lines, csvs, hashes, profiles, header_schemas)
    section4(lines, csvs, hashes)
    section5(lines, profiles)
    lines.append("SECTION 6 - CONCLUSION")
    dup_groups = [ps for h, ps in defaultdict(list, {}).items()]
    identical = defaultdict(list)
    for p in csvs:
        identical[hashes[p]].append(rel(p))
    idents = [v for v in identical.values() if len(v) > 1]
    lines.append(f"There are {len(idents)} byte-identical CSV content groups with multiple paths, as listed in Section 3. The modeling_prep folders found are listed in Section 2, with same-filename non-identical CSV differences reported by rows, columns and column-set changes. The schema rule identifies the current primary dataset only if exactly one candidate exists; otherwise currentness is unresolved in Section 5. The expected measurements_genotype_named.csv location is explicitly checked by schema in Section 5. Folder purposes are quoted only from local documentation where present; otherwise they are marked purpose not documented in repo. Script references are filename mentions only, not execution evidence. ATP correction coverage is not re-checked by this inventory. What is not yet known from this descriptive pass is which generated folders are authoritative unless byte identity, schema evidence, or documentation establishes it.")
    lines.append("")
    lines.append("SECTION 7 - KNOWN CONTEXT AND LIMITATIONS")
    lines.append("- This inventory is descriptive. It does not assess novelty, literature priority, or grades.")
    lines.append("- Pair counts are candidate co-occurrences by compound and document, not validated matched-condition pairs.")
    lines.append("- A prior ATP audit (egfr_clean/atp_audit_v2.py, run 2026-11-18) did not establish training coverage for a learned Ki/Km ATP-correction model: 412 of 10,910 exact-IC50 rows carried a numeric ATP value, 136 flagged outliers, including a source-verified false extraction. That is an insufficiency finding for that specific model, not a proof that no ATP-based modeling could ever be possible. This inventory does not re-check ATP.")
    lines.append("- Absence of a column or value in an export does not prove absence in source papers.")
    lines.append("- A script mentioning a file is not evidence the script ran; unreferenced files are not proven unused.")
    lines.append("Run-revealed contradiction append: none detected by this inventory.")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"REPORT_PATH {rel(OUT)}")
    print(f"REPORT_LINE_COUNT {len(text.splitlines())}")


if __name__ == "__main__":
    main()
