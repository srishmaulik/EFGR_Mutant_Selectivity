from pathlib import Path
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MEASUREMENTS = ROOT / "modeling_prep_mtl_20261108_204359/measurements_genotype_named.csv"
CLASS_MAP = ROOT / "egfr_clean/genotype_to_class.csv"
REPORT = ROOT / "egfr_clean/atp_audit_report.txt"

NUM = r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
UNIT = r"(?:(?:nM|uM|µM|μM|mM|M)(?![A-Za-z])|(?i:micromolar|millimolar|nanomolar|molar))"
NUMUNIT = rf"(?P<num>{NUM})\s*(?P<unit>{UNIT})"
ATP = r"(?i:ATP)"
KM = r"(?i:K\s*m)"
REAGENTS = [
    "mgcl2", "mg2+", "nacl", "kcl", "edta", "egta", "dtt", "bsa", "dmso",
    "glycerol", "triton", "hepes", "tris", "mops", "phosphate", "gtp", "peptide",
    "substrate", "inhibitor", "nadph",
]
REAGENT_RE = re.compile("|".join(re.escape(x) for x in REAGENTS), re.I)
ATP_RE = re.compile(ATP)
CELL_RE = re.compile(r"cell|ba/f3|proliferation|viability|autophosphorylation", re.I)


def unit_to_um(value, unit):
    value = float(value)
    u = unit.lower().replace("µ", "u").replace("μ", "u")
    if unit == "nM" or u == "nanomolar":
        return value / 1000.0
    if unit in ("uM", "µM", "μM") or u == "micromolar":
        return value
    if unit == "mM" or u == "millimolar":
        return value * 1000.0
    if unit == "M" or u == "molar":
        return value * 1000000.0
    raise ValueError(unit)


def fmt_num(x):
    return f"{x:g}"


def mask_spans(text, spans):
    chars = list(text)
    for start, end in spans:
        for i in range(max(0, start), min(len(chars), end)):
            chars[i] = " "
    return "".join(chars)


def overlaps(span, spans):
    return any(span[0] < s[1] and s[0] < span[1] for s in spans)


def snippet(text, start):
    if start is None or start < 0:
        return ""
    return re.sub(r"\s+", " ", text[max(0, start - 40): start + 40]).strip()


def extract_km(text):
    patterns = [
        rf"{KM}\s+(?:for|of)\s+{ATP}[^\d]{{0,25}}(?P<num>{NUM})\s*(?P<unit>{UNIT})",
        rf"{ATP}\s+{KM}[^\d]{{0,25}}(?P<num>{NUM})\s*(?P<unit>{UNIT})",
        rf"(?P<num>{NUM})\s*(?P<unit>{UNIT})\s+{KM}\s+for\s+{ATP}",
    ]
    values = []
    spans = []
    for pat in patterns:
        for m in re.finditer(pat, text):
            span = m.span()
            if overlaps(span, spans):
                continue
            values.append(unit_to_um(m.group("num"), m.group("unit")))
            spans.append(span)
    return values, spans


def detect_at_km(text):
    patterns = [
        rf"{ATP}\s+at\s+(?:the\s+)?{KM}",
        rf"at\s+(?:the\s+|its\s+)?{KM}\s+(?:of|for)\s+{ATP}",
    ]
    return any(re.search(p, text) for p in patterns)


def extract_ranges(masked):
    ranges = []
    spans = []
    pats = [
        rf"(?P<a>{NUM})\s*(?:-|to)\s*(?P<b>{NUM})\s*(?P<unit>{UNIT})\s+(?:of\s+)?{ATP}",
        rf"{ATP}(?:[\s(),:=~]|(?i:of|at|was|is|concentration|final|approx|approximately)\b){{0,40}}?(?P<a>{NUM})\s*(?:-|to)\s*(?P<b>{NUM})\s*(?P<unit>{UNIT})",
    ]
    for pat in pats:
        for m in re.finditer(pat, masked):
            span = m.span()
            if overlaps(span, spans):
                continue
            unit = m.group("unit")
            ranges.append({"low": unit_to_um(m.group("a"), unit), "high": unit_to_um(m.group("b"), unit), "span": span})
            spans.append(span)
    return ranges, spans


def scan_flags(masked, span):
    window = masked[max(0, span[0] - 40): min(len(masked), span[1] + 40)]
    return sorted(set(m.group(0).lower() for m in REAGENT_RE.finditer(window)))


def extract_singles(masked, range_spans):
    values = []
    used_num_spans = []
    for atp in ATP_RE.finditer(masked):
        a0, a1 = atp.span()
        before = masked[max(0, a0 - 60):a0]
        bm = list(re.finditer(rf"(?P<num>{NUM})\s*(?P<unit>{UNIT})\s*(?:of\s*)?$", before))
        chosen = None
        if bm:
            m = bm[-1]
            nspan = (max(0, a0 - 60) + m.start(), max(0, a0 - 60) + m.end())
            chosen = (m, nspan)
        if chosen is None:
            after = masked[a1:a1 + 80]
            fm = re.match(rf"(?:[\s(),:=~]|(?i:of|at|was|is|concentration|final|approx|approximately)\b){{0,40}}?(?P<num>{NUM})\s*(?P<unit>{UNIT})", after)
            if fm:
                nspan = (a1 + fm.start("num"), a1 + fm.end("unit"))
                tail = masked[nspan[1]:nspan[1] + 20].lstrip()
                if not REAGENT_RE.match(tail):
                    chosen = (fm, nspan)
        if chosen is None:
            continue
        m, nspan = chosen
        if overlaps(nspan, range_spans) or overlaps(nspan, used_num_spans):
            continue
        val = unit_to_um(m.group("num"), m.group("unit"))
        values.append({
            "value": val,
            "span": nspan,
            "flags": scan_flags(masked, nspan),
            "outlier": val < 0.01 or val > 100000,
        })
        used_num_spans.append(nspan)
    return values


def classify_text(text):
    if pd.isna(text) or str(text).strip() == "":
        return {"primary": "NO_TEXT", "values": [], "ranges": [], "km_values": [], "quoted_km": [], "snippet": "", "setting": "ENZYME_OR_UNKNOWN"}
    original = str(text)
    km_values, km_spans = extract_km(original)
    at_km = detect_at_km(original)
    masked = mask_spans(original, km_spans)
    ranges, range_spans = extract_ranges(masked)
    singles = extract_singles(masked, range_spans)
    distinct_values = sorted(set(v["value"] for v in singles))
    has_atp = bool(ATP_RE.search(original))
    quoted = km_values[:] if at_km and km_values else []
    if ranges and singles:
        primary = "ATP_AMBIGUOUS"
    elif len(distinct_values) >= 2:
        primary = "MULTI"
    elif len(singles) == 1:
        primary = "ATP_NUMERIC"
    elif ranges:
        primary = "ATP_RANGE"
    elif at_km:
        primary = "ATP_AT_KM"
    elif km_values:
        primary = "ATP_KM_QUOTED"
    elif has_atp:
        primary = "ATP_OTHER"
    else:
        primary = "NO_ATP"
    first = singles[0]["span"][0] if singles else (ATP_RE.search(original).start() if has_atp else -1)
    return {
        "primary": primary,
        "values": singles,
        "ranges": ranges,
        "km_values": km_values,
        "quoted_km": quoted,
        "snippet": snippet(original, first),
        "setting": "CELL" if CELL_RE.search(original) else "ENZYME_OR_UNKNOWN",
    }


TESTS = [
    ("10 uM ATP", "ATP_NUMERIC", [10], [], []),
    ("10uM ATP", "ATP_NUMERIC", [10], [], []),
    ("ATP=10uM", "ATP_NUMERIC", [10], [], []),
    ("ATP: 1mM", "ATP_NUMERIC", [1000], [], []),
    ("ATP (1 mM)", "ATP_NUMERIC", [1000], [], []),
    ("ATP concentration of 100 µM", "ATP_NUMERIC", [100], [], []),
    ("at 1 mM ATP", "ATP_NUMERIC", [1000], [], []),
    ("100 micromolar ATP", "ATP_NUMERIC", [100], [], []),
    ("2 millimolar ATP", "ATP_NUMERIC", [2000], [], []),
    ("500 nanomolar ATP", "ATP_NUMERIC", [0.5], [], []),
    ("5 mM MgCl2 and 10 uM ATP", "ATP_NUMERIC", [10], [], ["mgcl2"]),
    ("10 uM ATP, 5 mM MgCl2", "ATP_NUMERIC", [10], [], ["mgcl2"]),
    ("ATP, 5 mM MgCl2", "ATP_OTHER", [], [], []),
    ("Km for ATP of 79 uM; assay run at 10 uM ATP", "ATP_NUMERIC", [10], [79], []),
    ("ATP Km of 15 uM", "ATP_KM_QUOTED", [], [15], []),
    ("at the Km of ATP (50 uM)", "ATP_AT_KM", [], [50], []),
    ("ATP at Km", "ATP_AT_KM", [], [], []),
    ("saturating ATP", "ATP_OTHER", [], [], []),
    ("10-100 uM ATP", "ATP_RANGE", [], [], []),
    ("1e-3 M ATP", "ATP_NUMERIC", [1000], [], []),
    ("1 mM atp", "ATP_NUMERIC", [1000], [], []),
    ("10 uM ATP and 50 uM ATP", "MULTI", [10, 50], [], []),
    ("peptide Km 15 uM, 50 uM ATP", "ATP_NUMERIC", [50], [], []),
    ("5 mM ATP", "ATP_NUMERIC", [5000], [], []),
    ("", "NO_TEXT", [], [], []),
    ("kinase activity measured in vitro", "NO_ATP", [], [], []),
]


def run_tests():
    failures = []
    for text, exp_class, exp_values, exp_km, exp_flags in TESTS:
        got = classify_text(text)
        values = sorted(round(v["value"], 10) for v in got["values"])
        km = sorted(round(v, 10) for v in got["km_values"])
        flags = sorted(set(f for v in got["values"] for f in v["flags"]))
        if got["primary"] != exp_class or values != exp_values or km != exp_km or any(f not in flags for f in exp_flags):
            failures.append((text, (exp_class, exp_values, exp_km, exp_flags), (got["primary"], values, km, flags)))
    return failures


def pct(n, d):
    return "0.0%" if d == 0 else f"{100.0 * n / d:.1f}%"


def add_counts(lines, title, counts, denom):
    lines.append(title + f"; denominator={denom}")
    for k, v in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
        lines.append(f"  {k}: {v} ({pct(v, denom)})")


def evenly_spaced(items, n):
    items = sorted(set(str(x) for x in items if str(x).strip()))
    if len(items) <= n:
        return items
    if n <= 1:
        return [items[0]]
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def finish(lines):
    text = "\n".join(lines) + "\n"
    REPORT.write_text(text)
    print(text, end="")


def main():
    lines = ["ATP AUDIT REPORT", ""]
    header = pd.read_csv(MEASUREMENTS, nrows=0)
    columns = list(header.columns)
    lines.append("MEASUREMENT COLUMNS")
    lines.extend(f"  {c}" for c in columns)
    required = ["endpoint", "relation", "value_nM", "genotype_label"]
    for col in required:
        if col not in columns:
            lines.append(f"REQUIRED COLUMN MISSING: {col}")
            finish(lines)
            return
    if "assay_description" in columns:
        desc_col = "assay_description"
    elif "description" in columns:
        desc_col = "description"
    else:
        candidates = [c for c in columns if "description" in c.lower()]
        if len(candidates) > 1:
            lines.append("MULTIPLE DESCRIPTION CANDIDATES: " + ", ".join(candidates))
            finish(lines)
            return
        if len(candidates) == 1:
            desc_col = candidates[0]
        else:
            lines.append("NO FREE-TEXT ASSAY DESCRIPTION COLUMN")
            lines.append("This export cannot answer the ATP question.")
            lines.append("This does NOT establish that ATP data is unavailable elsewhere.")
            finish(lines)
            return
    compound_key = "resolved_compound_id" if "resolved_compound_id" in columns else None
    document_key = "document_key" if "document_key" in columns else None
    assay_id = "assay_id" if "assay_id" in columns else ("assay_chembl_id" if "assay_chembl_id" in columns else None)
    lines.append("")
    lines.append(f"assay text column: {desc_col}")
    lines.append(f"compound key: {compound_key or 'NOT FOUND'}")
    lines.append(f"document key: {document_key or 'NOT FOUND'}")
    lines.append(f"assay id: {assay_id or 'NOT FOUND'}")

    failures = run_tests()
    if failures:
        for text, expected, actual in failures:
            print(f"TEST FAILED: {text!r}\n  expected={expected}\n  actual={actual}")
        return

    df = pd.read_csv(MEASUREMENTS, low_memory=False)
    lines.append("")
    df = df[df["endpoint"].eq("IC50")]
    lines.append(f"rows after endpoint == IC50: {len(df)}")
    df = df[df["relation"].eq("=")]
    lines.append(f"rows after relation == =: {len(df)}")
    df["value_nM"] = pd.to_numeric(df["value_nM"], errors="coerce")
    df = df[df["value_nM"].gt(0)]
    lines.append(f"rows after value_nM numeric and > 0: {len(df)}")
    df = df[df["genotype_label"].ne("AMBIGUOUS_PANEL")]
    lines.append(f"rows after genotype_label != AMBIGUOUS_PANEL: {len(df)}")

    cmap = pd.read_csv(CLASS_MAP, keep_default_na=False)
    dups = sorted(cmap.loc[cmap["genotype_label"].duplicated(), "genotype_label"].unique())
    if dups:
        lines.append("DUPLICATED genotype_label IN CLASS MAP: " + ", ".join(dups))
        finish(lines)
        return
    class_col = "class"
    if "class" in df.columns:
        cmap = cmap.rename(columns={"class": "class_map"})
        class_col = "class_map"
        lines.append("measurements already had class; mapping column renamed to class_map")
    df = df.merge(cmap, on="genotype_label", how="left", validate="m:1")
    blank_class = df[class_col].fillna("").astype(str).str.strip().eq("").sum()
    lines.append(f"merged row count: {len(df)}")
    lines.append(f"rows with blank class: {blank_class}")

    extracted = df[desc_col].apply(classify_text)
    df["primary_class"] = extracted.apply(lambda x: x["primary"])
    df["atp_values"] = extracted.apply(lambda x: [v["value"] for v in x["values"]])
    df["range_values"] = extracted.apply(lambda x: [(r["low"], r["high"]) for r in x["ranges"]])
    df["km_values"] = extracted.apply(lambda x: x["km_values"])
    df["quoted_km"] = extracted.apply(lambda x: x["quoted_km"])
    df["matched_snippet"] = extracted.apply(lambda x: x["snippet"])
    df["setting_flag"] = extracted.apply(lambda x: x["setting"])
    df["review_flags"] = extracted.apply(lambda x: sorted(set(f for v in x["values"] for f in v["flags"])))
    df["outlier"] = extracted.apply(lambda x: any(v["outlier"] for v in x["values"]))

    lines.append("")
    add_counts(lines, "PRIMARY CLASS COUNTS BY ROW", df["primary_class"].value_counts().to_dict(), len(df))
    if assay_id:
        assay_key = assay_id
        lines.append("unique assay key used: " + assay_key)
    else:
        assay_key = "_norm_assay_text"
        df[assay_key] = df[desc_col].fillna("").astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
        lines.append("unique assay key used: normalized assay text")
    assay_counts = df.groupby("primary_class")[assay_key].nunique().to_dict()
    add_counts(lines, "PRIMARY CLASS COUNTS BY UNIQUE ASSAY", assay_counts, df[assay_key].nunique())
    multi_assays = df.groupby(assay_key)["primary_class"].nunique().gt(1).sum()
    lines.append(f"assays carrying more than one class: {multi_assays}")
    if document_key:
        doc_counts = df.groupby("primary_class")[document_key].nunique().to_dict()
        add_counts(lines, "PRIMARY CLASS COUNTS BY DOCUMENT", doc_counts, df[document_key].nunique())
        multi_docs = df.groupby(document_key)["primary_class"].nunique().gt(1).sum()
        lines.append(f"documents carrying more than one class: {multi_docs}")
    else:
        lines.append("PRIMARY CLASS COUNTS BY DOCUMENT: SKIPPED document_key NOT FOUND")

    classes = df[class_col].fillna("").astype(str)
    lines.append("")
    lines.append("CLASS SUMMARY INCLUDING BLANK; denominator=rows")
    for cls, sub in df.assign(_cls=classes).groupby("_cls", dropna=False):
        bits = [f"{pc}={n}" for pc, n in sub["primary_class"].value_counts().sort_index().items()]
        lines.append(f"  class={cls!r}: rows={len(sub)}; " + ", ".join(bits))
    mapped = df[classes.str.strip().ne("")]
    lines.append("MAPPED GENOTYPES; denominator=rows")
    for gt, sub in mapped.groupby("genotype_label"):
        bits = [f"{pc}={n}" for pc, n in sub["primary_class"].value_counts().sort_index().items()]
        lines.append(f"  {gt}: rows={len(sub)}; " + ", ".join(bits))
    unmapped = df[classes.str.strip().eq("")]
    lines.append("UNMAPPED GENOTYPES; denominator=rows")
    items = sorted(unmapped.groupby("genotype_label"), key=lambda x: (-len(x[1]), x[0]))
    for gt, sub in items[:15]:
        bits = [f"{pc}={n}" for pc, n in sub["primary_class"].value_counts().sort_index().items()]
        lines.append(f"  {gt}: rows={len(sub)}; " + ", ".join(bits))
    if len(items) > 15:
        lines.append(f"  + {len(items) - 15} more unmapped genotypes")

    numeric = df[df["primary_class"].eq("ATP_NUMERIC")].copy()
    numeric["atp_value"] = numeric["atp_values"].apply(lambda x: x[0] if x else None)
    lines.append("")
    lines.append("ATP_NUMERIC VALUE DISTRIBUTION; denominator=ATP_NUMERIC rows")
    if len(numeric):
        vals = numeric["atp_value"].dropna().sort_values()
        lines.append(f"min={fmt_num(vals.min())}; median={fmt_num(vals.median())}; max={fmt_num(vals.max())}; OUTLIER rows={numeric['outlier'].sum()}")
        vc = numeric.groupby("atp_value").agg(rows=("atp_value", "size"), docs=(document_key, "nunique") if document_key else ("atp_value", "size")).sort_values(["rows", "atp_value"], ascending=[False, True])
        for val, row in vc.head(30).iterrows():
            lines.append(f"  {fmt_num(val)} uM: rows={int(row['rows'])}; documents={int(row['docs'])}")
        if len(vc) > 30:
            lines.append(f"  + {len(vc) - 30} more values")
    else:
        lines.append("  none")
    for pc in ["MULTI", "ATP_AMBIGUOUS", "ATP_RANGE"]:
        lines.append(f"{pc} rows listed separately: {int(df['primary_class'].eq(pc).sum())}")

    lines.append("")
    if not compound_key or not document_key:
        lines.append("WT-PAIRED CHECK: SKIPPED resolved_compound_id or document_key NOT FOUND")
    else:
        wt_mask = df["genotype_label"].astype(str).str.strip().str.lower().isin(["wt", "wild-type", "wild_type", "wildtype"])
        if not wt_mask.any():
            lines.append("WT-PAIRED CHECK: SKIPPED no WT genotype_label found")
        else:
            wt = df[wt_mask & df[compound_key].notna() & df[document_key].notna()]
            mut = df[~wt_mask & classes.str.strip().ne("") & df[compound_key].notna() & df[document_key].notna()]
            pairs = mut.merge(wt, on=[compound_key, document_key], suffixes=("_mut", "_wt"))
            def stratum(r):
                amb = {"MULTI", "ATP_AMBIGUOUS", "ATP_RANGE"}
                if r["primary_class_mut"] in amb or r["primary_class_wt"] in amb:
                    return "E ambiguous"
                mv, wv = r["atp_values_mut"], r["atp_values_wt"]
                mn, wn = r["primary_class_mut"] == "ATP_NUMERIC", r["primary_class_wt"] == "ATP_NUMERIC"
                if mn and wn and mv == wv and r["setting_flag_mut"] == r["setting_flag_wt"]:
                    return "A same value, same setting flag"
                if mn and wn and mv == wv:
                    return "A2 same value, different setting flag"
                if mn and wn:
                    return "B different values"
                if mn != wn:
                    return "C one-sided"
                return "D unannotated"
            if len(pairs):
                pairs["stratum"] = pairs.apply(stratum, axis=1)
                if assay_id and f"{assay_id}_mut" in pairs.columns:
                    pairs["assay_evidence"] = pairs.apply(lambda r: "assay id unavailable" if pd.isna(r[f"{assay_id}_mut"]) or pd.isna(r[f"{assay_id}_wt"]) else ("same assay id" if r[f"{assay_id}_mut"] == r[f"{assay_id}_wt"] else "different assay id"), axis=1)
                else:
                    pairs["assay_evidence"] = "assay id unavailable"
                lines.append("WT-PAIRED CHECK; matching assay id does not prove identical conditions; differing assay id leaves condition evidence unresolved")
                for cls, sub in sorted(pairs.groupby(f"{class_col}_mut"), key=lambda x: str(x[0])):
                    a_docs = sub[sub["stratum"].eq("A same value, same setting flag")][document_key].nunique()
                    counts = sub["stratum"].value_counts().sort_index().to_dict()
                    lines.append(f"  class={cls}: paired_compounds={sub[compound_key].nunique()}; paired_documents={sub[document_key].nunique()}; stratum_A_docs={a_docs}; counts={counts}")
            else:
                lines.append("WT-PAIRED CHECK: no candidate pairs")

    lines.append("")
    excluded = int(df["primary_class"].isin(["MULTI", "ATP_AMBIGUOUS", "ATP_RANGE"]).sum())
    lines.append(f"COMPOUND-GENOTYPE ATP VALUE VARIATION; excluded ambiguous/range rows={excluded}")
    if compound_key:
        cg = numeric.groupby([compound_key, "genotype_label"])["atp_value"].agg(lambda s: sorted(set(s))).reset_index()
        cg["n_values"] = cg["atp_value"].apply(len)
        lines.append(f"  one value={int(cg['n_values'].eq(1).sum())}; two values={int(cg['n_values'].eq(2).sum())}; three_plus={int(cg['n_values'].ge(3).sum())}")
        for _, r in cg[cg["n_values"].ge(2)].head(25).iterrows():
            lines.append(f"  {r['genotype_label']} {r[compound_key]}: values={[fmt_num(v) for v in r['atp_value']]}")
    else:
        lines.append("  SKIPPED resolved_compound_id NOT FOUND")

    lines.append("")
    lines.append("DETERMINISTIC SAMPLES")
    pools = [
        ("ATP_NUMERIC_OR_MULTI", df[df["primary_class"].isin(["ATP_NUMERIC", "MULTI"])][desc_col], 25),
        ("ATP_OTHER_OR_AT_KM", df[df["primary_class"].isin(["ATP_OTHER", "ATP_AT_KM"])][desc_col], 40),
        ("NO_ATP", df[df["primary_class"].eq("NO_ATP")][desc_col], 25),
        ("CELL", df[df["setting_flag"].eq("CELL")][desc_col], 15),
        ("KM_QUOTED", df[df["primary_class"].isin(["ATP_KM_QUOTED", "ATP_AT_KM"])][desc_col], 15),
        ("REVIEW_FLAGGED", df[df["review_flags"].apply(bool)][desc_col], 15),
    ]
    for name, pool, n in pools:
        vals = [str(x)[:200] for x in evenly_spaced(pool, n)]
        lines.append(f"  {name}: pool_size={pool.nunique(dropna=True)}")
        lines.extend(f"    - {v}" for v in vals)

    lines.append("")
    lines.append("AMBIGUITY SUMMARY")
    for pc in ["MULTI", "ATP_AMBIGUOUS", "ATP_RANGE"]:
        lines.append(f"  {pc}: {int(df['primary_class'].eq(pc).sum())}")
    lines.append(f"  rows with Km-tied numbers: {int(df['km_values'].apply(bool).sum())}")
    lines.append(f"  rows with quoted_km: {int(df['quoted_km'].apply(bool).sum())}")
    flag_counts = {}
    for flags in df["review_flags"]:
        for f in flags:
            flag_counts[f] = flag_counts.get(f, 0) + 1
    lines.append("  review-flagged values top tokens: " + str(sorted(flag_counts.items(), key=lambda x: (-x[1], x[0]))[:5]))
    lines.append("")
    lines.append("WHAT THIS AUDIT DOES NOT ESTABLISH: (1) Rows without an ATP number in this export do not prove ATP was unreported in the source papers; they only mean this table's text field does not carry it. (2) ATP_KM_QUOTED and quoted_km entries are Km values quoted in text, not assay ATP concentrations and not curated literature Km for modeling. (3) Rows run 'at Km' are qualitatively annotated; the assay ATP equals the quoted Km only if the source paper confirms it, so they are not counted as numeric ATP. (4) Equal ATP values, a shared setting flag, or a shared assay id do not prove two rows were measured under identical conditions. (5) Whether Km and Ki can be recovered from this data is a separate simulation gate; this audit only measures how much ATP information exists and where.")
    finish(lines[:440])


if __name__ == "__main__":
    main()
