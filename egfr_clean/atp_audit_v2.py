from pathlib import Path
import ast
import json
import math
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MEAS = ROOT / "modeling_prep_mtl_20261108_204359/measurements_genotype_named.csv"
MAP = ROOT / "egfr_clean/genotype_to_class.csv"
REPORT = ROOT / "egfr_clean/atp_audit_v2_report.txt"

ATP = r"(?i:ATP)"
KM = r"(?i:K\s*m)"
NUMRUN = r"(?<![\d.,])(?P<num>[\d,.]+(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)"
UNIT = r"(?P<unit>(?:nM|uM|µM|μM|mM|M)(?![A-Za-z])|(?i:micromolar|millimolar|nanomolar|molar))"
NU = NUMRUN + r"\s*" + UNIT
BR = r"(?:[\s(),:=~]|(?i:of|at|was|is|concentration|final|approx|approximately)\b)"
REAGS = ["mgcl2", "mg2+", "nacl", "kcl", "edta", "egta", "dtt", "bsa", "dmso", "glycerol", "triton", "hepes", "tris", "mops", "phosphate", "gtp", "peptide", "substrate", "inhibitor", "nadph"]
REAG_RE = re.compile("|".join(re.escape(x) for x in REAGS), re.I)
ATP_RE = re.compile(ATP)
CELL_RE = re.compile(r"cell|ba/f3|proliferation|viability|autophosphorylation", re.I)


def is_empty(x):
    if x is None:
        return True
    try:
        if pd.isna(x):
            return True
    except Exception:
        pass
    return isinstance(x, str) and x.strip().lower() in ("", "none", "null", "nan")


def parse_num(s):
    raw = str(s)
    if raw.endswith((",", ".")):
        raw = raw[:-1]
    exp = ""
    base = raw
    m = re.match(r"^(.+?)([eE][+-]?\d+)$", raw)
    if m:
        base, exp = m.group(1), m.group(2)
    if "," in base:
        if not re.match(r"^\d{1,3}(?:,\d{3})+$", base):
            return None, "NUMBER_FORMAT"
        base = base.replace(",", "")
    elif not re.match(r"^(?:\d+(?:\.\d+)?|\.\d+)$", base):
        return None, "NUMBER_FORMAT"
    return float(base + exp), None


def to_um(num, unit):
    n, flag = parse_num(num)
    if flag:
        return None, flag
    u = unit.replace("µ", "u").replace("μ", "u")
    low = u.lower()
    if unit == "nM" or low == "nanomolar":
        return n / 1000.0, None
    if unit in ("uM", "µM", "μM") or low == "micromolar":
        return n, None
    if unit == "mM" or low == "millimolar":
        return n * 1000.0, None
    if unit == "M" or low == "molar":
        return n * 1000000.0, None
    return None, "UNIT"


def fmt(x):
    return f"{x:g}" if isinstance(x, (int, float)) and math.isfinite(x) else str(x)


def mask(text, spans):
    chars = list(text)
    for a, b in spans:
        for i in range(max(0, a), min(len(chars), b)):
            chars[i] = " "
    return "".join(chars)


def ov(span, spans):
    return any(span[0] < s[1] and s[0] < span[1] for s in spans)


def snip(text, pos, n=40):
    if pos is None or pos < 0:
        return ""
    return re.sub(r"\s+", " ", text[max(0, pos - n):pos + n]).strip()


def km_extract(text):
    pats = [
        rf"{KM}\s+(?:for|of)\s+{ATP}[^\d.]{{0,25}}{NU}",
        rf"{ATP}\s+{KM}[^\d.]{{0,25}}{NU}",
        rf"{NU}\s+{KM}\s+for\s+{ATP}",
    ]
    vals, spans, flags = [], [], []
    for pat in pats:
        for m in re.finditer(pat, text):
            if ov(m.span(), spans):
                continue
            val, fl = to_um(m.group("num"), m.group("unit"))
            if fl:
                flags.append(fl)
                continue
            vals.append(val)
            spans.append(m.span())
    return vals, spans, flags


def at_km(text):
    return bool(re.search(rf"{ATP}\s+at\s+(?:the\s+)?{KM}", text) or re.search(rf"at\s+(?:the\s+|its\s+)?{KM}\s+(?:of|for)\s+{ATP}", text))


def ranges(text):
    out, spans, flags = [], [], []
    pats = [
        rf"(?<![\d.,])(?P<a>[\d,.]+|\.\d+)\s*(?:-|to)\s*(?P<b>[\d,.]+|\.\d+)\s*{UNIT}\s+(?:of\s+)?{ATP}",
        rf"{ATP}{BR}{{0,40}}?(?<![\d.,])(?P<a>[\d,.]+|\.\d+)\s*(?:-|to)\s*(?P<b>[\d,.]+|\.\d+)\s*{UNIT}",
    ]
    for pat in pats:
        for m in re.finditer(pat, text):
            if ov(m.span(), spans):
                continue
            a, fa = to_um(m.group("a"), m.group("unit")); b, fb = to_um(m.group("b"), m.group("unit"))
            if fa or fb:
                flags.extend([x for x in (fa, fb) if x])
                continue
            out.append((a, b, m.span()))
            spans.append(m.span())
    return out, spans, flags


def flags_near(text, span):
    w = text[max(0, span[0] - 40):min(len(text), span[1] + 40)]
    return sorted(set(m.group(0).lower() for m in REAG_RE.finditer(w)))


def singles(text, range_spans):
    vals, used, flags = [], [], []
    for a in ATP_RE.finditer(text):
        a0, a1 = a.span()
        chosen = None
        before = text[max(0, a0 - 80):a0]
        bms = list(re.finditer(rf"{NU}\s*(?:of\s*)?$", before))
        if bms:
            m = bms[-1]
            span = (max(0, a0 - 80) + m.start(), max(0, a0 - 80) + m.end())
            chosen = (m, span)
        if chosen is None:
            after = text[a1:a1 + 100]
            fm = re.match(rf"{BR}{{0,40}}?{NU}", after)
            if fm:
                span = (a1 + fm.start("num"), a1 + fm.end("unit"))
                tail = text[span[1]:span[1] + 20].lstrip()
                if not REAG_RE.match(tail):
                    chosen = (fm, span)
        if chosen is None:
            around = text[max(0, a0 - 30):min(len(text), a1 + 60)]
            bad = re.search(r"(?<![\d.,])\d+,\d{1,2}(?!\d)", around)
            if bad:
                flags.append("NUMBER_FORMAT")
            continue
        m, span = chosen
        if ov(span, range_spans) or ov(span, used):
            continue
        val, fl = to_um(m.group("num"), m.group("unit"))
        if fl:
            flags.append(fl)
            continue
        f = flags_near(text, span)
        if val < 0.01 or val > 10000:
            f.append("OUTLIER")
        vals.append({"value": val, "span": span, "flags": sorted(set(f))})
        used.append(span)
    return vals, flags


def classify(text):
    if is_empty(text):
        return {"primary": "NO_TEXT", "values": [], "ranges": [], "km": [], "quoted": [], "flags": [], "snippet": "", "setting": "ENZYME_OR_UNKNOWN"}
    t = str(text)
    kmv, ksp, kf = km_extract(t)
    ak = at_km(t)
    mt = mask(t, ksp)
    rng, rsp, rf = ranges(mt)
    vals, vf = singles(mt, rsp)
    flags = sorted(set(kf + rf + vf + [f for v in vals for f in v["flags"]]))
    if ak and vals:
        flags.append("AT_KM_AND_NUMERIC")
    distinct = sorted(set(v["value"] for v in vals))
    has_atp = bool(ATP_RE.search(t))
    if rng and vals:
        primary = "ATP_AMBIGUOUS"
    elif len(distinct) >= 2:
        primary = "MULTI"
    elif len(vals) == 1:
        primary = "ATP_NUMERIC"
    elif rng:
        primary = "ATP_RANGE"
    elif ak:
        primary = "ATP_AT_KM"
    elif kmv:
        primary = "ATP_KM_QUOTED"
    elif has_atp:
        primary = "ATP_OTHER"
    else:
        primary = "NO_ATP"
    first = vals[0]["span"][0] if vals else (ATP_RE.search(t).start() if has_atp else -1)
    return {"primary": primary, "values": vals, "ranges": rng, "km": kmv, "quoted": kmv[:] if ak and kmv else [], "flags": sorted(set(flags)), "snippet": snip(t, first), "setting": "CELL" if CELL_RE.search(t) else "ENZYME_OR_UNKNOWN"}


TESTS = [
    ("10 uM ATP", "ATP_NUMERIC", [10], [], []), ("10 uM ATP.", "ATP_NUMERIC", [10], [], []), ("10uM ATP", "ATP_NUMERIC", [10], [], []), ("ATP=10uM", "ATP_NUMERIC", [10], [], []),
    ("ATP: 1mM", "ATP_NUMERIC", [1000], [], []), ("ATP (1 mM)", "ATP_NUMERIC", [1000], [], []), ("ATP concentration of 100 µM", "ATP_NUMERIC", [100], [], []),
    ("at 1 mM ATP", "ATP_NUMERIC", [1000], [], []), ("100 micromolar ATP", "ATP_NUMERIC", [100], [], []), ("2 millimolar ATP", "ATP_NUMERIC", [2000], [], []),
    ("500 nanomolar ATP", "ATP_NUMERIC", [0.5], [], []), (".5 uM ATP", "ATP_NUMERIC", [0.5], [], []), ("0.5 mM ATP", "ATP_NUMERIC", [500], [], []),
    ("10.5 uM ATP", "ATP_NUMERIC", [10.5], [], []), ("1,500 uM ATP", "ATP_NUMERIC", [1500], [], []), ("ATP 2,000 uM", "ATP_NUMERIC", [2000], [], []),
    ("1,5 mM ATP", "ATP_OTHER", [], [], ["NUMBER_FORMAT"]), ("1,50 mM ATP", "ATP_OTHER", [], [], ["NUMBER_FORMAT"]),
    ("5 mM MgCl2 and 10 uM ATP", "ATP_NUMERIC", [10], [], ["mgcl2"]), ("10 uM ATP, 5 mM MgCl2", "ATP_NUMERIC", [10], [], ["mgcl2"]), ("ATP, 5 mM MgCl2", "ATP_OTHER", [], [], []),
    ("Km for ATP of 79 uM; assay run at 10 uM ATP", "ATP_NUMERIC", [10], [79], []), ("ATP Km of 15 uM", "ATP_KM_QUOTED", [], [15], []), ("at the Km of ATP (50 uM)", "ATP_AT_KM", [], [50], []),
    ("ATP at Km", "ATP_AT_KM", [], [], []), ("ATP at Km; assay used 10 uM ATP", "ATP_NUMERIC", [10], [], ["AT_KM_AND_NUMERIC"]), ("saturating ATP", "ATP_OTHER", [], [], []),
    ("10-100 uM ATP", "ATP_RANGE", [], [], []), ("1e-3 M ATP", "ATP_NUMERIC", [1000], [], []), ("1 mM atp", "ATP_NUMERIC", [1000], [], []),
    ("10 uM ATP and 50 uM ATP", "MULTI", [10, 50], [], []), ("peptide Km 15 uM, 50 uM ATP", "ATP_NUMERIC", [50], [], []), ("5 mM ATP", "ATP_NUMERIC", [5000], [], []),
    ("Inhibition of EGFR L858R mutant using poly(Glu,Tyr) as substrate assessed as [33P-gamma]-ATP incorporation after 60 mins", "ATP_OTHER", [], [], []), ("", "NO_TEXT", [], [], []), ("kinase activity measured in vitro", "NO_ATP", [], [], []),
]


def run_tests():
    fails = []
    for txt, pc, vals, kmv, flags in TESTS:
        r = classify(txt)
        got_vals = sorted(round(v["value"], 10) for v in r["values"])
        got_km = sorted(round(x, 10) for x in r["km"])
        if r["primary"] != pc or got_vals != vals or got_km != kmv or any(f not in r["flags"] for f in flags):
            fails.append((txt, (pc, vals, kmv, flags), (r["primary"], got_vals, got_km, r["flags"])))
    return fails


def parse_meta(x):
    if is_empty(x):
        return None, "EMPTY"
    try:
        return json.loads(str(x)), "OK"
    except Exception:
        try:
            return ast.literal_eval(str(x)), "OK"
        except Exception:
            return None, "PARSE_FAIL"


def raw_um(s):
    if is_empty(s):
        return None
    m = re.fullmatch(rf"\s*{NU}\s*", str(s))
    if not m:
        return None
    v, fl = to_um(m.group("num"), m.group("unit"))
    return None if fl else v


def pct(n, d):
    return f"{100*n/d:.1f}%" if d else "0.0%"


def add_counts(lines, title, counts, denom):
    lines.append(title + f"; denominator={denom}")
    for k, v in sorted(counts.items(), key=lambda x: (-x[1], str(x[0]))):
        lines.append(f"  {k}: {v} ({pct(v, denom)})")


def sample_texts(items, n):
    vals = sorted(set(str(x) for x in items if not is_empty(x)))
    if len(vals) <= n:
        return vals
    return [vals[round(i * (len(vals) - 1) / (n - 1))] for i in range(n)]


def write(lines):
    text = "\n".join(lines[:445]) + "\n"
    REPORT.write_text(text)
    print(text, end="")


def main():
    lines = ["ATP AUDIT V2 REPORT", ""]
    header = pd.read_csv(MEAS, nrows=0)
    cols = list(header.columns)
    lines.append("COLUMNS")
    lines.extend(f"  {c}" for c in cols)
    req = ["endpoint", "relation", "value_nM", "genotype_label", "condition_metadata", "resolved_compound_id", "document_key"]
    for c in req:
        if c not in cols:
            lines.append(f"REQUIRED COLUMN MISSING: {c}")
            write(lines)
            return
    for c in ["source_db", "assay_format", "measurement_key"]:
        lines.append(f"optional {c}: {c if c in cols else 'NOT FOUND'}")
    fails = run_tests()
    if fails:
        for txt, exp, got in fails:
            print(f"TEST FAILED {txt!r}\n  expected={exp}\n  actual={got}")
        return

    df = pd.read_csv(MEAS, low_memory=False)
    lines.append("")
    df = df[df.endpoint.eq("IC50")]; lines.append(f"rows after endpoint == IC50: {len(df)}")
    df = df[df.relation.eq("=")]; lines.append(f"rows after relation == =: {len(df)}")
    df["value_nM"] = pd.to_numeric(df["value_nM"], errors="coerce")
    df = df[df.value_nM.gt(0)]; lines.append(f"rows after value_nM numeric and > 0: {len(df)}")
    df = df[df.genotype_label.ne("AMBIGUOUS_PANEL")]; lines.append(f"rows after genotype_label != AMBIGUOUS_PANEL: {len(df)}")
    cmap = pd.read_csv(MAP, keep_default_na=False)
    dups = sorted(cmap.loc[cmap.genotype_label.duplicated(), "genotype_label"].unique())
    if dups:
        lines.append("DUPLICATED genotype_label IN MAPPING: " + ", ".join(dups)); write(lines); return
    class_col = "class"
    if "class" in df.columns:
        cmap = cmap.rename(columns={"class": "class_map"}); class_col = "class_map"; lines.append("mapping class renamed to class_map")
    df = df.merge(cmap, on="genotype_label", how="left", validate="m:1")
    lines.append(f"merged row count: {len(df)}")
    lines.append(f"blank-class rows: {df[class_col].fillna('').astype(str).str.strip().eq('').sum()}")

    parsed = df.condition_metadata.apply(parse_meta)
    df["_meta"] = parsed.apply(lambda x: x[0])
    df["parse_status"] = parsed.apply(lambda x: x[1])
    dicts = df._meta.apply(lambda x: x if isinstance(x, dict) else {})
    for k in ["assay_description", "assay_chembl_id", "bao_label", "atp_raw", "atp_conc_nM"]:
        df[k] = dicts.apply(lambda d: d.get(k, None))
    df["text_class_seed"] = df.assay_description.apply(lambda x: "NO_TEXT" if is_empty(x) else "HAS_TEXT")
    no_text = df.text_class_seed.eq("NO_TEXT")
    lines.append(f"rows with parsed dict but no assay_description: {int(no_text.sum())}")
    if "source_db" in df.columns:
        lines.append("no assay_description by source_db: " + str(df[no_text].source_db.value_counts(dropna=False).sort_index().to_dict()))
    df["up_raw_text"] = df.atp_raw.where(~df.atp_raw.apply(is_empty), "")
    df["up_raw_um"] = df.up_raw_text.apply(raw_um)
    def up_group(x):
        if is_empty(x): return "UP_EMPTY"
        try:
            v = float(x)
            return "UP_NUMERIC" if math.isfinite(v) and v > 0 else "UP_CODE"
        except Exception:
            return "UP_CODE"
    df["up_group"] = df.atp_conc_nM.apply(up_group)
    df["up_um"] = df.atp_conc_nM.apply(lambda x: float(x)/1000 if up_group(x)=="UP_NUMERIC" else None)
    lines.append("UP_CODE strings: " + str(df[df.up_group.eq("UP_CODE")].atp_conc_nM.astype(str).value_counts().sort_index().to_dict()))
    raw_counts = df[df.up_raw_text.ne("")].up_raw_text.astype(str).value_counts().sort_index()
    lines.append("UP_RAW_TEXT distinct values, cap 60")
    for k, v in raw_counts.head(60).items():
        lines.append(f"  {k}: {v}")
    if len(raw_counts) > 60: lines.append(f"  + {len(raw_counts)-60} more")

    ext = df.assay_description.apply(classify)
    df["primary"] = ext.apply(lambda r: "NO_TEXT" if is_empty(r) else r["primary"])
    df["values"] = ext.apply(lambda r: r["values"])
    df["regex_um"] = df.apply(lambda r: r["values"][0]["value"] if r.primary=="ATP_NUMERIC" and r["values"] else None, axis=1)
    df["ranges"] = ext.apply(lambda r: r["ranges"])
    df["km_values"] = ext.apply(lambda r: r["km"])
    df["quoted_km"] = ext.apply(lambda r: r["quoted"])
    df["flags"] = ext.apply(lambda r: r["flags"])
    df["snippet"] = ext.apply(lambda r: r["snippet"])
    df["setting_text"] = ext.apply(lambda r: r["setting"])

    lines.append("")
    add_counts(lines, "PRIMARY CLASS BY ROW", df.primary.value_counts().to_dict(), len(df))
    df["assay_unit"] = df.assay_chembl_id.where(~df.assay_chembl_id.apply(is_empty), df.assay_description.fillna("").astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip())
    add_counts(lines, "PRIMARY CLASS BY UNIQUE ASSAY; key=assay_chembl_id else normalized description", df.groupby("primary").assay_unit.nunique().to_dict(), df.assay_unit.nunique())
    lines.append(f"assays carrying >1 class: {int(df.groupby('assay_unit').primary.nunique().gt(1).sum())}")
    add_counts(lines, "PRIMARY CLASS BY DOCUMENT; key=document_key", df.groupby("primary").document_key.nunique().to_dict(), df.document_key.nunique())
    lines.append(f"documents carrying >1 class: {int(df.groupby('document_key').primary.nunique().gt(1).sum())}")

    lines.append("")
    lines.append("CLASS AND GENOTYPE SUMMARY; denominator=rows")
    for cls, sub in sorted(df.assign(_c=df[class_col].fillna("").astype(str)).groupby("_c"), key=lambda x:(-len(x[1]), x[0])):
        lines.append(f"  class={cls!r}: rows={len(sub)}; {sub.primary.value_counts().sort_index().to_dict()}")
    for gt, sub in sorted(df[df[class_col].fillna("").astype(str).str.strip().ne("")].groupby("genotype_label"), key=lambda x:(-len(x[1]), x[0])):
        lines.append(f"  mapped {gt}: rows={len(sub)}; {sub.primary.value_counts().sort_index().to_dict()}")
    unm = sorted(df[df[class_col].fillna("").astype(str).str.strip().eq("")].groupby("genotype_label"), key=lambda x:(-len(x[1]), x[0]))
    for gt, sub in unm[:15]: lines.append(f"  unmapped {gt}: rows={len(sub)}; {sub.primary.value_counts().sort_index().to_dict()}")
    if len(unm) > 15: lines.append(f"  + {len(unm)-15} more unmapped genotypes")

    num = df[df.primary.eq("ATP_NUMERIC")].copy()
    lines.append("")
    lines.append("ATP_NUMERIC VALUE DISTRIBUTION; denominator=ATP_NUMERIC rows")
    if len(num):
        vals = sorted(v for v in num.regex_um if v is not None)
        med = vals[len(vals)//2] if len(vals)%2 else (vals[len(vals)//2-1]+vals[len(vals)//2])/2
        lines.append(f"min={fmt(min(vals))}; median={fmt(med)}; max={fmt(max(vals))}; OUTLIER rows={int(df['flags'].apply(lambda x:'OUTLIER' in x).sum())}")
        vc = num.groupby("regex_um").agg(rows=("regex_um","size"), docs=("document_key","nunique")).sort_values(["rows","regex_um"], ascending=[False, True])
        for val, row in vc.head(30).iterrows(): lines.append(f"  {fmt(val)} uM: rows={int(row.rows)}; documents={int(row.docs)}")
        if len(vc)>30: lines.append(f"  + {len(vc)-30} more values")
    for pc in ["MULTI","ATP_AMBIGUOUS","ATP_RANGE"]: lines.append(f"{pc} rows: {int(df.primary.eq(pc).sum())}")

    lines.append("")
    df["regex_group"] = df.primary.map(lambda x: "REGEX_NUMERIC" if x=="ATP_NUMERIC" else ("REGEX_QUARANTINED" if x in ["MULTI","ATP_AMBIGUOUS","ATP_RANGE"] else "REGEX_NONE"))
    lines.append("UPSTREAM COMPARISON; denominator=parsed dict rows")
    lines.append(str(pd.crosstab(df.regex_group, df.up_group).to_dict()))
    lines.append("atp_raw nonempty by regex group: " + str(pd.crosstab(df.regex_group, df.up_raw_text.ne("")).to_dict()))
    both = df[df.regex_um.notna() & df.up_um.notna()]
    agree = both.apply(lambda r: abs(r.regex_um-r.up_um)/max(r.regex_um,r.up_um) <= 0.01, axis=1) if len(both) else pd.Series([], dtype=bool)
    lines.append(f"regex/upstream numeric both={len(both)}; agree within 1%={int(agree.sum()) if len(both) else 0}")
    for _, r in both[~agree].head(25).iterrows(): lines.append(f"  DISAGREE {r.assay_chembl_id}: regex={fmt(r.regex_um)} upstream={fmt(r.up_um)}; {str(r.snippet)[:150]}")
    lines.append(f"regex-found-but-upstream-empty: {int(df.regex_um.notna().sum() - both.shape[0])}")
    lines.append(f"upstream-numeric-but-regex-none: {int((df.up_um.notna() & df.regex_um.isna()).sum())}")
    conflict = df.regex_um.notna() & df.up_um.notna() & ~df.index.isin(both[agree].index if len(both) else [])
    cand_num = df.regex_um.notna() | df.up_um.notna()
    lines.append(f"CANDIDATE coverage (regex or upstream, unvalidated): rows={int(cand_num.sum())}; OUTLIER={int(df['flags'].apply(lambda x:'OUTLIER' in x).sum())}; CONFLICT={int(conflict.sum())}; UP_CODE={int(df.up_group.eq('UP_CODE').sum())}; any_review_flag={int(df['flags'].apply(bool).sum())}")

    def pair_report(mode):
        wt = df.genotype_label.astype(str).str.strip().str.lower().isin(["wt","wild-type","wild_type","wildtype"])
        mut = df[~wt & df[class_col].fillna("").astype(str).str.strip().ne("")]
        pairs = mut.merge(df[wt], on=["resolved_compound_id","document_key"], suffixes=("_m","_w"))
        if mode == "regex":
            mv, wv = "regex_um_m", "regex_um_w"
        else:
            pairs["cand_m"] = pairs.regex_um_m.where(pairs.regex_um_m.notna(), pairs.up_um_m)
            pairs["cand_w"] = pairs.regex_um_w.where(pairs.regex_um_w.notna(), pairs.up_um_w)
            mv, wv = "cand_m", "cand_w"
        def strat(r):
            bad = {"MULTI","ATP_AMBIGUOUS","ATP_RANGE"}
            if r.primary_m in bad or r.primary_w in bad or "AT_KM_AND_NUMERIC" in r.flags_m or "AT_KM_AND_NUMERIC" in r.flags_w or (mode!="regex" and (pd.notna(r.regex_um_m) and pd.notna(r.up_um_m) and abs(r.regex_um_m-r.up_um_m)/max(r.regex_um_m,r.up_um_m)>0.01 or pd.notna(r.regex_um_w) and pd.notna(r.up_um_w) and abs(r.regex_um_w-r.up_um_w)/max(r.regex_um_w,r.up_um_w)>0.01)):
                return "E ambiguous"
            mn, wn = pd.notna(r[mv]), pd.notna(r[wv])
            if mn and wn and abs(r[mv]-r[wv])/max(r[mv],r[wv]) <= .01:
                fm, fw = str(r.get("assay_format_m", "")).lower(), str(r.get("assay_format_w", "")).lower()
                return "A same value, formats confirmed" if fm==fw and fm in ["biochemical","cellular"] else "A2 same value, formats not confirmed"
            if mn and wn: return "B different values"
            if mn != wn: return "C one-sided"
            return "D unannotated"
        lines.append(f"WT-PAIRED CHECK {mode}; assay id evidence is not rejection; denominator=candidate pairs")
        if len(pairs)==0: lines.append("  no candidate pairs"); return
        pairs["stratum"] = pairs.apply(strat, axis=1)
        for cls, sub in sorted(pairs.groupby(f"{class_col}_m"), key=lambda x:str(x[0])):
            lines.append(f"  class={cls}: compounds={sub.resolved_compound_id.nunique()}; docs={sub.document_key.nunique()}; A_docs={sub[sub.stratum.eq('A same value, formats confirmed')].document_key.nunique()}; {sub.stratum.value_counts().sort_index().to_dict()}")
        for cls in ["T790M-like-3S","T790M-like-3R"]:
            docs = sorted(pairs[(pairs[f"{class_col}_m"].eq(cls)) & pairs.stratum.eq("A same value, formats confirmed")].document_key.dropna().unique())[:40]
            lines.append(f"  stratum-A document_keys {cls}: {docs}")
    lines.append("")
    pair_report("regex"); pair_report("candidate")

    lines.append("")
    lines.append("DOCUMENTS WITH NUMERIC ATP BY CLASS; denominator=documents")
    for cls, sub in sorted(df.groupby(class_col), key=lambda x:str(x[0])):
        lines.append(f"  {cls!r}: regex_docs={sub[sub.regex_um.notna()].document_key.nunique()}; candidate_docs={sub[cand_num.loc[sub.index]].document_key.nunique()}; OUTLIER={sub['flags'].apply(lambda x:'OUTLIER' in x).sum()}; flagged={sub['flags'].apply(bool).sum()}")

    lines.append("")
    lines.append(f"COMPOUND-GENOTYPE VALUE VARIATION; excluded ambiguous/range={int(df.primary.isin(['MULTI','ATP_AMBIGUOUS','ATP_RANGE']).sum())}")
    cg = num.groupby(["resolved_compound_id","genotype_label"]).regex_um.agg(lambda s: sorted(set(s))).reset_index()
    cg["n"] = cg.regex_um.apply(len)
    lines.append(f"one={int(cg.n.eq(1).sum())}; two={int(cg.n.eq(2).sum())}; three_plus={int(cg.n.ge(3).sum())}")
    for _, r in cg[cg.n.ge(2)].head(25).iterrows(): lines.append(f"  {r.genotype_label} {r.resolved_compound_id}: {[fmt(v) for v in r.regex_um]}")

    lines.append("")
    lines.append("DETERMINISTIC SAMPLES")
    pools = [("ATP_NUMERIC_OR_MULTI", df[df.primary.isin(["ATP_NUMERIC","MULTI"])].assay_description, 25), ("ATP_OTHER_OR_AT_KM", df[df.primary.isin(["ATP_OTHER","ATP_AT_KM"])].assay_description, 40), ("NO_ATP", df[df.primary.eq("NO_ATP")].assay_description, 25), ("CELL", df[df.setting_text.eq("CELL")].assay_description, 15), ("KM_QUOTED", df[df.primary.isin(["ATP_KM_QUOTED","ATP_AT_KM"])].assay_description, 15), ("REVIEW_FLAGGED", df[df['flags'].apply(bool)].assay_description, 15), ("OUTLIER", df[df['flags'].apply(lambda x:'OUTLIER' in x)].assay_description, 15)]
    for name, pool, n in pools:
        lines.append(f"  {name}: pool_size={pool.nunique(dropna=True)}")
        for t in sample_texts(pool, n): lines.append("    - " + t[:200])

    lines.append("")
    lines.append("AMBIGUITY SUMMARY")
    for pc in ["MULTI","ATP_AMBIGUOUS","ATP_RANGE"]: lines.append(f"  {pc}: {int(df.primary.eq(pc).sum())}")
    lines.append(f"  Km-tied rows={int(df.km_values.apply(bool).sum())}; quoted_km rows={int(df.quoted_km.apply(bool).sum())}; NUMBER_FORMAT rows={int(df['flags'].apply(lambda x:'NUMBER_FORMAT' in x).sum())}; AT_KM_AND_NUMERIC rows={int(df['flags'].apply(lambda x:'AT_KM_AND_NUMERIC' in x).sum())}; PARSE_FAIL rows={int(df.parse_status.eq('PARSE_FAIL').sum())}")
    fc = {}
    for fs in df["flags"]:
        for f in fs: fc[f] = fc.get(f,0)+1
    lines.append("  review flag top5: " + str(sorted(fc.items(), key=lambda x:(-x[1], x[0]))[:5]))
    lines.append("")
    lines.append("WHAT THIS AUDIT DOES NOT ESTABLISH: (1) Rows without an ATP number in this export do not prove ATP was unreported in the source papers. (2) ATP_KM_QUOTED, quoted_km and UP_CODE entries are not assay ATP concentrations. (3) Rows run 'at Km' are qualitative; they are not counted as numeric ATP. (4) Equal ATP values, a shared assay_format or a shared assay id do not prove identical conditions. (5) Patent rows carry no assay text in this export, so their absence from ATP counts says nothing about the patents. (6) CANDIDATE coverage includes unvalidated upstream numbers and is not validated ATP coverage. (7) Whether Km and Ki can be recovered is a separate simulation gate.")
    write(lines)


if __name__ == "__main__":
    main()
