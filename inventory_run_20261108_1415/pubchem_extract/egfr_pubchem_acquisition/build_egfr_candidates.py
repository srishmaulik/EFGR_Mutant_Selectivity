#!/usr/bin/env python3
"""
EGFR public-data acquisition: deterministic candidate-combination builder.

Acquires nothing at runtime: it reads 262 raw PubChem BioAssay JSON records
(already downloaded into raw_assays/ via https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/{AID}/JSON
on 2026-11-08) plus two mapping CSVs, and writes:
  outputs/rows_v2.csv            one row per deduplicated numeric EGFR IC50 measurement
  outputs/candidate_pairs_v2.csv candidate COMBINATIONS of a reference row and a
                                 mutation-construct row (same substance, same cited
                                 patent document). These are NOT new measurements,
                                 NOT new labels, and NOT training examples.
  outputs/stage_counts.json      per-stage counters (see counter semantics below)
  outputs/inputs_manifest.csv    sha256 of every input file

RULE (conservative, fully deterministic):
  A candidate combination pairs a (reference row, construct row) couplet where BOTH rows:
    - come from the SAME substance (SID) in assays citing the SAME patent document
      (raw xref patent identifiers; a document identifier is NOT a patent family;
       assays without a patent citation group by AID);
    - are numeric rows whose value TID is the IC50 endpoint (per-TID endpoint naming;
      "PubChem Standard Value" rows follow the record Standard Type);
    - carry NO bound qualifier (">"/"<" rows stay in rows_v2.csv, never qualify;
      absence of a qualifier means no bound was recorded, NOT that the value is exact);
    - reference row: per-row target string has NO construct bracket
      (unbracketed "Epidermal growth factor receptor" = depositor WT-PUTATIVE;
       primary-source WT confirmation is NOT established);
    - construct row: bracket parses as point mutation(s) and/or insertion.
      Deletion-range notations (e.g. del746-750 as deposited segments) and mixed
      deletion-range+point strings are flagged via construct_note and do NOT
      establish a clinical genotype; truncations never qualify;
    - neither row's assay has bin language detected in its raw text
      (state "detected:<pattern>" or "not_detected"; "not_detected" means no bin
       language was found in name/description/comment/protocol - it does NOT
       establish the assay is not binned; text-detection sensitivity is unknown).

COUNTER SEMANTICS (stage_counts.json):
  S3_pair_attempts_blocked_censored = number of (reference, construct) pair attempts
      where at least one side carried a bound qualifier (pair-level).
  S3_censored_row_sides = row-side increments within those attempts (one or two per
      attempt). It is NOT a pair count.
  S3_pairs_same_assay / S3_pairs_cross_assay split the surviving combinations;
      same-assay does NOT certify same experimental context (context mixing exists
      in the source records, e.g. enzymatic and cellular values under one assay title).
  S3_pairs_multi_ref_context = combinations whose (substance, patent document) has
      more than one distinct unbracketed-EGFR reference value. These are preserved
      and flagged, never collapsed by minimum or any preference; no comparison rule
      has been chosen, so they carry no training label.

Re-run:  python3 build_egfr_candidates.py     (from this directory, python3 stdlib only)
Verify:  compare sha256 of outputs against the values printed at the end of the run.
"""
import csv, json, glob, hashlib, collections, re, os, sys

BASE = os.path.dirname(os.path.abspath(__file__))
AIDS_DIR = os.path.join(BASE, "raw_assays")
STRUCTS = os.path.join(BASE, "pubchem_sid_structures_v2.csv")
MANIFEST = os.path.join(BASE, "pubchem_nonchembl_manifest_v2.csv")
OUT = os.path.join(BASE, "outputs")
os.makedirs(OUT, exist_ok=True)

ENDPOINTS_OK = {"IC50"}
ENDPOINT_VOCAB = {"IC50", "Ki", "Kd", "EC50", "AC50", "Potency"}
UNIT_NM = {5: 1000.0, 6: 1.0}   # 5=uM, 6=nM per ftp.ncbi.nlm.nih.gov/pubchem/specifications/pubchem.asn
POINT = re.compile(r"^[A-Z]\d+[A-Z]+$")
RANGE = re.compile(r"^\d+-\d+$")

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def construct_class(bracket):
    if bracket is None:
        return "reference_unbracketed"
    toks = bracket.split(",")
    if all(RANGE.match(t) for t in toks):
        return "truncation_single_range" if len(toks) == 1 else "deletion_range_notation"
    if any(POINT.match(t) for t in toks) or "ins" in bracket:
        return "mutation_construct"
    return "other_construct"

def main():
    counts = collections.Counter()
    # S0: input hashes
    with open(os.path.join(OUT, "inputs_manifest.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "sha256"])
        for p in sorted(glob.glob(os.path.join(AIDS_DIR, "*.json"))) + [STRUCTS, MANIFEST]:
            w.writerow([os.path.basename(p), sha256_file(p)])
            counts["input_files"] += 1

    s2c = {}
    for r in csv.DictReader(open(STRUCTS)):
        s2c[r.get("sid")] = (r.get("cid"), r.get("inchikey"), r.get("smiles"))
    man = {r["aid"]: r for r in csv.DictReader(open(MANIFEST))}
    # v2 repair: patent identifiers from the RAW assay xref fields (manifest missed some,
    # e.g. WO2022090481 on AIDs 1806436/1806437). Group key = ALL cited patent IDs sorted;
    # a document identifier is not a patent family - cross-citation ambiguity preserved.
    RAW_PATENTS = {}
    for fp in sorted(glob.glob(os.path.join(AIDS_DIR, "*.json"))):
        aid = fp.split("aid_")[1].split(".")[0]
        jj = json.load(open(fp))
        rr = jj.get("PC_AssaySubmit") or jj.get("PC_AssayContainer") or {}
        xrefs = rr.get("assay", {}).get("descr", {}).get("xref", []) or []
        pats = sorted({x["xref"]["patent"] for x in xrefs
                       if isinstance(x, dict) and "patent" in x.get("xref", {})})
        if pats:
            RAW_PATENTS[aid] = "|".join(pats)
            if len(pats) > 1:
                counts["S0_multi_patent_assays"] += 1
        mp = man.get(aid, {}).get("patents") or ""
        if set(pats) != ({mp} if mp else set()):
            counts["S0_patent_manifest_mismatch"] += 1
    # v2 repair: bin-legend status derived from RAW assay text (name+description+comment+
    # protocol), never from the old selection file. State is evidence-based per assay:
    # "detected:<pattern>" or "not_detected" (text inspected, no bin language found).
    BIN_PAT = re.compile(r"(\bbin(?:s|ned|ning)?\b|\blegend\b|\+\+\+|\bactivity ranges?\b"
                         r"|\bIC50 ranges?\b|\bdistribution of (?:IC50|activity|inhibition)|\bsingle[- ]point\b)", re.I)
    binflag = {}
    for fp in sorted(glob.glob(os.path.join(AIDS_DIR, "*.json"))):
        aid = fp.split("aid_")[1].split(".")[0]
        jj = json.load(open(fp))
        rr = jj.get("PC_AssaySubmit") or jj.get("PC_AssayContainer") or {}
        dd = rr.get("assay", {}).get("descr", {})
        txt = " ".join(str(dd.get(k, "")) for k in ("name", "description", "comment", "protocol"))
        m = BIN_PAT.search(txt)
        binflag[aid] = ("detected:" + m.group(0)[:24]) if m else "not_detected"
        counts["S0_bin_" + ("detected" if m else "not_detected")] += 1

    # S1: rows from raw records
    rows = []
    for fp in sorted(glob.glob(os.path.join(AIDS_DIR, "*.json"))):
        aid = fp.split("aid_")[1].split(".")[0]
        j = json.load(open(fp))
        root = j.get("PC_AssaySubmit") or j.get("PC_AssayContainer") or {}
        descr = root.get("assay", {}).get("descr", {})
        tidinfo = {t.get("tid"): t for t in descr.get("results", [])}
        for rec in root.get("data", []):
            counts["S1_records"] += 1
            d = {t.get("tid"): t.get("value", {}) for t in rec.get("data", [])}
            std_type = next((v.get("sval") for t, v in d.items()
                             if tidinfo.get(t, {}).get("name") == "Standard Type"), None)
            tgt = next((v.get("sval") for v in d.values()
                        if "rowth factor receptor" in str(v.get("sval", ""))), None)
            for tid, v in d.items():
                fv = v.get("fval", v.get("ival"))
                if fv is None:
                    continue
                unit = tidinfo.get(tid, {}).get("unit")
                if unit not in UNIT_NM:
                    continue
                # v2 repair: endpoint from the value TID's OWN result-type name when it is a
                # recognized endpoint (fixes e.g. AID 1795632 where Ki and IC50 value TIDs
                # coexist under one record-level Standard Type); "PubChem Standard Value"
                # follows the record Standard Type.
                tid_name = (tidinfo.get(tid, {}) or {}).get("name", "")
                if tid_name in ENDPOINT_VOCAB:
                    row_endpoint = tid_name
                elif tid_name == "PubChem Standard Value":
                    row_endpoint = std_type or "?"
                else:
                    row_endpoint = std_type or "?"
                    counts["S1_endpoint_fallback_stdtype"] += 1
                q = d.get(tid - 1, {}).get("sval")
                q = q if q in (">", "<") else "NONE"
                nm = round(float(fv) * UNIT_NM[unit], 6)
                rows.append({
                    "aid": aid, "sid": str(rec.get("sid")), "endpoint": row_endpoint,
                    "value_nM": nm, "bound_qualifier": q, "target_string": tgt or "",
                    "unit_code": unit})
                counts["S1_numeric_rows"] += 1

    # S2: filters with reasons
    kept = []
    for r in rows:
        if r["endpoint"] not in ENDPOINTS_OK:
            counts["S2_drop_endpoint"] += 1; continue
        if not r["target_string"].startswith("Epidermal growth factor receptor"):
            counts["S2_drop_offtarget"] += 1; continue
        b = r["target_string"].split("[", 1)[1].rstrip("]") if "[" in r["target_string"] else None
        r["construct_class"] = construct_class(b)
        if b and any(RANGE.match(t) for t in b.split(",")) and r["construct_class"] == "mutation_construct":
            r["construct_note"] = ("contains depositor deletion-range segment(s); deletion identity/coordinates "
                                   "not verified against sequence - not a confirmed clinical genotype")
        else:
            r["construct_note"] = ""
        r["arm"] = b if b is not None else "REF"
        cid = s2c.get(r["sid"], (None,))[0]
        r["cid"] = cid or ""
        if not cid:
            counts["S2_drop_no_cid"] += 1; continue
        r["patent_group"] = RAW_PATENTS.get(r["aid"]) or ("AID:" + r["aid"])
        r["bin_legend_assay"] = binflag.get(r["aid"], "not_detected")
        kept.append(r)
        counts["S2_kept_rows"] += 1
    # dedupe identical rows (same assay/sid/target/value after unit normalization)
    seen = set(); dedup = []
    for r in kept:
        k = (r["aid"], r["sid"], r["target_string"], r["value_nM"])
        if k in seen:
            counts["S2_drop_unit_dup"] += 1; continue
        seen.add(k); dedup.append(r)
    counts["S2_deduped_rows"] = len(dedup)

    with open(os.path.join(OUT, "rows_v2.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dedup[0].keys())); w.writeheader()
        w.writerows(dedup)

    # S3: qualifying pairs (same SID, same patent_group, REF + mutation_construct,
    #     both unbounded, qualifying assay not bin-legend)
    by_sg = collections.defaultdict(lambda: {"REF": [], "mut": []})
    for r in dedup:
        if r["construct_class"] == "reference_unbracketed":
            by_sg[(r["sid"], r["patent_group"])]["REF"].append(r)
        elif r["construct_class"] == "mutation_construct":
            by_sg[(r["sid"], r["patent_group"])]["mut"].append(r)
    pairs = []
    for (sid, g), d in by_sg.items():
        for ref in d["REF"]:
            for mut in d["mut"]:
                if ref["bound_qualifier"] != "NONE" or mut["bound_qualifier"] != "NONE":
                    counts["S3_pair_attempts_blocked_censored"] += 1   # one per (ref, mut) pair attempt
                    for row in (ref, mut):
                        if row["bound_qualifier"] != "NONE":
                            counts["S3_censored_row_sides"] += 1       # row-side increments, NOT pair attempts
                    continue
                if ref["bin_legend_assay"].startswith("detected") or mut["bin_legend_assay"].startswith("detected"):
                    counts["S3_pair_blocked_binlegend"] += 1; continue
                cid = mut["cid"]
                ref_vals = {x["value_nM"] for x in d["REF"]}
                same_assay = ref["aid"] == mut["aid"]
                counts["S3_pairs_same_assay" if same_assay else "S3_pairs_cross_assay"] += 1
                if len(ref_vals) > 1:
                    counts["S3_pairs_multi_ref_context"] += 1
                pairs.append({  # candidate COMBINATION (not a new label, not a training example)
                              "cid": cid, "sid": sid, "patent_group": g,
                              "ref_aid": ref["aid"], "ref_value_nM": ref["value_nM"],
                              "mut_aid": mut["aid"], "mut_arm": mut["arm"],
                              "mut_value_nM": mut["value_nM"],
                              "same_assay": str(same_assay),
                              "multi_ref_context": str(len(ref_vals) > 1),
                              "ref_bin": ref["bin_legend_assay"], "mut_bin": mut["bin_legend_assay"],
                              "reason": "same SID; same patent document; IC50; both rows unbounded; "
                                        "reference=unbracketed EGFR (WT-putative, not primary-verified); "
                                        "no bin language detected in qualifying assay raw text (sensitivity of text detection unknown)"})
                counts["S3_pairs"] += 1
    with open(os.path.join(OUT, "candidate_pairs_v2.csv"), "w", newline="") as f:
        if pairs:
            w = csv.DictWriter(f, fieldnames=list(pairs[0].keys())); w.writeheader(); w.writerows(pairs)
    counts["S3_unique_cids"] = len({p["cid"] for p in pairs})
    counts["S3_unique_sids"] = len({p["sid"] for p in pairs})
    counts["S3_patent_groups"] = len({p["patent_group"] for p in pairs})

    # S4: hashes + counts
    with open(os.path.join(OUT, "stage_counts.json"), "w") as f:
        json.dump(dict(counts), f, indent=1, sort_keys=True)
    for name in ("rows_v2.csv", "candidate_pairs_v2.csv", "inputs_manifest.csv", "stage_counts.json"):
        p = os.path.join(OUT, name)
        if os.path.exists(p):
            print(name, sha256_file(p))
    print(json.dumps(dict(counts), indent=1, sort_keys=True))

if __name__ == "__main__":
    main()
