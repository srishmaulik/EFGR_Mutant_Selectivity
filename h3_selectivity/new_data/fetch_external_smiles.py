from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import pandas as pd
from rdkit import Chem, RDLogger


RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "h3_selectivity" / "new_data"
UNRESOLVED = OUT_DIR / "unresolved.csv"
OUT = OUT_DIR / "external_smiles_lookup.csv"

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"

NAMED_PUBCHEM_TERMS = [
    "BLU-945",
    "BI-4732",
    "BI-8128",
    "EAI001",
    "EAI045",
    "AEE788",
    "EGF816",
    "BI-4020",
    "JBJ-04-125-02",
    "JBJ-09-063",
    "silevertinib",
    "BDTX-1535",
]
CHEMBL_DOIS = [
    "10.1039/c9sc03445e",
    "10.1021/acs.jmedchem.2c00704",
    "10.1038/nature17960",
    "10.3390/molecules28073014",
    "10.1021/acsmedchemlett.5c00725",
]


def norm(value) -> str:
    return "" if pd.isna(value) else str(value).strip()


def key(value: str) -> str:
    return "".join(ch.lower() for ch in norm(value) if ch.isalnum())


def canonicalize(smiles: str) -> tuple[str, str, str]:
    mol = Chem.MolFromSmiles(norm(smiles))
    if mol is None:
        return "", "", ""
    smiles_out = Chem.MolToSmiles(mol, isomericSmiles=True)
    inchikey = Chem.MolToInchiKey(mol)
    return smiles_out, inchikey, inchikey[:14]


def fetch_json(url: str, timeout: int = 60) -> dict:
    req = Request(url, headers={"User-Agent": "EFGR_Mutant_Selectivity_new_data/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def safe_fetch_json(url: str) -> tuple[dict | None, str]:
    try:
        return fetch_json(url), ""
    except HTTPError as exc:
        return None, f"HTTP_{exc.code}"
    except URLError as exc:
        return None, f"URL_ERROR:{exc.reason}"
    except Exception as exc:
        return None, f"ERROR:{type(exc).__name__}:{exc}"


def pubchem_cids(name: str) -> list[int]:
    url = f"{PUBCHEM_BASE}/compound/name/{quote(name)}/cids/JSON"
    data, err = safe_fetch_json(url)
    if err or not data:
        return []
    return [int(cid) for cid in data.get("IdentifierList", {}).get("CID", [])]


def pubchem_synonyms(cid: int) -> list[str]:
    url = f"{PUBCHEM_BASE}/compound/cid/{cid}/synonyms/JSON"
    data, err = safe_fetch_json(url)
    if err or not data:
        return []
    infos = data.get("InformationList", {}).get("Information", [])
    if not infos:
        return []
    return [str(x) for x in infos[0].get("Synonym", [])]


def pubchem_smiles(cid: int) -> str:
    props = "CanonicalSMILES,IsomericSMILES"
    url = f"{PUBCHEM_BASE}/compound/cid/{cid}/property/{props}/JSON"
    data, err = safe_fetch_json(url)
    if err or not data:
        return ""
    props_list = data.get("PropertyTable", {}).get("Properties", [])
    if not props_list:
        return ""
    # PubChem currently returns SMILES/ConnectivitySMILES for these property aliases.
    return (
        norm(props_list[0].get("IsomericSMILES"))
        or norm(props_list[0].get("CanonicalSMILES"))
        or norm(props_list[0].get("SMILES"))
        or norm(props_list[0].get("ConnectivitySMILES"))
    )


def fetch_pubchem_hits(unresolved: pd.DataFrame) -> list[dict[str, str]]:
    unresolved_terms = set(unresolved["compound_name"].map(norm)) | set(unresolved["compound_label_in_paper"].map(norm))
    lookup_terms = [term for term in NAMED_PUBCHEM_TERMS if any(key(term) == key(u) or key(term) in key(u) or key(u) in key(term) for u in unresolved_terms if u)]
    rows = []
    for term in sorted(set(lookup_terms)):
        cids = pubchem_cids(term)
        matches = []
        for cid in cids[:10]:
            synonyms = pubchem_synonyms(cid)
            if key(term) not in {key(s) for s in synonyms}:
                continue
            smiles = pubchem_smiles(cid)
            canonical, inchikey, inchikey14 = canonicalize(smiles)
            if canonical:
                matches.append((cid, canonical, inchikey, inchikey14))
            time.sleep(0.12)
        unique = {(m[3], m[1]) for m in matches}
        status = "RESOLVED" if len(unique) == 1 else ("AMBIGUOUS" if len(unique) > 1 else "NO_MATCH")
        for _, urow in unresolved.iterrows():
            label = norm(urow["compound_label_in_paper"])
            name = norm(urow["compound_name"])
            if key(term) not in {key(label), key(name)} and key(term) not in key(name):
                continue
            rec = {
                "doi": norm(urow["doi"]),
                "compound_label_in_paper": label,
                "compound_name": name,
                "lookup_method": "PubChem_name_synonym_exact",
                "query": term,
                "lookup_status": status,
                "canonical_smiles": "",
                "inchikey": "",
                "inchikey14": "",
                "chembl_compound_id": "",
                "smiles_source": "",
                "notes": "",
            }
            if status == "RESOLVED":
                cid, canonical, inchikey, inchikey14 = matches[0]
                rec.update({
                    "canonical_smiles": canonical,
                    "inchikey": inchikey,
                    "inchikey14": inchikey14,
                    "smiles_source": f"PubChem_CID_{cid}",
                })
            rows.append(rec)
    return rows


def chembl_document_ids(doi: str) -> list[str]:
    urls = [
        f"{CHEMBL_BASE}/document.json?{urlencode({'doi__iexact': doi})}",
        f"{CHEMBL_BASE}/document/search.json?{urlencode({'q': doi})}",
    ]
    docs = []
    for url in urls:
        data, err = safe_fetch_json(url)
        if err or not data:
            continue
        for doc in data.get("documents", []):
            if norm(doc.get("doi")).lower() == doi.lower():
                docs.append(norm(doc.get("document_chembl_id")))
    return sorted(set(d for d in docs if d))


def chembl_activities(document_chembl_id: str) -> list[dict]:
    rows = []
    offset = 0
    limit = 1000
    while True:
        url = f"{CHEMBL_BASE}/activity.json?{urlencode({'document_chembl_id': document_chembl_id, 'limit': limit, 'offset': offset})}"
        data, err = safe_fetch_json(url)
        if err or not data:
            break
        batch = data.get("activities", [])
        rows.extend(batch)
        meta = data.get("page_meta", {})
        if not meta.get("next") or not batch:
            break
        offset += limit
        time.sleep(0.12)
    return rows


def chembl_compound_record(record_id: str) -> dict | None:
    if not record_id:
        return None
    data, err = safe_fetch_json(f"{CHEMBL_BASE}/compound_record/{quote(str(record_id))}.json")
    if err:
        return None
    return data


def fetch_chembl_hits(unresolved: pd.DataFrame) -> list[dict[str, str]]:
    rows = []
    unresolved_by_doi = {doi: grp.copy() for doi, grp in unresolved.groupby("doi", dropna=False)}
    for doi in CHEMBL_DOIS:
        target = unresolved_by_doi.get(doi)
        if target is None or target.empty:
            continue
        doc_ids = chembl_document_ids(doi)
        if not doc_ids:
            for _, urow in target.iterrows():
                rows.append({
                    "doi": doi,
                    "compound_label_in_paper": norm(urow["compound_label_in_paper"]),
                    "compound_name": norm(urow["compound_name"]),
                    "lookup_method": "ChEMBL_DOI_compound_record",
                    "query": doi,
                    "lookup_status": "NO_DOCUMENT",
                    "canonical_smiles": "",
                    "inchikey": "",
                    "inchikey14": "",
                    "chembl_compound_id": "",
                    "smiles_source": "",
                    "notes": "",
                })
            continue
        activity_records = []
        for doc_id in doc_ids:
            activity_records.extend(chembl_activities(doc_id))
        by_record: dict[str, list[dict]] = {}
        for act in activity_records:
            record_id = norm(act.get("record_id"))
            if record_id:
                by_record.setdefault(record_id, []).append(act)
        label_hits: dict[str, list[dict[str, str]]] = {}
        for record_id, acts in sorted(by_record.items()):
            record = chembl_compound_record(record_id)
            if not record:
                continue
            compound_key = norm(record.get("compound_key"))
            molecule_id = norm(record.get("molecule_chembl_id")) or norm(acts[0].get("molecule_chembl_id"))
            smiles_values = sorted(set(norm(a.get("canonical_smiles")) for a in acts if norm(a.get("canonical_smiles"))))
            for smiles in smiles_values:
                canonical, inchikey, inchikey14 = canonicalize(smiles)
                if not canonical:
                    continue
                label_hits.setdefault(key(compound_key), []).append({
                    "canonical_smiles": canonical,
                    "inchikey": inchikey,
                    "inchikey14": inchikey14,
                    "chembl_compound_id": molecule_id,
                    "smiles_source": f"ChEMBL_API:{molecule_id}",
                    "record_id": record_id,
                    "compound_key": compound_key,
                })
            time.sleep(0.06)
        for _, urow in target.iterrows():
            label = norm(urow["compound_label_in_paper"])
            hits = label_hits.get(key(label), [])
            unique = {(h["inchikey14"], h["canonical_smiles"]) for h in hits}
            status = "RESOLVED" if len(unique) == 1 else ("AMBIGUOUS" if len(unique) > 1 else "NO_LABEL_MATCH")
            rec = {
                "doi": doi,
                "compound_label_in_paper": label,
                "compound_name": norm(urow["compound_name"]),
                "lookup_method": "ChEMBL_DOI_compound_record",
                "query": doi,
                "lookup_status": status,
                "canonical_smiles": "",
                "inchikey": "",
                "inchikey14": "",
                "chembl_compound_id": "",
                "smiles_source": "",
                "notes": f"documents={'|'.join(doc_ids)}",
            }
            if status == "RESOLVED":
                hit = hits[0]
                rec.update({k: hit[k] for k in ["canonical_smiles", "inchikey", "inchikey14", "chembl_compound_id", "smiles_source"]})
                rec["notes"] += f";record_id={hit['record_id']};compound_key={hit['compound_key']}"
            rows.append(rec)
    return rows


def main() -> None:
    if not UNRESOLVED.exists():
        raise FileNotFoundError(f"missing {UNRESOLVED}; run build_new_literature_dataset.py first")
    unresolved = pd.read_csv(UNRESOLVED, dtype=str, keep_default_na=False)
    rows = []
    rows.extend(fetch_pubchem_hits(unresolved))
    rows.extend(fetch_chembl_hits(unresolved))
    out = pd.DataFrame(rows).drop_duplicates()
    out = out.sort_values(["doi", "compound_label_in_paper", "lookup_status", "lookup_method"]).reset_index(drop=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {len(out)} lookup rows to {OUT}")
    if len(out):
        print(out.groupby(["lookup_method", "lookup_status"]).size().reset_index(name="rows").to_string(index=False))


if __name__ == "__main__":
    main()
