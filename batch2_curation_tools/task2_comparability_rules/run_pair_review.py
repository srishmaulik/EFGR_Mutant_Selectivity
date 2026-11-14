#!/usr/bin/env python3
"""run_pair_review.py - run the comparability engine on the batch-1 audited
pairs and diff engine verdicts against the manual ones.

Inputs (copied from anisha_research_20261109/ into inputs/ for a
self-contained, rerunnable check):
  inputs/mechanism_evidence.csv  (R01-R10 audit records)
  inputs/pair_review.csv         (P1-P5 manual verdicts)

Output:
  pair_review_engine_results.csv - engine verdict, codes, and a per-pair
  agreement column. Differences are reported with reasons, never forced.

Run: python run_pair_review.py   (from this directory)
"""

import csv
import os

from comparability import compare_records

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    with open(os.path.join(HERE, "inputs", "mechanism_evidence.csv"),
              newline="", encoding="utf-8") as fh:
        records = {r["record_id"]: r for r in csv.DictReader(fh)}
    with open(os.path.join(HERE, "inputs", "pair_review.csv"),
              newline="", encoding="utf-8") as fh:
        pairs = list(csv.DictReader(fh))

    out_fields = ["pair_id", "check_type", "record_id_a", "record_id_b",
                  "manual_verdict", "engine_verdict", "agreement",
                  "engine_codes", "engine_excluding_reasons",
                  "engine_uncertainty_reasons", "engine_info_notes"]
    rows = []
    for p in pairs:
        a, b = records[p["record_id_a"]], records[p["record_id_b"]]
        res = compare_records(a, b)
        manual = p["verdict"].strip()
        engine = res["verdict"]
        if manual == engine:
            agreement = "MATCH"
        else:
            agreement = f"DIFFERS (manual {manual} vs engine {engine})"
        rows.append({
            "pair_id": p["pair_id"],
            "check_type": p["check_type"],
            "record_id_a": p["record_id_a"],
            "record_id_b": p["record_id_b"],
            "manual_verdict": manual,
            "engine_verdict": engine,
            "agreement": agreement,
            "engine_codes": "; ".join(res["codes"]),
            "engine_excluding_reasons": " | ".join(res["excluding_reasons"]),
            "engine_uncertainty_reasons": " | ".join(res["uncertainty_reasons"]),
            "engine_info_notes": " | ".join(res["info_notes"]),
        })

    out_path = os.path.join(HERE, "pair_review_engine_results.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=out_fields)
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {len(rows)} pair results to {out_path}")
    for r in rows:
        print(f"  {r['pair_id']}: manual={r['manual_verdict']} "
              f"engine={r['engine_verdict']} -> {r['agreement']}")
        print(f"      codes: {r['engine_codes']}")


if __name__ == "__main__":
    main()
