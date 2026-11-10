#!/usr/bin/env python3
"""Constructed-case tests for comparability.py.

Each test probes one rule on purpose-built records, per the batch-2 plan and
the correction-round fail-safe semantics:

  - endpoint/compound/assay-system/unit-dimension differences exclude;
  - explicitly grouped or censored records cannot support a quantitative
    value (NOT_COMPARABLE);
  - MISSING metadata (record_kind, value, relation, genotype, ATP) yields
    UNCERTAIN, never NOT_COMPARABLE and never a silent pass;
  - NaN, inf and non-positive concentrations are unreadable, never accepted;
  - nM/uM unit differences are converted, not rejected;
  - same named cell line without isogenic evidence is UNCERTAIN;
  - enzymatic pairs with missing or mismatched ATP are UNCERTAIN;
  - order/separator variants of the same genotype are recognized, and
    digit-bearing parentheticals are kept as allele information;
  - a mechanism difference never excludes a pair.

Run: python -m unittest test_comparability -v   (from this directory)
"""

import csv
import os
import unittest

from comparability import (INFO_MECHANISM_DIFFERS, INFO_UNITS_CONVERTED,
                           NC_CENSORED_OR_NONNUMERIC, NC_CONTEXT_MISMATCH,
                           NC_DIFFERENT_ASSAY_SYSTEM, NC_DIFFERENT_COMPOUND,
                           NC_DIFFERENT_ENDPOINT, NC_DIFFERENT_UNITS,
                           NC_GROUPED_RECORD, U_ASSAY_SYSTEM_UNSUPPORTED,
                           U_ATP_CONTEXT_UNRESOLVED,
                           U_BACKGROUND_EVIDENCE_MISSING,
                           U_BACKGROUND_UNRESOLVED, U_CONTEXT_UNRESOLVED,
                           U_EXPOSURE_UNRESOLVED,
                           U_MISSING_FIELD, U_MISSING_RECORD_KIND,
                           U_MISSING_VALUE, U_NONISOGENIC_BACKGROUND,
                           U_RELATION_MISSING, U_VALUE_UNREADABLE,
                           compare_records, genotype_key, same_genotype)

HERE = os.path.dirname(os.path.abspath(__file__))


def rec(**over):
    """A clean, fully comparable single-arm cell record; override per test."""
    base = {
        "record_id": "T",
        "record_kind": "single_arm_measurement",
        "compound_name": "DrugX",
        "exact_genotype": "L858R/T790M in H1975 cells",
        "assay_system": "cell",
        "endpoint": "Sytox live/dead proliferation IC50",
        "relation": "=",
        "value": "11",
        "units": "nM",
        "ATP_concentration": "not_controlled_cellular",
        "ATP_Km": "not_reported",
        "preincubation_or_exposure": "compound 2 h",
        "source_url": "https://example.org/paper",
        "figure_table_page": "Fig. 1",
        "extraction_note": "",
    }
    base.update(over)
    return base


def enzyme_rec(**over):
    base = rec(assay_system="purified enzyme",
               exact_genotype="L858R/T790M",
               ATP_concentration="100 uM",
               preincubation_or_exposure="1 h preincubation")
    base.update(over)
    return base


def enzyme_rec_evidenced(**over):
    """An enzyme record with source-backed context_match evidence, so the
    context gate can pass."""
    base = enzyme_rec(context_match={"status": "matched",
                                     "reference": "Methods: same buffer, "
                                                  "construct and substrate "
                                                  "per Suppl. Methods"})
    base.update(over)
    return base


class TestCleanPair(unittest.TestCase):
    def test_cell_pair_same_named_background_is_not_proof(self):
        # Same named cell line is not evidence of an isogenic background:
        # without explicit evidence the pair abstains.
        a = rec(record_id="A")
        b = rec(record_id="B", exact_genotype="WT in H1975 cells", value="650")
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_BACKGROUND_EVIDENCE_MISSING, r["codes"])

    def test_enzyme_pair_with_matched_atp_passes(self):
        a = enzyme_rec_evidenced(record_id="A", value="5")
        b = enzyme_rec_evidenced(record_id="B", exact_genotype="WT",
                                 value="500")
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "COMPARABLE")
        self.assertEqual(r["codes"], [])


class TestExclusions(unittest.TestCase):
    def test_different_compound(self):
        r = compare_records(rec(compound_name="DrugX"),
                            rec(compound_name="DrugY"))
        self.assertEqual(r["verdict"], "NOT_COMPARABLE")
        self.assertIn(NC_DIFFERENT_COMPOUND, r["codes"])

    def test_compound_alias_recognized(self):
        a = rec(compound_name="AZD9291 (osimertinib)")
        b = rec(compound_name="osimertinib")
        r = compare_records(a, b)
        self.assertNotIn(NC_DIFFERENT_COMPOUND, r["codes"])

    def test_different_endpoint(self):
        r = compare_records(rec(), rec(endpoint="colony formation IC50"))
        self.assertEqual(r["verdict"], "NOT_COMPARABLE")
        self.assertIn(NC_DIFFERENT_ENDPOINT, r["codes"])

    def test_different_assay_system(self):
        r = compare_records(rec(), rec(assay_system="purified enzyme"))
        self.assertEqual(r["verdict"], "NOT_COMPARABLE")
        self.assertIn(NC_DIFFERENT_ASSAY_SYSTEM, r["codes"])

    def test_explicit_grouped_record_excludes(self):
        r = compare_records(rec(),
                            rec(record_kind="grouped_or_qualitative_observation",
                                relation="<", value="15"))
        self.assertEqual(r["verdict"], "NOT_COMPARABLE")
        self.assertIn(NC_GROUPED_RECORD, r["codes"])

    def test_explicit_censored_value_excludes(self):
        r = compare_records(rec(), rec(relation=">", value="1000"))
        self.assertEqual(r["verdict"], "NOT_COMPARABLE")
        self.assertIn(NC_CENSORED_OR_NONNUMERIC, r["codes"])

    def test_explicit_range_value_excludes(self):
        r = compare_records(rec(), rec(value="480-1865 (range across lines)"))
        self.assertEqual(r["verdict"], "NOT_COMPARABLE")
        self.assertIn(NC_CENSORED_OR_NONNUMERIC, r["codes"])

    def test_nonconvertible_units_exclude(self):
        r = compare_records(rec(), rec(units="fold change"))
        self.assertEqual(r["verdict"], "NOT_COMPARABLE")
        self.assertIn(NC_DIFFERENT_UNITS, r["codes"])


class TestFailSafeMissing(unittest.TestCase):
    """Missing metadata is UNCERTAIN, never NOT_COMPARABLE, never a pass."""

    def test_missing_record_kind_uncertain_not_excluded(self):
        a = enzyme_rec(record_id="A")
        b = enzyme_rec(record_id="B", record_kind="")
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_MISSING_RECORD_KIND, r["codes"])
        self.assertNotIn(NC_GROUPED_RECORD, r["codes"])

    def test_missing_value_uncertain_not_excluded(self):
        a = enzyme_rec(record_id="A")
        b = enzyme_rec(record_id="B", value="", relation="")
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_MISSING_VALUE, r["codes"])
        self.assertNotIn(NC_CENSORED_OR_NONNUMERIC, r["codes"])

    def test_numeric_value_without_relation_uncertain(self):
        a = enzyme_rec(record_id="A")
        b = enzyme_rec(record_id="B", relation="not_reported")
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_RELATION_MISSING, r["codes"])

    def test_missing_genotype_uncertain(self):
        a = enzyme_rec(record_id="A")
        b = enzyme_rec(record_id="B", exact_genotype="")
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_MISSING_FIELD, r["codes"])

    def test_missing_units_uncertain_not_excluded(self):
        a = enzyme_rec(record_id="A")
        b = enzyme_rec(record_id="B", units="")
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertNotIn(NC_DIFFERENT_UNITS, r["codes"])


class TestFailSafeNumbers(unittest.TestCase):
    """NaN, inf and non-positive concentrations are unreadable."""

    def test_nan_value_rejected(self):
        r = compare_records(enzyme_rec(record_id="A"),
                            enzyme_rec(record_id="B", value="nan"))
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_VALUE_UNREADABLE, r["codes"])

    def test_inf_value_rejected(self):
        r = compare_records(enzyme_rec(record_id="A"),
                            enzyme_rec(record_id="B", value="inf"))
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_VALUE_UNREADABLE, r["codes"])

    def test_zero_and_negative_rejected(self):
        for bad in ("0", "-5"):
            with self.subTest(bad=bad):
                r = compare_records(enzyme_rec(record_id="A"),
                                    enzyme_rec(record_id="B", value=bad))
                self.assertEqual(r["verdict"], "UNCERTAIN")
                self.assertIn(U_VALUE_UNREADABLE, r["codes"])


class TestUnits(unittest.TestCase):
    def test_nm_um_difference_is_converted_not_rejected(self):
        a = enzyme_rec(record_id="A", value="5", units="nM")
        b = enzyme_rec(record_id="B", value="0.005", units="uM")
        r = compare_records(a, b)
        self.assertNotIn(NC_DIFFERENT_UNITS, r["codes"])
        self.assertTrue(any(c == INFO_UNITS_CONVERTED for c, _ in
                            [tuple(n.split(": ", 1)) for n in r["info_notes"]]))


class TestATPContext(unittest.TestCase):
    def test_enzyme_pair_missing_atp_uncertain(self):
        a = enzyme_rec(record_id="A")
        b = enzyme_rec(record_id="B", ATP_concentration="not_reported")
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_ATP_CONTEXT_UNRESOLVED, r["codes"])

    def test_enzyme_pair_mismatched_atp_uncertain(self):
        a = enzyme_rec(record_id="A", ATP_concentration="100 uM")
        b = enzyme_rec(record_id="B", ATP_concentration="1 mM")
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_ATP_CONTEXT_UNRESOLVED, r["codes"])

    def test_enzyme_pair_atp_unit_conversion_matches(self):
        a = enzyme_rec_evidenced(record_id="A", ATP_concentration="100 uM")
        b = enzyme_rec_evidenced(record_id="B", ATP_concentration="0.1 mM")
        r = compare_records(a, b)
        self.assertNotIn(U_ATP_CONTEXT_UNRESOLVED, r["codes"])
        self.assertEqual(r["verdict"], "COMPARABLE")

    def test_cell_pair_atp_not_checked(self):
        # Cellular ATP is intracellular and uncontrolled by design.
        a = rec(record_id="A")
        b = rec(record_id="B", exact_genotype="WT in Calu3 cells")
        r = compare_records(a, b)
        self.assertNotIn(U_ATP_CONTEXT_UNRESOLVED, r["codes"])


class TestGenotypes(unittest.TestCase):
    def test_order_and_separator_variants(self):
        self.assertTrue(same_genotype("L858R/T790M in H1975 cells",
                                      "T790M, L858R in H1975 cells"))
        self.assertTrue(same_genotype("Ex19del T790M", "T790M/Ex19del"))

    def test_digit_parenthetical_is_allele_info_kept(self):
        # 'Ex19del (E746_A750del)' must NOT reduce to bare 'Ex19del'.
        self.assertNotEqual(genotype_key("Ex19del (E746_A750del)"),
                            genotype_key("Ex19del"))
        self.assertTrue(same_genotype("Ex19del (E746_A750del)",
                                      "E746_A750del Ex19del"))

    def test_digit_free_parenthetical_is_annotation(self):
        self.assertEqual(genotype_key("L858R (paper label)"),
                         genotype_key("L858R"))

    def test_different_genotypes_do_not_exclude(self):
        a = enzyme_rec_evidenced(record_id="A", exact_genotype="L858R")
        b = enzyme_rec_evidenced(record_id="B", exact_genotype="WT")
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "COMPARABLE")

    def test_background_rules(self):
        r = compare_records(rec(), rec(exact_genotype="WT in Calu3 cells"))
        self.assertIn(U_NONISOGENIC_BACKGROUND, r["codes"])
        r = compare_records(rec(exact_genotype="L858R/T790M"),
                            rec(exact_genotype="WT"))
        self.assertIn(U_BACKGROUND_UNRESOLVED, r["codes"])


class TestMechanismNeverExcludes(unittest.TestCase):
    def test_mechanism_difference_is_info_only(self):
        a = enzyme_rec_evidenced(record_id="A",
                                 extraction_note="covalent irreversible")
        b = enzyme_rec_evidenced(record_id="B", exact_genotype="WT",
                                 extraction_note="allosteric")
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "COMPARABLE")
        self.assertTrue(any(n.startswith(INFO_MECHANISM_DIFFERS)
                            for n in r["info_notes"]))


class TestExposure(unittest.TestCase):
    def test_missing_exposure_uncertain(self):
        r = compare_records(enzyme_rec(record_id="A"),
                            enzyme_rec(record_id="B",
                                       preincubation_or_exposure="not_reported"))
        self.assertIn(U_EXPOSURE_UNRESOLVED, r["codes"])

    def test_different_exposure_uncertain(self):
        r = compare_records(enzyme_rec(record_id="A"),
                            enzyme_rec(record_id="B",
                                       preincubation_or_exposure="4 h"))
        self.assertIn(U_EXPOSURE_UNRESOLVED, r["codes"])


class TestEnzymeContextGate(unittest.TestCase):
    """Matched ATP/exposure is not enough: buffer, construct and substrate
    define an enzymatic potency measurement, and the engine requires
    explicit source-backed evidence that they match."""

    def test_no_context_evidence_is_uncertain(self):
        # Same ATP, same exposure, no context_match: must NOT be COMPARABLE.
        a = enzyme_rec(record_id="A")
        b = enzyme_rec(record_id="B", exact_genotype="WT")
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_CONTEXT_UNRESOLVED, r["codes"])

    def test_one_sided_evidence_is_uncertain(self):
        a = enzyme_rec_evidenced(record_id="A")
        b = enzyme_rec(record_id="B", exact_genotype="WT")
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_CONTEXT_UNRESOLVED, r["codes"])

    def test_matched_status_without_reference_is_uncertain(self):
        a = enzyme_rec(record_id="A",
                       context_match={"status": "matched"})
        b = enzyme_rec(record_id="B",
                       context_match={"status": "matched"})
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_CONTEXT_UNRESOLVED, r["codes"])

    def test_explicit_mismatched_status_excludes(self):
        a = enzyme_rec_evidenced(record_id="A")
        b = enzyme_rec(record_id="B",
                       context_match={"status": "mismatched",
                                      "reference": "different substrates"})
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "NOT_COMPARABLE")
        self.assertIn(NC_CONTEXT_MISMATCH, r["codes"])

    def test_structured_fields_equal_pass(self):
        ctx = {"buffer": "50 mM HEPES pH 7.5", "construct": "EGFR 696-1022",
               "substrate": "polyE4Y1"}
        a = enzyme_rec(record_id="A", context_match=dict(ctx))
        b = enzyme_rec(record_id="B", exact_genotype="WT",
                       context_match=dict(ctx))
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "COMPARABLE")

    def test_structured_fields_differ_excludes(self):
        a = enzyme_rec(record_id="A",
                       context_match={"buffer": "50 mM HEPES pH 7.5",
                                      "construct": "EGFR 696-1022",
                                      "substrate": "polyE4Y1"})
        b = enzyme_rec(record_id="B",
                       context_match={"buffer": "50 mM Tris pH 7.5",
                                      "construct": "EGFR 696-1022",
                                      "substrate": "polyE4Y1"})
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "NOT_COMPARABLE")
        self.assertIn(NC_CONTEXT_MISMATCH, r["codes"])

    def test_partial_structured_fields_uncertain(self):
        a = enzyme_rec(record_id="A",
                       context_match={"buffer": "50 mM HEPES pH 7.5",
                                      "construct": "EGFR 696-1022"})
        b = enzyme_rec(record_id="B",
                       context_match={"buffer": "50 mM HEPES pH 7.5",
                                      "construct": "EGFR 696-1022"})
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_CONTEXT_UNRESOLVED, r["codes"])


class TestUnsupportedSystems(unittest.TestCase):
    def test_animal_pair_cannot_be_comparable(self):
        a = rec(record_id="A", assay_system="animal",
                exact_genotype="L858R/T790M", units="nM",
                ATP_concentration="not_applicable_in_vivo")
        b = rec(record_id="B", assay_system="animal",
                exact_genotype="L858R/T790M/C797S",
                ATP_concentration="not_applicable_in_vivo")
        r = compare_records(a, b)
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_ASSAY_SYSTEM_UNSUPPORTED, r["codes"])


class TestRelationStrictness(unittest.TestCase):
    """A point value is accepted only with relation exactly '='."""

    def test_tilde_relation_abstains(self):
        r = compare_records(enzyme_rec_evidenced(record_id="A"),
                            enzyme_rec_evidenced(record_id="B",
                                                 relation="~"))
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_RELATION_MISSING, r["codes"])

    def test_garbage_relation_abstains(self):
        r = compare_records(enzyme_rec_evidenced(record_id="A"),
                            enzyme_rec_evidenced(record_id="B",
                                                 relation="garbage"))
        self.assertEqual(r["verdict"], "UNCERTAIN")
        self.assertIn(U_RELATION_MISSING, r["codes"])

    def test_unicode_censoring_is_censored(self):
        for rel in ("\u2264", "\u2265"):
            with self.subTest(rel=rel):
                r = compare_records(enzyme_rec_evidenced(record_id="A"),
                                    enzyme_rec_evidenced(record_id="B",
                                                         relation=rel))
                self.assertEqual(r["verdict"], "NOT_COMPARABLE")
                self.assertIn(NC_CENSORED_OR_NONNUMERIC, r["codes"])

    def test_unit_note_describes_eligibility_only(self):
        a = enzyme_rec_evidenced(record_id="A", value="5", units="nM")
        b = enzyme_rec_evidenced(record_id="B", value="0.005", units="uM")
        r = compare_records(a, b)
        notes = "\n".join(r["info_notes"])
        self.assertIn(INFO_UNITS_CONVERTED, notes)
        self.assertIn("eligibility", notes)
        self.assertNotIn("compared in nM", notes)


class TestManualPairsReproduced(unittest.TestCase):
    """The engine must reproduce the batch-1 manual verdicts on P1-P5."""

    def test_all_five_pairs_match(self):
        with open(os.path.join(HERE, "inputs", "mechanism_evidence.csv"),
                  newline="", encoding="utf-8") as fh:
            records = {r["record_id"]: r for r in csv.DictReader(fh)}
        with open(os.path.join(HERE, "inputs", "pair_review.csv"),
                  newline="", encoding="utf-8") as fh:
            pairs = list(csv.DictReader(fh))
        self.assertEqual(len(pairs), 5)
        for p in pairs:
            with self.subTest(pair=p["pair_id"]):
                r = compare_records(records[p["record_id_a"]],
                                    records[p["record_id_b"]])
                self.assertEqual(r["verdict"], p["verdict"].strip())


if __name__ == "__main__":
    unittest.main()
