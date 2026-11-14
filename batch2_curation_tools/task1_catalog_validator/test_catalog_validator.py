#!/usr/bin/env python3
"""Tests for catalog_validator.py and the parsed st4_catalog.csv.

Anchor genotypes are selected from the parsed supplement itself: each anchor
is checked against its actual Supplementary Table 4 row (row_id, class,
subdivision). No assumed mappings. Wildcards (G719X) and unsupported spellings
(E746-A750del, L747_K754del-insATSPE) must stay UNKNOWN, not be resolved.

Run: python -m unittest test_catalog_validator -v   (from this directory)
"""

import csv
import os
import unittest

from catalog_validator import (genotype_key, grade_genotype, load_catalog,
                               normalize_genotype)

HERE = os.path.dirname(os.path.abspath(__file__))
CATALOG = os.path.join(HERE, "st4_catalog.csv")


def load():
    return load_catalog(CATALOG)


class TestCatalogAnchors(unittest.TestCase):
    """Anchors selected from the parsed supplement, checked against their
    actual ST4 rows (row_id, class, subdivision)."""

    @classmethod
    def setUpClass(cls):
        cls.rows, cls.by_key = load()
        cls.by_id = {r["row_id"]: r for r in cls.rows}

    def test_catalog_size(self):
        # 139 genotype entries: 34 Classical-Like, 60 PACC, 20 Ex20ins
        # Near-loop, 5 Far-loop, 13 3S, 7 3R (parse run 2026-11-09).
        self.assertEqual(len(self.rows), 139)
        counts = {}
        for r in self.rows:
            k = r["paper_class"] + "/" + (r["paper_subdivision"] or "-")
            counts[k] = counts.get(k, 0) + 1
        self.assertEqual(counts, {
            "Classical-Like/-": 34, "PACC/-": 60,
            "Ex20ins/Near-loop": 20, "Ex20ins/Far-loop": 5,
            "T790M-like/3S": 13, "T790M-like/3R": 7,
        })

    def test_anchor_classical(self):
        r = self.by_id["ST4-001"]
        self.assertEqual(r["genotype_printed"], "A702T")
        self.assertEqual(r["paper_class"], "Classical-Like")
        self.assertEqual(r["paper_subdivision"], "")

    def test_anchor_3r_triple(self):
        r = self.by_id["ST4-137"]
        self.assertEqual(r["genotype_printed"], "L858R T790M C797S")
        self.assertEqual((r["paper_class"], r["paper_subdivision"]),
                         ("T790M-like", "3R"))

    def test_anchor_near_loop(self):
        r = self.by_id["ST4-101"]
        self.assertEqual(r["genotype_printed"], "V769_D770ins ASV")
        self.assertEqual((r["paper_class"], r["paper_subdivision"]),
                         ("Ex20ins", "Near-loop"))

    def test_anchor_far_loop(self):
        r = self.by_id["ST4-117"]
        self.assertEqual(r["genotype_printed"], "H773dupH")
        self.assertEqual((r["paper_class"], r["paper_subdivision"]),
                         ("Ex20ins", "Far-loop"))

    def test_anchor_3s_delins(self):
        r = self.by_id["ST4-127"]
        self.assertEqual(r["genotype_printed"], "L747_K754 delinsATSPE")
        self.assertEqual((r["paper_class"], r["paper_subdivision"]),
                         ("T790M-like", "3S"))

    def test_anchor_dup_plus_point(self):
        # Cross-checked against Supplementary Table 7 vector list
        # ("N771dupN G724S", GeneScript-created line).
        r = self.by_id["ST4-111"]
        self.assertEqual(r["genotype_printed"], "N771dupN G724S")
        self.assertEqual((r["paper_class"], r["paper_subdivision"]),
                         ("Ex20ins", "Near-loop"))

    def test_ex19del_listed_with_its_allele(self):
        # ST4 has no bare "Ex19del" string; the exon 19 deletion line is
        # printed as "Ex19del E746_A750del" in Classical-Like (ST7 names the
        # same line "Ex19del (E746_A750del)"; the Fig. 2a source data lists
        # "Ex19del" as Classical-Like). A bare "Ex19del" probe is UNKNOWN
        # with an informational near-miss pointer to this entry.
        self.assertNotIn(genotype_key("Ex19del"), self.by_key)
        r = self.by_id["ST4-010"]
        self.assertEqual(r["genotype_printed_lines"], "Ex19del\nE746_A750del")
        self.assertEqual(r["genotype_printed"], "Ex19del E746_A750del")
        self.assertEqual(r["paper_class"], "Classical-Like")

    def test_no_wildcards_or_wt(self):
        for g in ("G719X", "L747X", "L792X", "WT", "Ex20ins", "L858M"):
            self.assertNotIn(genotype_key(g), self.by_key)

    def test_cross_class_duplicate_recorded(self):
        matches = self.by_key[genotype_key("E746_A750del A647T")]
        self.assertEqual(sorted(m["paper_class"] for m in matches),
                         ["Classical-Like", "PACC"])


class TestNormalization(unittest.TestCase):
    def test_separator_variants(self):
        self.assertEqual(genotype_key("L858R/T790M/C797S"),
                         genotype_key("L858R T790M C797S"))
        self.assertEqual(genotype_key("C797S+T790M"), genotype_key("C797S T790M"))

    def test_component_order_invariant(self):
        self.assertEqual(genotype_key("Ex19del T790M"), genotype_key("T790M Ex19del"))

    def test_case_insensitive(self):
        self.assertEqual(genotype_key("l858r"), genotype_key("L858R"))

    def test_suffix_binding(self):
        # Insertion suffix tokens bind to the preceding position token.
        self.assertEqual(genotype_key("V769_D770ins ASV"), "V769_D770INSASV")
        self.assertEqual(genotype_key("A767_V769dup ASV"), "A767_V769DUPASV")
        self.assertEqual(genotype_key("E709_T710del insD"), "E709_T710DELINSD")
        # A wrapped insertion suffix can never be reordered into a
        # free-standing allele: "ASV V769_D770ins" is not the same genotype.
        self.assertNotEqual(genotype_key("ASV V769_D770ins"),
                            genotype_key("V769_D770ins ASV"))
        # Screen short forms without positions stay different (documented
        # gap; identity evidence lives in Supplementary Table 7).
        self.assertNotEqual(genotype_key("A767insASV"),
                            genotype_key("A767_V769dup ASV"))
        # Paper spelling variants with spacing differences DO match after
        # binding (screen data writes E709_T710delInsD).
        self.assertEqual(genotype_key("E709_T710delInsD"),
                         genotype_key("E709_T710del insD"))

    def test_hyphen_spelling_not_normalized(self):
        # "E746-A750del" (as written in class_definitions.csv) is not the
        # supplement's "E746_A750del" and must not silently match.
        self.assertNotEqual(genotype_key("E746-A750del"), genotype_key("E746_A750del"))


class TestGrading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.by_key = load()

    def grade(self, geno, label=""):
        return grade_genotype(genotype_key(geno), label, self.by_key)

    def test_confirmed(self):
        r = self.grade("L858R", "classical-like")
        self.assertEqual(r["verdict"], "PAPER_CONFIRMED")

    def test_order_variant_confirmed(self):
        r = self.grade("T790M C797S L858R", "T790M-like-3R")
        self.assertEqual(r["verdict"], "PAPER_CONFIRMED")
        r = self.grade("T790M Ex19del", "T790M-like-3S")
        self.assertEqual(r["verdict"], "PAPER_CONFIRMED")

    def test_conflict_surfaces(self):
        r = self.grade("A702T", "PACC")
        self.assertEqual(r["verdict"], "CONFLICT")
        self.assertIn("Classical-Like", r["catalog_classes"])

    def test_subdivision_conflict_separate_from_class(self):
        r = self.grade("V769_D770ins ASV", "Ex20ins-FL")
        self.assertEqual(r["verdict"], "CONFLICT")
        self.assertEqual(r["verdict_class"], "PAPER_CONFIRMED")
        self.assertEqual(r["verdict_subdivision"], "CONFLICT")

    def test_unknown_genotypes(self):
        for g in ("G719X", "L858M T790M", "Ex19del", "E746-A750del",
                  "L747_K754del-insATSPE", "C797S", "C797S T790M", "T854I"):
            with self.subTest(g=g):
                self.assertEqual(self.grade(g, "PACC")["verdict"], "UNKNOWN")

    def test_near_miss_is_informational_only(self):
        r = self.grade("Ex19del", "classical-like")
        self.assertEqual(r["verdict"], "UNKNOWN")
        self.assertIn("near-miss", r["note"])
        self.assertIn("Ex19del E746_A750del", r["note"])
        self.assertEqual(r["matched_catalog_rows"], "")

    def test_ambiguous_not_resolved(self):
        r = self.grade("E746_A750del A647T", "classical-like")
        self.assertEqual(r["verdict"], "AMBIGUOUS_IN_CATALOG")

    def test_ungraded_label(self):
        r = self.grade("L858R", "C797S-only")
        self.assertEqual(r["verdict"], "UNGRADED")

    def test_catalog_only_when_no_label(self):
        r = self.grade("H773dupH")
        self.assertEqual(r["verdict"], "CATALOG_ONLY")
        self.assertEqual(r["verdict_class"], "Ex20ins")
        self.assertEqual(r["verdict_subdivision"], "Far-loop")

    def test_every_catalog_row_has_source_and_key(self):
        for r in self.rows:
            self.assertTrue(r["genotype_key"])
            self.assertIn("s41586-021-03898-1", r["source"])


class TestScreenCrosscheck(unittest.TestCase):
    """Independent validation: the Fig. 2a source data (76 Ba/F3 lines with
    Group assignments, MOESM4) must not contradict the parsed ST4 catalog.
    screen_crosscheck.py regenerates this CSV from the archived xlsx."""

    def test_crosscheck_results(self):
        path = os.path.join(HERE, "screen_crosscheck.csv")
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 77)
        contradictions = [r for r in rows if r["status"] == "CONTRADICTION"]
        missing = [r for r in rows if r["status"] == "NOT_IN_CATALOG"]
        self.assertEqual(contradictions, [])
        self.assertEqual(missing, [])
        direct = sum(1 for r in rows if r["match_route"] == "direct_key")
        variant = sum(1 for r in rows
                      if r["match_route"] == "documented_spelling_variant")
        self.assertEqual((direct, variant), (71, 6))
        for r in rows:
            if r["match_route"] == "documented_spelling_variant":
                self.assertTrue(r["identity_evidence"])


if __name__ == "__main__":
    unittest.main()
