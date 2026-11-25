import unittest
from h3_selectivity.models import data

class TestAssayFormat(unittest.TestCase):
    def test_cases(self):
        cases = [("biochemical", "biochemical", "both_biochemical"),
                 ("cellular", "cellular", "both_cellular"),
                 ("cellular", "biochemical", "mismatch"),
                 ("unknown", "unknown", "unknown_or_mixed"),
                 ("cellular|unknown", "cellular", "unknown_or_mixed")]
        for mut, wt, want in cases:
            self.assertEqual(data.assay_format_category(mut, wt), want)