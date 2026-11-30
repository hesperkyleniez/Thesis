"""Validation tests for the CSV-backed held-out test-case analysis."""
from __future__ import annotations

import csv
import json
import unittest
from collections import Counter
from pathlib import Path

import generate_test_cases as selector

ROOT = Path(__file__).resolve().parent
PREDICTIONS = Path(r"D:\chrome downloads\Original_Proposed_Model_Predictions.csv")
CACHE = Path(r"D:\Thesissss\features")
OUTPUT = ROOT / "test_case_analysis"


@unittest.skipUnless(PREDICTIONS.is_file(), "Published prediction CSV is not available")
class TestHeldOutSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = selector.read_predictions(PREDICTIONS)
        cls.threshold = selector.validate_predictions(cls.rows)

    def test_locked_threshold_is_used(self):
        self.assertAlmostEqual(self.threshold, 0.455)
        self.assertTrue(all(row["predicted_label"] == int(row["probability"] >= self.threshold) for row in self.rows))

    def test_published_confusion_matrices(self):
        clean = Counter(row["outcome"] for row in self.rows if row["split"] == "test")
        degraded = Counter(row["outcome"] for row in self.rows if row["split"] == "test_degraded")
        self.assertEqual(clean, Counter(TP=3136, TN=3404, FP=125, FN=366))
        self.assertEqual(degraded, Counter(TP=3144, TN=3136, FP=393, FN=358))

    def test_recording_ids_are_unique(self):
        keys = [(row["split"], row["clip_id"]) for row in self.rows]
        self.assertEqual(len(keys), len(set(keys)))

    def test_selection_is_deterministic(self):
        clean = [row for row in self.rows if row["split"] == "test"]
        first = selector.select_cases(clean, self.threshold, "CLEAN")
        second = selector.select_cases(list(reversed(clean)), self.threshold, "CLEAN")
        self.assertEqual(first, second)

    @unittest.skipUnless(CACHE.is_dir(), "Held-out cache is not available")
    def test_every_csv_id_resolves_to_a_feature_cache(self):
        missing = [row["clip_id"] for row in self.rows if not (CACHE / row["split"] / row["clip_id"]).is_file()]
        self.assertEqual(missing, [])

    @unittest.skipUnless((OUTPUT / "selected_cases.json").is_file(), "Run generate_test_cases.py first")
    def test_generated_results_have_exact_three_paper_columns(self):
        with (OUTPUT / "test_case_results.csv").open(newline="", encoding="utf-8") as stream:
            self.assertEqual(csv.DictReader(stream).fieldnames, ["Test Case", "Result", "Remarks"])
        cases = json.loads((OUTPUT / "selected_cases.json").read_text(encoding="utf-8"))
        self.assertEqual(len(cases), 42)


if __name__ == "__main__":
    unittest.main(verbosity=2)
