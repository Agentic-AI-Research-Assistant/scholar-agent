"""
test_evaluate_ner.py

Unit tests for extraction/evaluate_ner.py, built from the six
scenarios in the CS6120 NER lecture ("John lives in New York").

Usage (from the repo root):
    python -m unittest tests/test_evaluate_ner.py -v
"""

import unittest

from extraction.evaluate_ner import classify_sentence, evaluate


# Gold for "John lives in New York": "New York" (tokens 3-4) is a location
GOLD = [(3, 4, "LOC")]
TYPES = ("LOC", "PER")


def scenarios(gold, pred):
    """Return just the scenario names for one sentence, for easy comparison."""
    return sorted(s for s, _, _ in classify_sentence(gold, pred))


# ---------------------------------------------------------------------------
# The lecture's six scenarios
# ---------------------------------------------------------------------------

class TestScenarios(unittest.TestCase):
    """Each test mirrors one slide of the lecture's evaluation examples."""

    def test_i_exact_match(self):
        self.assertEqual(scenarios(GOLD, [(3, 4, "LOC")]), ["correct"])

    def test_ii_spurious(self):
        # "John" tagged as LOC, "New York" still correct
        self.assertEqual(scenarios(GOLD, [(0, 0, "LOC"), (3, 4, "LOC")]),
                         ["correct", "spurious"])

    def test_iii_missing(self):
        self.assertEqual(scenarios(GOLD, []), ["missing"])

    def test_iv_wrong_type(self):
        self.assertEqual(scenarios(GOLD, [(3, 4, "PER")]), ["wrong_type"])

    def test_v_wrong_boundary(self):
        # "in New York" tagged as LOC
        self.assertEqual(scenarios(GOLD, [(2, 4, "LOC")]), ["wrong_boundary"])

    def test_vi_wrong_boundary_and_type(self):
        # "in" as PER and "New York" as PER: the overlapping one is wrong in
        # both ways, and "in" does not overlap the gold entity, so it is spurious
        self.assertEqual(scenarios(GOLD, [(2, 2, "PER"), (3, 4, "PER")]),
                         ["spurious", "wrong_type"])
        self.assertEqual(scenarios(GOLD, [(2, 3, "PER")]), ["wrong_boundary_and_type"])


# ---------------------------------------------------------------------------
# Scores under each scheme
# ---------------------------------------------------------------------------

class TestSchemes(unittest.TestCase):
    """Checks that each scenario is scored correctly under all four schemes."""

    def f1(self, pred):
        """Return F1 per scheme for one sentence with the shared gold entity."""
        results = evaluate([GOLD], [pred], TYPES)
        return {k: v["f1"] for k, v in results["schemes"].items()}

    def test_perfect(self):
        self.assertEqual(self.f1([(3, 4, "LOC")]),
                         {"strict": 1.0, "exact": 1.0, "partial": 1.0, "type": 1.0})

    def test_wrong_type_credited_only_without_type(self):
        self.assertEqual(self.f1([(3, 4, "PER")]),
                         {"strict": 0.0, "exact": 1.0, "partial": 1.0, "type": 0.0})

    def test_wrong_boundary_gets_partial_credit(self):
        f = self.f1([(2, 4, "LOC")])
        self.assertEqual((f["strict"], f["exact"]), (0.0, 0.0))
        self.assertAlmostEqual(f["partial"], 0.5)
        self.assertEqual(f["type"], 1.0)

    def test_empty_predictions(self):
        self.assertEqual(self.f1([]),
                         {"strict": 0.0, "exact": 0.0, "partial": 0.0, "type": 0.0})


# ---------------------------------------------------------------------------
# Per-type scores and bookkeeping
# ---------------------------------------------------------------------------

class TestPerType(unittest.TestCase):
    """Tests for per-type strict scores, macro F1 and input checks."""

    def test_per_type_and_macro(self):
        gold = [[(0, 0, "PER"), (3, 4, "LOC")]]
        pred = [[(0, 0, "PER"), (3, 4, "PER")]]
        results = evaluate(gold, pred, TYPES)
        self.assertEqual(results["per_type"]["LOC"]["recall"], 0.0)
        self.assertEqual(results["per_type"]["PER"]["recall"], 1.0)
        self.assertAlmostEqual(results["per_type"]["PER"]["precision"], 0.5)
        # Macro F1 is the plain average of the two per-type F1 scores
        expected = (0.0 + 2 * 0.5 * 1.0 / 1.5) / 2
        self.assertAlmostEqual(results["macro_f1"], expected)

    def test_each_gold_matched_once(self):
        # Two predictions overlap one gold entity: only one can claim it
        results = evaluate([GOLD], [[(2, 3, "LOC"), (4, 4, "LOC")]], TYPES)
        overall = results["scenarios"]["overall"]
        self.assertEqual(overall["wrong_boundary"], 1)
        self.assertEqual(overall["spurious"], 1)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            evaluate([GOLD], [], TYPES)


if __name__ == "__main__":
    unittest.main()