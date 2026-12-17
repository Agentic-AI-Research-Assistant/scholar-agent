"""
test_convert_bio.py

Unit tests for extraction/convert_bio.py: bracket normalization,
nested-span resolution, BIO encoding and BIO decoding.

Usage (from the repo root):
    python -m unittest tests/test_convert_bio.py -v
"""

import unittest

from extraction.convert_bio import (
    LABELS,
    bio_to_spans,
    normalize_tokens,
    resolve_nested,
    spans_to_bio,
)


# ---------------------------------------------------------------------------
# Bracket normalization
# ---------------------------------------------------------------------------

class TestNormalizeTokens(unittest.TestCase):
    """Tests for replacing Penn Treebank bracket codes."""

    def test_brackets_replaced(self):
        # Every bracket code becomes its real character
        tokens = ["-LRB-", "-RRB-", "-LSB-", "-RSB-", "-LCB-", "-RCB-"]
        self.assertEqual(normalize_tokens(tokens), ["(", ")", "[", "]", "{", "}"])

    def test_other_tokens_unchanged(self):
        # Ordinary tokens, including ones with hyphens, are left alone
        tokens = ["CRF", "-", "based", "cross-serial"]
        self.assertEqual(normalize_tokens(tokens), tokens)


# ---------------------------------------------------------------------------
# Nested-span resolution
# ---------------------------------------------------------------------------

class TestResolveNested(unittest.TestCase):
    """Tests for choosing non-overlapping spans under each policy."""

    # "parsing of Korean": Task covers tokens 0-2, Material is token 2
    NESTED_PAIR = [(0, 2, "Task"), (2, 2, "Material")]

    # Chain from the test set: one long Task containing two shorter spans
    # "lack of structures in traditional n-gram models"
    CHAIN = [(0, 6, "Task"), (0, 2, "OtherScientificTerm"), (5, 6, "Method")]

    def test_outer_keeps_longest(self):
        kept, dropped = resolve_nested(self.NESTED_PAIR, "outer")
        self.assertEqual(kept, [(0, 2, "Task")])
        self.assertEqual(dropped, [(2, 2, "Material")])

    def test_inner_keeps_shortest(self):
        kept, dropped = resolve_nested(self.NESTED_PAIR, "inner")
        self.assertEqual(kept, [(2, 2, "Material")])
        self.assertEqual(dropped, [(0, 2, "Task")])

    def test_outer_chain_drops_all_inner_spans(self):
        kept, dropped = resolve_nested(self.CHAIN, "outer")
        self.assertEqual(kept, [(0, 6, "Task")])
        self.assertEqual(len(dropped), 2)

    def test_inner_chain_keeps_both_inner_spans(self):
        # The two inner spans do not overlap each other, so both survive
        kept, _ = resolve_nested(self.CHAIN, "inner")
        self.assertEqual(kept, [(0, 2, "OtherScientificTerm"), (5, 6, "Method")])

    def test_disjoint_spans_all_kept(self):
        spans = [(0, 0, "Method"), (2, 3, "Task")]
        kept, dropped = resolve_nested(spans, "outer")
        self.assertEqual(kept, spans)
        self.assertEqual(dropped, [])

    def test_unknown_policy_raises(self):
        with self.assertRaises(ValueError):
            resolve_nested(self.NESTED_PAIR, "middle")


# ---------------------------------------------------------------------------
# BIO encoding and decoding
# ---------------------------------------------------------------------------

class TestBio(unittest.TestCase):
    """Tests for converting between spans and BIO tags."""

    def test_spans_to_bio(self):
        # Single-token entity, multi-token entity, and untagged tokens
        tags = spans_to_bio(5, [(0, 0, "Method"), (2, 4, "Task")])
        self.assertEqual(tags, ["B-Method", "O", "B-Task", "I-Task", "I-Task"])

    def test_adjacent_entities_stay_separate(self):
        # Two same-type entities side by side must decode as two spans
        spans = [(0, 1, "Method"), (2, 2, "Method")]
        self.assertEqual(bio_to_spans(spans_to_bio(3, spans)), spans)

    def test_entity_at_end_of_sentence(self):
        self.assertEqual(bio_to_spans(["O", "B-Metric", "I-Metric"]), [(1, 2, "Metric")])

    def test_stray_i_tag_starts_new_entity(self):
        # Models can predict I- without a B-; treat it as an entity start
        self.assertEqual(bio_to_spans(["O", "I-Task", "I-Task"]), [(1, 2, "Task")])

    def test_type_change_splits_entity(self):
        # An I- tag of a different type cannot continue the current entity
        self.assertEqual(
            bio_to_spans(["B-Task", "I-Method"]),
            [(0, 0, "Task"), (1, 1, "Method")],
        )

    def test_round_trip(self):
        spans = [(1, 3, "Material"), (5, 5, "Generic"), (6, 7, "OtherScientificTerm")]
        self.assertEqual(bio_to_spans(spans_to_bio(9, spans)), spans)


# ---------------------------------------------------------------------------
# Label set
# ---------------------------------------------------------------------------

class TestLabels(unittest.TestCase):
    """Tests for the fixed label list used by training and inference."""

    def test_label_set(self):
        # "O" plus B- and I- for each of the six types
        self.assertEqual(len(LABELS), 13)
        self.assertEqual(LABELS[0], "O")
        self.assertEqual(len(set(LABELS)), len(LABELS))


if __name__ == "__main__":
    unittest.main()