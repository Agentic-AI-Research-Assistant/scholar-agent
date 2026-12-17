"""
test_align_subwords.py

Unit tests for extraction/align_subwords.py. The alignment tests use
hand-written word_ids lists, so they run without downloading a model.
The final test uses the real BERT-mini tokenizer and is skipped when
the transformers library (or the model files) are not available.

Usage (from the repo root):
    python -m unittest tests/test_align_subwords.py -v
"""

import unittest

from extraction.align_subwords import (
    IGNORE_INDEX,
    align_labels,
    encode_examples,
    predictions_to_word_tags,
)
from extraction.convert_bio import LABELS


# Label maps shared by all tests, built from the fixed label list
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

# Words: ["CRF", "electrolaryngeal", "speech"]
# Subwords (pretend): [CLS] crf electro ##lar ##yn speech [SEP]
WORD_IDS = [None, 0, 1, 1, 1, 2, None]
WORD_TAGS = ["B-Method", "B-Material", "I-Material"]


# ---------------------------------------------------------------------------
# Label alignment
# ---------------------------------------------------------------------------

class TestAlignLabels(unittest.TestCase):
    """Tests for building subword labels from word tags."""

    def test_first_subword_only(self):
        # Special tokens and continuation subwords are ignored
        expected = [IGNORE_INDEX, LABEL2ID["B-Method"],
                    LABEL2ID["B-Material"], IGNORE_INDEX, IGNORE_INDEX,
                    LABEL2ID["I-Material"], IGNORE_INDEX]
        self.assertEqual(align_labels(WORD_IDS, WORD_TAGS, LABEL2ID), expected)

    def test_label_all_subwords(self):
        # Continuation pieces of a B- word become I-, special tokens still ignored
        expected = [IGNORE_INDEX, LABEL2ID["B-Method"],
                    LABEL2ID["B-Material"], LABEL2ID["I-Material"], LABEL2ID["I-Material"],
                    LABEL2ID["I-Material"], IGNORE_INDEX]
        self.assertEqual(
            align_labels(WORD_IDS, WORD_TAGS, LABEL2ID, label_all_subwords=True), expected
        )

    def test_outside_word_split_stays_outside(self):
        # A split word tagged O keeps O on its continuation pieces
        labels = align_labels([None, 0, 0, None], ["O"], LABEL2ID, label_all_subwords=True)
        self.assertEqual(labels, [IGNORE_INDEX, LABEL2ID["O"], LABEL2ID["O"], IGNORE_INDEX])

    def test_one_label_per_word(self):
        # Exactly one non-ignored label per word in the default mode
        labels = align_labels(WORD_IDS, WORD_TAGS, LABEL2ID)
        self.assertEqual(sum(l != IGNORE_INDEX for l in labels), len(WORD_TAGS))


# ---------------------------------------------------------------------------
# Mapping predictions back to words
# ---------------------------------------------------------------------------

class TestPredictionsToWordTags(unittest.TestCase):
    """Tests for reading word-level tags from subword predictions."""

    def test_reads_first_subword(self):
        # Predictions on continuation subwords are ignored, even if they disagree
        preds = [0, LABEL2ID["B-Method"],
                 LABEL2ID["B-Material"], LABEL2ID["O"], LABEL2ID["B-Task"],
                 LABEL2ID["I-Material"], 0]
        self.assertEqual(predictions_to_word_tags(WORD_IDS, preds, ID2LABEL, 3), WORD_TAGS)

    def test_round_trip_with_gold_labels(self):
        # Feeding the aligned gold labels back in recovers the gold tags
        labels = align_labels(WORD_IDS, WORD_TAGS, LABEL2ID)
        preds = [l if l != IGNORE_INDEX else 0 for l in labels]
        self.assertEqual(predictions_to_word_tags(WORD_IDS, preds, ID2LABEL, 3), WORD_TAGS)

    def test_truncated_words_default_to_outside(self):
        # Only words 0 and 1 survived truncation; word 2 becomes O
        word_ids = [None, 0, 1, None]
        preds = [0, LABEL2ID["B-Task"], LABEL2ID["I-Task"], 0]
        self.assertEqual(predictions_to_word_tags(word_ids, preds, ID2LABEL, 3),
                         ["B-Task", "I-Task", "O"])


# ---------------------------------------------------------------------------
# Real tokenizer (skipped if unavailable)
# ---------------------------------------------------------------------------

def _load_tokenizer():
    """Return the BERT-mini tokenizer, or None if it cannot be loaded."""
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("prajjwal1/bert-mini")
    except Exception:  # library missing, no internet, or model not cached
        return None


TOKENIZER = _load_tokenizer()


@unittest.skipIf(TOKENIZER is None, "BERT-mini tokenizer not available")
class TestWithRealTokenizer(unittest.TestCase):
    """End-to-end check of encode_examples() with the real tokenizer."""

    def test_encode_and_recover(self):
        example = {
            "tokens": ["We", "apply", "conditional", "random", "fields", "to",
                       "electrolaryngeal", "speech", "(", "NAM", ")", "."],
            "tags": ["O", "O", "B-Method", "I-Method", "I-Method", "O",
                     "B-Material", "I-Material", "O", "B-Material", "O", "O"],
        }
        features, n_truncated = encode_examples([example], TOKENIZER, LABEL2ID)
        feat = features[0]

        self.assertEqual(n_truncated, 0)
        self.assertEqual(len(feat["input_ids"]), len(feat["labels"]))

        # Gold labels mapped back through the alignment must equal the original tags
        preds = [l if l != IGNORE_INDEX else 0 for l in feat["labels"]]
        recovered = predictions_to_word_tags(feat["word_ids"], preds, ID2LABEL, len(example["tokens"]))
        self.assertEqual(recovered, example["tags"])

    def test_truncation_is_counted(self):
        example = {"tokens": ["word"] * 50, "tags": ["O"] * 50}
        _, n_truncated = encode_examples([example], TOKENIZER, LABEL2ID, max_length=10)
        self.assertEqual(n_truncated, 1)


if __name__ == "__main__":
    unittest.main()