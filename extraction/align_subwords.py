"""
align_subwords.py

Aligns word-level BIO tags with the subword tokens produced by a BERT
tokenizer, and maps subword predictions back to word-level tags.

Why this is needed:
    BERT splits words into smaller WordPiece units (e.g. "electrolaryngeal"
    may become "electro", "##lar", "##yn", "##geal") and adds special
    tokens ([CLS], [SEP]) and padding. The model predicts one label per
    subword, but SciERC labels, and the evaluation, are per WORD.

Alignment policy (the standard approach for BERT token classification):
    - The FIRST subword of each word gets that word's tag.
    - Special tokens, padding and the remaining subwords of a word get
      the ignore index (-100), so they are excluded from the loss.
    - Predictions are read back from the first subword of each word,
      giving exactly one predicted tag per word for evaluation.
    An option labels every subword instead (continuation pieces get the
    I- tag of the word's entity); it is off by default.

The core functions only need the `word_ids` list that a fast Hugging
Face tokenizer returns, so they can be tested without downloading a
model. Only encode_examples() needs a real tokenizer.

Usage (inside the training script):
    from extraction.align_subwords import encode_examples
    features, n_truncated = encode_examples(examples, tokenizer, label2id)
"""

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Label value that PyTorch's CrossEntropyLoss skips by default
IGNORE_INDEX = -100

# Longest SciERC sentence is 101 words; 256 subwords leaves ample room
DEFAULT_MAX_LENGTH = 256


# ---------------------------------------------------------------------------
# Word tags -> subword labels
# ---------------------------------------------------------------------------

def align_labels(word_ids, word_tags, label2id, label_all_subwords=False):
    """
    Build one training label per subword from the word-level BIO tags.

    Args:
        word_ids (list[int or None]): For each subword, the index of the
            word it came from, or None for special tokens and padding.
            This is what tokenizer(...).word_ids() returns.
        word_tags (list[str]): One BIO tag per word.
        label2id (dict): Maps each tag string to its integer ID.
        label_all_subwords (bool): If False (default), only the first
            subword of each word is labelled. If True, continuation
            subwords are labelled too, using the I- form of the tag.

    Returns:
        list[int]: One label ID per subword, with IGNORE_INDEX where the
        position should not contribute to the loss.
    """
    labels = []
    previous_word = None  # word index of the previous subword

    for word_idx in word_ids:
        if word_idx is None:
            # [CLS], [SEP] and padding never carry a label
            labels.append(IGNORE_INDEX)
        elif word_idx != previous_word:
            # First subword of a new word: use the word's own tag
            labels.append(label2id[word_tags[word_idx]])
        elif label_all_subwords:
            # Continuation subword: B-X becomes I-X, I-X and O stay the same
            tag = word_tags[word_idx]
            if tag.startswith("B-"):
                tag = "I-" + tag[2:]
            labels.append(label2id[tag])
        else:
            # Continuation subword, excluded from the loss
            labels.append(IGNORE_INDEX)
        previous_word = word_idx

    return labels


# ---------------------------------------------------------------------------
# Subword predictions -> word tags
# ---------------------------------------------------------------------------

def predictions_to_word_tags(word_ids, pred_ids, id2label, num_words):
    """
    Turn one prediction per subword back into one tag per word.

    Each word takes the prediction made at its first subword, matching
    how the labels were aligned during training. Words lost to
    truncation get 'O', so the output always has one tag per word and
    can be scored against the gold tags.

    Args:
        word_ids (list[int or None]): Subword-to-word mapping from the tokenizer.
        pred_ids (list[int]): Predicted label ID for each subword
            (e.g. the argmax of the model's logits).
        id2label (dict): Maps each label ID back to its tag string.
        num_words (int): Number of words in the original sentence.

    Returns:
        list[str]: One predicted BIO tag per word.
    """
    word_tags = ["O"] * num_words  # default for words that were truncated
    previous_word = None

    for word_idx, pred in zip(word_ids, pred_ids):
        # Read only the first subword of each word
        if word_idx is not None and word_idx != previous_word:
            word_tags[word_idx] = id2label[int(pred)]
        previous_word = word_idx

    return word_tags


# ---------------------------------------------------------------------------
# Encoding a whole split
# ---------------------------------------------------------------------------

def encode_examples(examples, tokenizer, label2id,
                    max_length=DEFAULT_MAX_LENGTH, label_all_subwords=False):
    """
    Tokenize BIO examples and attach aligned subword labels.

    Args:
        examples (list[dict]): Examples from convert_bio.py, each with
            'tokens' (list of words) and 'tags' (one BIO tag per word).
        tokenizer: A Hugging Face FAST tokenizer (needed for word_ids()).
        label2id (dict): Maps each tag string to its integer ID.
        max_length (int): Maximum subword sequence length, including
            special tokens. Longer sentences are truncated.
        label_all_subwords (bool): Passed on to align_labels().

    Returns:
        tuple: (features, n_truncated) where features is a list of dicts
        with input_ids, attention_mask, labels and word_ids, and
        n_truncated counts sentences that did not fit in max_length.
    """
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required, because word_ids() is used for alignment.")

    features = []
    n_truncated = 0

    for ex in examples:
        # is_split_into_words tells the tokenizer the input is already split into words
        enc = tokenizer(ex["tokens"], is_split_into_words=True,
                        truncation=True, max_length=max_length)
        word_ids = enc.word_ids()

        # If the last word is missing, the sentence was cut off
        seen_words = {w for w in word_ids if w is not None}
        if len(seen_words) < len(ex["tokens"]):
            n_truncated += 1

        features.append({
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": align_labels(word_ids, ex["tags"], label2id, label_all_subwords),
            # Kept so predictions can be mapped back to words at evaluation time
            "word_ids": word_ids,
        })

    return features, n_truncated