"""
extractor.py

Inference interface for the entity extractor: raw text in, entities
with character offsets out. This is the one part of the extraction
package that the rest of Scholar Agent should call.

The default model is the domain-adapted ensemble: five BERT-medium
models trained on SciERC plus 370 silver-labeled biomedical abstracts
(build_silver_data.py), their word probabilities averaged, then
constrained BIO decoding (the 'ensemble/constrained' variant of
improve_ner.py). Test strict F1 (evaluate_biomed.py):
    SciERC-only models:        SciERC 0.675, biomedical 0.357
    SciERC + biomedical:       SciERC 0.661, biomedical 0.549  (default)
Pass model_root="experiments/ner/medium/final" for the SciERC-only models.

Steps for each text:
    1. Split it into words, keeping each word's character offsets.
    2. Group the words into sentences, since SciERC (and so the
       models) work sentence by sentence.
    3. Run every model on all sentences, average the probabilities,
       and decode them into valid BIO tags.
    4. Turn the tags into entities and map them back to characters.

Usage:
    from extraction.extractor import EntityExtractor

    extractor = EntityExtractor()                     # loads the five models once
    entities = extractor.extract(abstract, doc_id="d1")
    entities = extractor.extract_many(retrieval_results)

    extract_many() takes the retrieval results directly: dicts with
    'doc_id' and 'text' (other keys, such as 'score', are ignored), or
    (doc_id, text) pairs. Each entity follows the team's Entity span
    contract (see README.md):
        {"doc_id": "d1", "entity_type": "Method",
         "text": "heuristic learning of phrase translations",
         "start": 42, "end": 83}
    where text == the document's text[start:end].

Quick check from the repo root:
    python -m extraction.extractor "We present a framework for ..."
"""

import re
import sys
from pathlib import Path

import numpy as np

from extraction.align_subwords import IGNORE_INDEX, encode_examples
from extraction.decoding import build_transition_rules, decode


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Domain-adapted ensemble, since the system's corpus is biomedical
DEFAULT_MODEL_ROOT = Path("experiments/ner/medium_biomed/final")

# Weighting mode of the reported final system ('sqrt' or 'none'; both
# scored the same, see improvements.json)
DEFAULT_MODE = "sqrt"

# Longest SciERC training sentence is 101 words; longer runs of text
# without a sentence break are cut into pieces of this size
MAX_WORDS = 80

# Word pattern, close to SciERC's tokenization. Alternatives are tried
# in order, so abbreviations and decimals are kept whole before the
# general word and punctuation rules apply.
TOKEN_PATTERN = re.compile(
    r"(?:[A-Za-z]\.){2,}"                          # e.g.  i.e.  U.S.
    r"|(?:et al|Figs?|Eqs?|vs|approx|resp|cf)\."   # et al.  Fig.  vs.
    r"|\d+(?:[.,]\d+)+"                            # 0.675  1,000
    r"|\w+(?:-\w+)*"                               # words, context-free
    r"|[^\w\s]"                                    # each punctuation mark
)

SENTENCE_END = {".", "!", "?"}


# ---------------------------------------------------------------------------
# Text -> words -> sentences (pure Python, testable without a model)
# ---------------------------------------------------------------------------

def tokenize(text):
    """
    Split text into words, keeping where each one is in the text.

    Args:
        text (str): Raw text, such as an abstract.

    Returns:
        list[tuple]: (word, start, end) per word, with text[start:end] == word.
    """
    return [(m.group(), m.start(), m.end()) for m in TOKEN_PATTERN.finditer(text)]


def split_sentences(tokens, max_words=MAX_WORDS):
    """
    Group words into sentences.

    A sentence ends at '.', '!' or '?' when the next word starts with a
    capital letter or a digit, or when the text ends. Abbreviations such
    as 'e.g.' are single words (see TOKEN_PATTERN), so they never end a
    sentence. Very long sentences are cut at max_words.

    Args:
        tokens (list[tuple]): Output of tokenize().
        max_words (int): Maximum words per sentence.

    Returns:
        list[list[tuple]]: The tokens of each sentence, in order.
    """
    sentences, current = [], []
    for i, token in enumerate(tokens):
        current.append(token)
        following = tokens[i + 1][0] if i + 1 < len(tokens) else None
        ends = token[0] in SENTENCE_END and (
            following is None or following[0].isupper() or following[0].isdigit())
        if ends or len(current) == max_words:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


def tags_to_spans(tags):
    """
    Turn one sentence's BIO tags into entity spans.

    Also handles tag sequences that are not valid BIO (an entity opening
    with I-), so it works with argmax decoding too.

    Args:
        tags (list[str]): One BIO tag per word.

    Returns:
        list[tuple]: (type, first_word, last_word) per entity, inclusive.
    """
    spans, start, entity_type = [], None, None
    for i, tag in enumerate(list(tags) + ["O"]):  # "O" closes a final entity
        # Close the open entity unless this word continues it
        if start is not None and tag != f"I-{entity_type}":
            spans.append((entity_type, start, i - 1))
            start = None
        # Open a new entity at B-, or at a stray I-
        if start is None and tag[:2] in ("B-", "I-"):
            start, entity_type = i, tag[2:]
    return spans


# ---------------------------------------------------------------------------
# The extractor (needs PyTorch)
# ---------------------------------------------------------------------------

class EntityExtractor:
    """
    The final entity extraction system, loaded once and reused.

    Args:
        model_root (Path): Folder holding the final runs.
        mode (str): Weighting mode whose runs form the ensemble.
        device (str, optional): 'cuda' or 'cpu'; picked automatically if None.
        batch_size (int): Sentences per forward pass.
    """

    def __init__(self, model_root=DEFAULT_MODEL_ROOT, mode=DEFAULT_MODE,
                 device=None, batch_size=32):
        import torch
        from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                                  DataCollatorForTokenClassification)

        self.model_dirs = sorted(Path(model_root).glob(f"{mode}_*/model"))
        if not self.model_dirs:
            raise FileNotFoundError(f"No '{mode}_*' models in {model_root}. "
                                    "Run from the repo root, or pass model_root.")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size

        # All runs fine-tune the same base model, so they share one tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dirs[0])
        self.collator = DataCollatorForTokenClassification(
            self.tokenizer, label_pad_token_id=IGNORE_INDEX)
        self.models = [AutoModelForTokenClassification.from_pretrained(d).to(self.device).eval()
                       for d in self.model_dirs]

        # Averaging probabilities only makes sense if every model orders the labels the same way
        self.labels = self._label_list(self.models[0])
        for model_dir, model in zip(self.model_dirs, self.models):
            if self._label_list(model) != self.labels:
                raise ValueError(f"{model_dir} uses a different label order.")
        self.label2id = {label: i for i, label in enumerate(self.labels)}
        self.rules = build_transition_rules(self.labels)

    @staticmethod
    def _label_list(model):
        id2label = model.config.id2label
        return [id2label[i] for i in range(len(id2label))]

    def _word_probabilities(self, model, sentences):
        """
        Label probabilities for every word of every sentence, from one model.

        Mirrors word_probabilities() in improve_ner.py, but uses a model
        that is already loaded, and needs no gold tags.

        Args:
            model: A loaded token classification model.
            sentences (list[list[str]]): The words of each sentence.

        Returns:
            list[np.ndarray]: Shape (num_words, num_labels) per sentence.
        """
        import torch

        # encode_examples() expects tags; 'O' marks the first subword of
        # each word, which is where probabilities are read
        examples = [{"tokens": words, "tags": ["O"] * len(words)} for words in sentences]
        features, _ = encode_examples(examples, self.tokenizer, self.label2id)

        results = []
        with torch.no_grad():
            for start in range(0, len(features), self.batch_size):
                batch_feats = [{k: f[k] for k in ("input_ids", "attention_mask", "labels")}
                               for f in features[start:start + self.batch_size]]
                batch = {k: v.to(self.device) for k, v in self.collator(batch_feats).items()}
                labels = batch.pop("labels")
                probs = torch.softmax(model(**batch).logits, dim=-1)
                for p, l in zip(probs.cpu().numpy(), labels.cpu().numpy()):
                    results.append(p[l != IGNORE_INDEX])

        # Words lost to subword truncation (very rare at MAX_WORDS) count as 'O'
        outside = np.eye(len(self.labels))[self.label2id["O"]]
        for i, words in enumerate(sentences):
            missing = len(words) - len(results[i])
            if missing > 0:
                results[i] = np.vstack([results[i], np.tile(outside, (missing, 1))])
        return results

    def predict_tags(self, sentences):
        """
        BIO tags for pre-split sentences, from the full ensemble.

        Args:
            sentences (list[list[str]]): The words of each sentence.

        Returns:
            list[list[str]]: One BIO tag per word, per sentence.
        """
        if not sentences:
            return []
        # One pass per model over all sentences, then the ensemble average
        per_model = [self._word_probabilities(model, sentences) for model in self.models]
        return [decode(np.mean([model_probs[i] for model_probs in per_model], axis=0),
                       self.labels, constrained=True, rules=self.rules)
                for i in range(len(sentences))]

    def extract_many(self, documents):
        """
        Find the entities in several documents, batched together.

        Args:
            documents (list): Dicts with 'doc_id' and 'text', such as
                retrieval results, or (doc_id, text) pairs.

        Returns:
            list[dict]: Entity spans in the team contract format
            ('doc_id', 'entity_type', 'text', 'start', 'end'; character
            offsets into the original text, end exclusive), grouped by
            document in input order. A document without entities
            contributes nothing.
        """
        pairs = [(d["doc_id"], d["text"]) if isinstance(d, dict) else tuple(d)
                 for d in documents]

        # Pool the sentences of all documents, remembering where each came from
        sentences, owners = [], []
        for doc_id, text in pairs:
            for sentence in split_sentences(tokenize(text)):
                sentences.append([word for word, _, _ in sentence])
                owners.append((doc_id, text, sentence))
        if not sentences:
            return []

        entities = []
        for tags, (doc_id, text, sentence) in zip(self.predict_tags(sentences), owners):
            for entity_type, first, last in tags_to_spans(tags):
                start, end = sentence[first][1], sentence[last][2]
                entities.append({"doc_id": doc_id, "entity_type": entity_type,
                                 "text": text[start:end], "start": start, "end": end})
        return entities

    def extract(self, text, doc_id=None):
        """
        Find the entities in one text.

        Args:
            text (str): Raw text, such as an abstract.
            doc_id (str, optional): Stored on every entity.

        Returns:
            list[dict]: Its entities, as in extract_many().
        """
        return self.extract_many([(doc_id, text)])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    """Print the entities of the text given on the command line."""
    text = " ".join(sys.argv[1:]) or (
        "We present a framework for the fast computation of lexical affinity models. "
        "Experiments show that heuristic learning of phrase translations improves BLEU.")
    extractor = EntityExtractor()
    print(f"Loaded {len(extractor.models)} models on {extractor.device}\n")
    for entity in extractor.extract(text):
        print(f"{entity['entity_type']:<22}{entity['start']:>5}-{entity['end']:<5} {entity['text']}")


if __name__ == "__main__":
    main()