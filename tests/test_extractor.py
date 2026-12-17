"""Tests for extractor.py. None of them need a trained model or PyTorch."""

import numpy as np

from extraction.extractor import EntityExtractor, split_sentences, tags_to_spans, tokenize


def words(text):
    return [w for w, _, _ in tokenize(text)]


def test_tokenize_offsets_match_text():
    text = "We use context-free grammars (CFGs), e.g. for parsing."
    for word, start, end in tokenize(text):
        assert text[start:end] == word


def test_tokenize_keeps_abbreviations_and_decimals_whole():
    assert words("F1 rose to 0.675, e.g. on SciERC (Luan et al., 2018).") == [
        "F1", "rose", "to", "0.675", ",", "e.g.", "on", "SciERC",
        "(", "Luan", "et al.", ",", "2018", ")", "."]


def test_split_sentences_at_real_boundaries_only():
    text = "We use BERT, e.g. for tagging. It works well. 3 models agree."
    sentences = [[w for w, _, _ in s] for s in split_sentences(tokenize(text))]
    assert sentences == [["We", "use", "BERT", ",", "e.g.", "for", "tagging", "."],
                         ["It", "works", "well", "."],
                         ["3", "models", "agree", "."]]


def test_split_sentences_cuts_long_runs():
    tokens = tokenize(" ".join(["word"] * 25))
    assert [len(s) for s in split_sentences(tokens, max_words=10)] == [10, 10, 5]


def test_tags_to_spans():
    tags = ["B-Task", "I-Task", "O", "B-Method", "B-Metric", "I-Metric"]
    assert tags_to_spans(tags) == [("Task", 0, 1), ("Method", 3, 3), ("Metric", 4, 5)]


def test_tags_to_spans_handles_invalid_bio():
    # A stray I- opens an entity; a type change splits it
    assert tags_to_spans(["I-Task", "I-Method", "O"]) == [("Task", 0, 0), ("Method", 1, 1)]


def test_extract_many_maps_entities_to_characters():
    labels = ["O", "B-Method", "I-Method", "B-Task", "I-Task"]
    gold = {"BERT": "B-Method", "named": "B-Task", "entity": "I-Task", "recognition": "I-Task"}

    # A stand-in extractor whose 'models' return one-hot probabilities
    extractor = EntityExtractor.__new__(EntityExtractor)
    extractor.labels, extractor.rules = labels, None
    extractor.models = [None, None]
    eye = np.eye(len(labels))
    extractor._word_probabilities = lambda model, sentences: [
        np.array([eye[labels.index(gold.get(w, "O"))] for w in s]) for s in sentences]

    docs = [{"doc_id": "d1", "score": 0.9,
             "text": "We train BERT. It does named entity recognition."},
            {"doc_id": "d2", "score": 0.5, "text": ""},
            ("d3", "Nothing here.")]
    result = extractor.extract_many(docs)

    assert result == [
        {"doc_id": "d1", "entity_type": "Method", "text": "BERT", "start": 9, "end": 13},
        {"doc_id": "d1", "entity_type": "Task", "text": "named entity recognition",
         "start": 23, "end": 47}]
    for entity in result:
        assert docs[0]["text"][entity["start"]:entity["end"]] == entity["text"]
    assert extractor.extract("BERT", doc_id="x")[0]["doc_id"] == "x"