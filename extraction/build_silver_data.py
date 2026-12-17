"""
build_silver_data.py

Turns the silver-labeled biomedical abstracts into BIO training data in
the same format as data/processed/scierc_bio, so train_ner.py can use it.

Each abstract is split into words and sentences exactly as the extractor
does at inference time, and its entities become word-level BIO tags.
Abstracts are split into train and dev by document, never by sentence,
so no abstract is in both.

Outputs:
    data/processed/biomed_silver/   Biomedical only: train.jsonl, dev.jsonl, labels.json
    data/processed/scierc_biomed/   SciERC train + biomedical train, SciERC dev +
                                    biomedical dev, SciERC test, labels.json

Usage (from the repo root, after llm_label.py):
    python -m extraction.build_silver_data [--dev-docs 30]
"""

import argparse
import json
import random
import shutil
from pathlib import Path

from extraction.extractor import split_sentences, tokenize

SILVER_DIR = Path("data/processed/biomed_silver")
SCIERC_DIR = Path("data/processed/scierc_bio")
MIXED_DIR = Path("data/processed/scierc_biomed")


def to_bio_examples(doc):
    """
    BIO examples, one per sentence, for one labeled abstract.

    Args:
        doc (dict): A row of silver.jsonl, with 'text' and 'entities'.

    Returns:
        list[dict]: {"doc_id", "tokens", "tags"} per sentence.
    """
    examples = []
    for sentence in split_sentences(tokenize(doc["text"])):
        tags = ["O"] * len(sentence)
        for entity in doc["entities"]:
            inside = [i for i, (_, s, e) in enumerate(sentence)
                      if s >= entity["start"] and e <= entity["end"]]
            for n, i in enumerate(inside):
                tags[i] = ("B-" if n == 0 else "I-") + entity["entity_type"]
        examples.append({"doc_id": doc["doc_id"], "tokens": [w for w, _, _ in sentence], "tags": tags})
    return examples


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Build BIO training data from the silver labels.")
    parser.add_argument("--dev-docs", type=int, default=30, help="Abstracts held out for dev")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    docs = read_jsonl(SILVER_DIR / "silver.jsonl")
    random.Random(args.seed).shuffle(docs)
    dev_docs, train_docs = docs[:args.dev_docs], docs[args.dev_docs:]

    splits = {"train": [ex for d in train_docs for ex in to_bio_examples(d)],
              "dev": [ex for d in dev_docs for ex in to_bio_examples(d)]}

    # The label list must be identical to SciERC's, so every model shares one output layer
    labels = json.loads((SCIERC_DIR / "labels.json").read_text(encoding="utf-8"))
    unknown = {t for exs in splits.values() for ex in exs for t in ex["tags"]} - set(labels)
    if unknown:
        raise SystemExit(f"Tags not in SciERC's labels.json: {sorted(unknown)}")

    for name, examples in splits.items():
        write_jsonl(SILVER_DIR / f"{name}.jsonl", examples)
    shutil.copy(SCIERC_DIR / "labels.json", SILVER_DIR / "labels.json")

    MIXED_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("train", "dev"):
        write_jsonl(MIXED_DIR / f"{name}.jsonl", read_jsonl(SCIERC_DIR / f"{name}.jsonl") + splits[name])
    shutil.copy(SCIERC_DIR / "test.jsonl", MIXED_DIR / "test.jsonl")
    shutil.copy(SCIERC_DIR / "labels.json", MIXED_DIR / "labels.json")

    for name, examples in splits.items():
        n_ent = sum(t.startswith("B-") for ex in examples for t in ex["tags"])
        docs_n = len(train_docs if name == "train" else dev_docs)
        print(f"biomedical {name}: {docs_n} abstracts, {len(examples)} sentences, {n_ent} entities")
    print(f"Saved {SILVER_DIR} (biomedical only) and {MIXED_DIR} (SciERC + biomedical)")


if __name__ == "__main__":
    main()