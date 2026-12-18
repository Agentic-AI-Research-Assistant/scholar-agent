"""Rebuild data/processed/corpus.jsonl exactly as retrieval/data_prep.ipynb does (corpus part).

Reads the BEIR SciFact corpus from data/raw/scifact/ (downloaded by
extraction/biomed_sample.py), or from the Hugging Face Hub if that copy is missing.

Usage (from the repo root):  python -m retrieval.build_corpus
"""
from pathlib import Path

import pandas as pd

RAW_CORPUS = Path("data/raw/scifact/scifact/corpus.jsonl")
OUT_PATH = Path("data/processed/corpus.jsonl")


def model_text(title, abstract):
    """Title and abstract as one string, exactly as in data_prep.ipynb."""
    sep = " " if title.rstrip()[-1:] in (".", "?", "!") else ". "
    return title + sep + abstract


def build(corpus):
    """Raw BEIR corpus ('_id', 'title', 'text') -> retrieval corpus columns."""
    corpus = corpus.copy()
    corpus["model_text"] = [model_text(t, a) for t, a in zip(corpus["title"], corpus["text"])]
    docs = corpus.rename(columns={"_id": "doc_id", "text": "abstract"})
    docs["doc_id"] = docs["doc_id"].astype(str)
    docs["source_url"] = None
    return docs[["doc_id", "title", "abstract", "model_text", "source_url"]]


def load_raw():
    """The local BEIR SciFact corpus if present, otherwise the Hugging Face copy."""
    if RAW_CORPUS.exists():
        print(f"Reading {RAW_CORPUS}")
        return pd.read_json(RAW_CORPUS, lines=True, dtype={"_id": str})
    from datasets import load_dataset
    print("Downloading BeIR/scifact from the Hugging Face Hub")
    return load_dataset("BeIR/scifact", "corpus", split="corpus").to_pandas()


def main():
    docs = build(load_raw())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    docs.to_json(OUT_PATH, orient="records", lines=True, force_ascii=False)
    print(f"Saved {len(docs)} documents to {OUT_PATH}")


if __name__ == "__main__":
    main()