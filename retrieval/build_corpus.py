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
    """
    Join title and abstract into the one string the model encodes.

    Uses a space if the title already ends with . ? or !, otherwise ". ",
    so we never get a double period. Same as in data_prep.ipynb.

    Args:
        title (str): Paper title.
        abstract (str): Paper abstract.

    Returns:
        str: The combined text.
    """
    sep = " " if title.rstrip()[-1:] in (".", "?", "!") else ". "
    return title + sep + abstract


def build(corpus):
    """
    Turn the raw BEIR corpus into the team's corpus format.

    Args:
        corpus (pd.DataFrame): Raw BEIR corpus with '_id', 'title' and 'text'.

    Returns:
        pd.DataFrame: Columns doc_id (str), title, abstract, model_text and
        source_url. Title and abstract are left untouched.
    """
    corpus = corpus.copy()
    corpus["model_text"] = [model_text(t, a) for t, a in zip(corpus["title"], corpus["text"])]
    docs = corpus.rename(columns={"_id": "doc_id", "text": "abstract"})
    docs["doc_id"] = docs["doc_id"].astype(str)
    docs["source_url"] = None
    return docs[["doc_id", "title", "abstract", "model_text", "source_url"]]


def load_raw():
    """
    Load the raw BEIR SciFact corpus.

    Returns:
        pd.DataFrame: The local copy in data/raw/scifact/ if it exists,
        otherwise the BeIR/scifact corpus from the Hugging Face Hub.
    """
    if RAW_CORPUS.exists():
        print(f"Reading {RAW_CORPUS}")
        return pd.read_json(RAW_CORPUS, lines=True, dtype={"_id": str})
    from datasets import load_dataset
    print("Downloading BeIR/scifact from the Hugging Face Hub")
    return load_dataset("BeIR/scifact", "corpus", split="corpus").to_pandas()


def main():
    """Build the corpus and save it to data/processed/corpus.jsonl."""
    docs = build(load_raw())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    docs.to_json(OUT_PATH, orient="records", lines=True, force_ascii=False)
    print(f"Saved {len(docs)} documents to {OUT_PATH}")


if __name__ == "__main__":
    main()