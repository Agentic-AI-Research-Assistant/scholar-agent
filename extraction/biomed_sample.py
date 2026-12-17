"""
biomed_sample.py

Draws the biomedical test sample for measuring domain shift: abstracts
from the system's own corpus (BEIR SciFact, the corpus retrieval
searches), to be labeled by hand with the SciERC entity types in
extraction/annotate.html.

Steps:
    1. Downloads the BEIR SciFact corpus into data/raw/scifact/ (once),
       unless --corpus points to a local corpus.jsonl.
    2. Draws N abstracts at random with a fixed seed, skipping very
       short and very long records, so the sample is reproducible.
    3. Writes data/processed/biomed_eval/sample.jsonl, one abstract per
       line: {"doc_id", "title", "text"}. doc_id is the corpus '_id',
       the same ID retrieval returns.

Usage (from the repo root):
    python -m extraction.biomed_sample [--n 25] [--seed 0]
"""

import argparse
import json
import random
import urllib.request
import zipfile
from pathlib import Path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CORPUS_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
RAW_DIR = Path("data/raw/scifact")
DEFAULT_CORPUS = RAW_DIR / "scifact" / "corpus.jsonl"
OUT_PATH = Path("data/processed/biomed_eval/sample.jsonl")

# Skip near-empty records, and keep labeling time per abstract reasonable
MIN_WORDS = 80
MAX_WORDS = 400


# ---------------------------------------------------------------------------
# Loading and sampling
# ---------------------------------------------------------------------------

def load_corpus(path=DEFAULT_CORPUS):
    """
    Read the corpus, downloading BEIR SciFact first if it is missing.

    Args:
        path (Path): A BEIR corpus.jsonl ('_id', 'title', 'text' per line).

    Returns:
        list[dict]: One record per document.
    """
    path = Path(path)
    if not path.exists():
        if path != DEFAULT_CORPUS:
            raise FileNotFoundError(path)
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        archive = RAW_DIR / "scifact.zip"
        print(f"Downloading {CORPUS_URL}")
        urllib.request.urlretrieve(CORPUS_URL, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(RAW_DIR)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def draw_sample(records, n, seed, min_words=MIN_WORDS, max_words=MAX_WORDS):
    """
    Draw a reproducible random sample of abstracts.

    Args:
        records (list[dict]): Corpus records with '_id', 'title', 'text'.
        n (int): Number of abstracts to draw.
        seed (int): Random seed.
        min_words, max_words (int): Length limits for eligible abstracts.

    Returns:
        list[dict]: {"doc_id", "title", "text"} per sampled abstract.
    """
    eligible = [r for r in records
                if min_words <= len(r.get("text", "").split()) <= max_words]
    # Fix the order first, so the sample does not depend on the file's order
    eligible.sort(key=lambda r: str(r["_id"]))
    if len(eligible) < n:
        raise ValueError(f"Only {len(eligible)} abstracts are {min_words}-{max_words} words long.")
    chosen = random.Random(seed).sample(eligible, n)
    return [{"doc_id": str(r["_id"]), "title": r.get("title", ""), "text": r["text"]}
            for r in chosen]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Draw the biomedical labeling sample.")
    parser.add_argument("--n", type=int, default=25, help="Abstracts to draw (default: 25)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS,
                        help="A local BEIR corpus.jsonl (default: download SciFact)")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--force", action="store_true",
                        help="Overwrite an existing sample (its labels would no longer match)")
    args = parser.parse_args()

    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} already exists. Labels are tied to it; "
                         "use --force only if you mean to start over.")

    records = load_corpus(args.corpus)
    sample = draw_sample(records, args.n, args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in sample:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    words = sum(len(r["text"].split()) for r in sample)
    print(f"Drew {len(sample)} of {len(records)} abstracts (seed {args.seed}), "
          f"{words} words in total. Saved {args.out}")


if __name__ == "__main__":
    main()