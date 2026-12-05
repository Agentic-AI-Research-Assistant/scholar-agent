"""Retrieval for scholar-agent.

    from retrieval.infer import retrieve
    results = retrieve("Glucose restriction extends lifespan in yeast.", k=5)
    # -> [{"doc_id": "...", "score": 0.71, "title": "...", "text": "<original abstract>"}, ...]

Model: all-MiniLM-L6-v2 fine-tuned with mined hard negatives (hardneg_seed44,
chosen by best val nDCG@10). Searches the full SciFact corpus (5,183 abstracts).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "processed" / "corpus.jsonl"
MODEL_PATH = ROOT / "checkpoints" / "retrieval" / "hardneg_seed44" / "best"
EMB_PATH = MODEL_PATH.parent / "corpus_emb.npy"  # cached corpus vectors (gitignored)

_model = None
_corpus = None
_corpus_emb = None


def _load():
    """Load model, corpus and corpus embeddings once."""
    global _model, _corpus, _corpus_emb
    if _model is not None:
        return
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train it first (retrieval/train.ipynb).")

    _corpus = pd.read_json(CORPUS_PATH, lines=True, dtype={"doc_id": str})
    _model = SentenceTransformer(str(MODEL_PATH))
    _model.max_seq_length = 256

    emb = np.load(EMB_PATH) if EMB_PATH.exists() else None
    if emb is None or emb.shape[0] != len(_corpus):  # missing or stale cache -> re-encode
        emb = _model.encode(_corpus["model_text"].tolist(), batch_size=64,
                            normalize_embeddings=True, show_progress_bar=True)
        np.save(EMB_PATH, emb)
    _corpus_emb = torch.from_numpy(emb)


def retrieve(query: str, k: int = 5) -> list[dict]:
    """Return the top-k abstracts for a query, best first.

    Each result: {"doc_id", "score", "title", "text"}; text is the original abstract.
    Empty query or k <= 0 -> [].
    """
    if not isinstance(query, str) or not query.strip() or k <= 0:
        return []
    _load()

    q_emb = torch.from_numpy(_model.encode([query], normalize_embeddings=True))
    hits = util.semantic_search(q_emb, _corpus_emb, top_k=min(k, len(_corpus)))[0]

    results = []
    for h in hits:
        row = _corpus.iloc[h["corpus_id"]]  # corpus_id = row position in the embedding matrix
        results.append({
            "doc_id": row["doc_id"],
            "score": round(float(h["score"]), 4),
            "title": row["title"],
            "text": row["abstract"],
        })
    return results


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "Glucose restriction extends lifespan in yeast."
    print("QUERY:", question)
    for i, r in enumerate(retrieve(question, k=5), start=1):
        print(f"{i}. [{r['doc_id']}] {r['score']:.3f}  {r['title'][:90]}")
