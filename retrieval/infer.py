"""
infer.py

Retrieval for the agent (Member 1). Given a claim or question, returns the
most similar abstracts from the SciFact corpus.

The model is all-MiniLM-L6-v2 fine-tuned with hard negatives (seed 44, the
best run on validation nDCG@10, see train.ipynb). The model and the corpus
embeddings are loaded once, when this file is imported, so every call to
retrieve() only has to encode the query.

Usage (from the repo root):
    python retrieval/infer.py

    from retrieval.infer import retrieve
    hits = retrieve("Glucose restriction extends lifespan in yeast.", k=5)
"""

import pandas as pd
from sentence_transformers import SentenceTransformer, util

# Run from the repo root (paths are relative to it)
MODEL_PATH = "checkpoints/retrieval/hardneg_seed44/best"
CORPUS_PATH = "data/processed/corpus.jsonl"

# Load once, when the file is imported
model = SentenceTransformer(MODEL_PATH)
model.max_seq_length = 256
corpus = pd.read_json(CORPUS_PATH, lines=True, dtype={"doc_id": str})
corpus_emb = model.encode(corpus["model_text"].tolist(), batch_size=64,
                          convert_to_tensor=True, normalize_embeddings=True)


def retrieve(query, k=5):
    """
    Find the k abstracts most similar to a query.

    Scores are cosine similarities, since both the query and the corpus
    embeddings are normalized.

    Args:
        query (str): A claim or research question.
        k (int): How many abstracts to return.

    Returns:
        list[dict]: One dict per abstract, best first, with keys
        doc_id (str), score (float), title (str) and text (the original
        abstract, so Member 2's character offsets still line up).
        An empty or blank query returns an empty list.
    """
    if not query.strip():
        return []
    query_emb = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
    hits = util.semantic_search(query_emb, corpus_emb, top_k=k)[0]

    results = []
    for h in hits:
        row = corpus.iloc[h["corpus_id"]]          # corpus_id = row number
        results.append({
            "doc_id": row["doc_id"],
            "score": round(float(h["score"]), 4),
            "title": row["title"],
            "text": row["abstract"],               # original abstract (Member 2's offsets)
        })
    return results


if __name__ == "__main__":
    for r in retrieve("Glucose restriction extends lifespan in yeast.", k=5):
        print(r["doc_id"], r["score"], r["title"][:80])