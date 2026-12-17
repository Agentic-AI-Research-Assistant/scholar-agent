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