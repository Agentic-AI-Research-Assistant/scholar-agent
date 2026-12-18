"""
retriever.py

Loads the trained retriever with plain Hugging Face transformers and
searches the corpus, giving the same results as retrieval/infer.py.

Why not sentence-transformers: the model was saved with
sentence-transformers 6.x, whose saved files name classes that older
versions (5.x, the newest that works with transformers 4.x) don't have.
The steps those files describe are simple, so this module does them
directly and works with any version:

    1. Encode with the BERT model in the folder (max 256 tokens, as in infer.py).
    2. Pool the token vectors as recorded in its pooling config (1_Pooling/).
    3. L2-normalize, so a dot product is the cosine similarity
       (infer.py encodes with normalize_embeddings=True).
    4. Return the top-k abstracts in the retrieval contract format:
       doc_id, score, title, text (the original abstract).

The folder comes from RETRIEVER_DIR in .env (pipeline/config.py).

Usage (from the repo root):
    python -m pipeline.retriever "Glucose restriction extends lifespan in yeast."
    python -m pipeline.retriever --eval               # nDCG@10, Recall@10 on SciFact test
    python -m pipeline.retriever --eval --split val   # on the notebook's validation split
"""

import argparse
import json
import math
from pathlib import Path

from pipeline import config

MAX_LENGTH = 256  # as retrieval/infer.py sets model.max_seq_length

# Pooling modes in the order sentence-transformers concatenates them
POOLING_ORDER = ("cls", "max", "mean", "mean_sqrt_len", "lasttoken")
POOLING_ALIASES = {
    "cls": "cls", "cls_token": "cls",
    "max": "max", "max_tokens": "max",
    "mean": "mean", "mean_tokens": "mean",
    "mean_sqrt_len": "mean_sqrt_len", "mean_sqrt_len_tokens": "mean_sqrt_len",
    "lasttoken": "lasttoken", "last_token": "lasttoken",
}

SCIFACT_DIR = config.REPO_ROOT / "data/raw/scifact/scifact"


# ---------------------------------------------------------------------------
# Reading the saved configuration (pure Python, testable without a model)
# ---------------------------------------------------------------------------

def read_pooling(model_dir):
    """
    The pooling modes recorded in the model folder.

    Handles both the per-mode flags of sentence-transformers 5.x
    ("pooling_mode_mean_tokens": true) and a single "pooling_mode" key.

    Args:
        model_dir (Path): The retriever folder.

    Returns:
        list[str]: Modes in concatenation order, e.g. ["mean"].
    """
    model_dir = Path(model_dir)
    modules = json.loads((model_dir / "modules.json").read_text(encoding="utf-8"))
    folder = next((m["path"] for m in modules if "pool" in m.get("type", "").lower()), "1_Pooling")
    cfg = json.loads((model_dir / folder / "config.json").read_text(encoding="utf-8"))

    if "pooling_mode" in cfg:
        raw = cfg["pooling_mode"]
        names = [raw] if isinstance(raw, str) else list(raw)
    else:
        names = [key[len("pooling_mode_"):] for key, on in cfg.items()
                 if key.startswith("pooling_mode_") and on is True]

    modes = set()
    for name in names:
        if name not in POOLING_ALIASES:
            raise ValueError(f"Unsupported pooling mode {name!r} in {model_dir / folder}")
        modes.add(POOLING_ALIASES[name])
    if not modes:
        raise ValueError(f"No pooling mode found in {model_dir / folder / 'config.json'}")
    return [m for m in POOLING_ORDER if m in modes]


def default_prompt(model_dir):
    """
    The prompt sentence-transformers would add in front of every text.

    Args:
        model_dir (Path): The retriever folder.

    Returns:
        str: The default prompt, or "" if the model does not set one
        (our MiniLM does not).
    """
    path = Path(model_dir) / "config_sentence_transformers.json"
    if not path.exists():
        return ""
    cfg = json.loads(path.read_text(encoding="utf-8"))
    name = cfg.get("default_prompt_name")
    return (cfg.get("prompts") or {}).get(name, "") if name else ""


def ndcg_at_k(ranked_ids, relevant, k=10):
    """
    nDCG@k with the relevance grades in `relevant` (doc_id -> grade).

    Args:
        ranked_ids (list[str]): Retrieved doc_ids, best first.
        relevant (dict): Gold relevance per doc_id.
        k (int): Cutoff.

    Returns:
        float: Between 0 and 1.
    """
    dcg = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked_ids[:k]))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


# ---------------------------------------------------------------------------
# The retriever (needs PyTorch)
# ---------------------------------------------------------------------------

def pool(hidden, mask, modes):
    """
    Combine token vectors into one vector per text, as sentence-transformers' Pooling does.

    Args:
        hidden (torch.Tensor): Token vectors, shape (batch, tokens, dim).
        mask (torch.Tensor): Attention mask, 1 for real tokens and 0 for padding.
        modes (list[str]): Pooling modes from read_pooling(), e.g. ["mean"].

    Returns:
        torch.Tensor: One vector per text; modes are concatenated if there are several.
    """
    import torch

    mask_f = mask.unsqueeze(-1).to(hidden.dtype)
    parts = []
    for mode in modes:
        if mode == "cls":
            parts.append(hidden[:, 0])
        elif mode == "max":
            parts.append(hidden.masked_fill(mask_f == 0, -1e9).max(dim=1).values)
        elif mode in ("mean", "mean_sqrt_len"):
            summed = (hidden * mask_f).sum(dim=1)
            counts = mask_f.sum(dim=1).clamp(min=1e-9)
            parts.append(summed / counts if mode == "mean" else summed / counts.sqrt())
        elif mode == "lasttoken":
            last = mask.sum(dim=1) - 1  # right padding
            parts.append(hidden[torch.arange(hidden.size(0)), last])
    return torch.cat(parts, dim=-1)


class DenseRetriever:
    """
    The trained retriever over the processed corpus.

    Args:
        model_dir (Path): The retriever folder (default: RETRIEVER_DIR from .env).
        corpus_path (Path): The corpus from retrieval/build_corpus.py.
        device (str, optional): 'cuda' or 'cpu'; picked automatically if None.
        batch_size (int): Texts per forward pass.
    """

    def __init__(self, model_dir=None, corpus_path=None, device=None, batch_size=64):
        import pandas as pd
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_dir = Path(model_dir or config.RETRIEVER_DIR)
        corpus_path = Path(corpus_path or config.CORPUS_PATH)
        if not (self.model_dir / "config.json").exists():
            raise FileNotFoundError(f"No retriever model in {self.model_dir} (set RETRIEVER_DIR in .env)")
        if not corpus_path.exists():
            raise FileNotFoundError(f"{corpus_path} is missing. Run: python -m retrieval.build_corpus")

        self.modes = read_pooling(self.model_dir)
        self.prompt = default_prompt(self.model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModel.from_pretrained(self.model_dir).to(self.device).eval()

        self.corpus = pd.read_json(corpus_path, lines=True, dtype={"doc_id": str})
        self.doc_emb = self.encode(self.corpus["model_text"].tolist())

    def encode(self, texts):
        """
        Encode texts into unit-length embeddings.

        Args:
            texts (list[str]): Queries or abstracts.

        Returns:
            torch.Tensor: One normalized row per text, on the model's device.
        """
        import torch

        out = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = [self.prompt + t for t in texts[start:start + self.batch_size]]
                enc = self.tokenizer(batch, padding=True, truncation=True,
                                     max_length=MAX_LENGTH, return_tensors="pt").to(self.device)
                hidden = self.model(**enc).last_hidden_state
                emb = pool(hidden, enc["attention_mask"], self.modes)
                out.append(torch.nn.functional.normalize(emb, p=2, dim=1))
        return torch.cat(out)

    def search(self, queries, k=5):
        """
        Score every abstract against each query and keep the best k.

        Args:
            queries (list[str]): Claims or questions.
            k (int): Abstracts to keep per query.

        Returns:
            list[list[tuple]]: For each query, (corpus row, cosine score)
            pairs, best first.
        """
        import torch

        scores = self.encode(queries) @ self.doc_emb.T
        top = torch.topk(scores, k=min(k, scores.size(1)), dim=1)
        return [list(zip(idx.tolist(), val.tolist())) for idx, val in zip(top.indices, top.values)]

    def retrieve(self, query, k=5):
        """
        The k most similar abstracts, in the same format as retrieval/infer.py.

        Args:
            query (str): A claim or research question.
            k (int): How many abstracts to return.

        Returns:
            list[dict]: doc_id, score, title, text (the original abstract).
        """
        if not query.strip():
            return []
        return [{"doc_id": self.corpus.at[i, "doc_id"], "score": round(float(s), 4),
                 "title": self.corpus.at[i, "title"], "text": self.corpus.at[i, "abstract"]}
                for i, s in self.search([query], k)[0]]


# ---------------------------------------------------------------------------
# Command line: one query, or the SciFact test evaluation
# ---------------------------------------------------------------------------

def load_qrels(split):
    """
    Relevance judgments for a split, as retrieval/data_prep.ipynb defines them.

    'test' is the official SciFact test set. 'train' and 'val' split the
    official training questions exactly like the notebook (cell 27):
    sorted question IDs, train_test_split(test_size=0.15, random_state=42).

    Returns:
        dict: query_id -> {doc_id: grade}.
    """
    import csv

    source = "test" if split == "test" else "train"
    qrels = {}
    with open(SCIFACT_DIR / "qrels" / f"{source}.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])
    if split == "test":
        return qrels

    from sklearn.model_selection import train_test_split
    tr_qids, val_qids = train_test_split(sorted(qrels), test_size=0.15, random_state=42)
    keep = set(val_qids if split == "val" else tr_qids)
    return {q: rel for q, rel in qrels.items() if q in keep}


def evaluate(retriever, split="test", k=10):
    """
    Score the retriever on a SciFact split.

    Args:
        retriever (DenseRetriever): The loaded retriever.
        split (str): 'test', 'val' or 'train' (see load_qrels).
        k (int): Cutoff for both metrics.

    Returns:
        tuple: (number of queries, mean nDCG@k, mean Recall@k).
    """
    qrels = load_qrels(split)
    queries = {}
    with open(SCIFACT_DIR / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if str(q["_id"]) in qrels:
                queries[str(q["_id"])] = q["text"]

    ids = list(queries)
    results = retriever.search([queries[q] for q in ids], k)
    ndcg, recall = [], []
    for qid, hits in zip(ids, results):
        ranked = [retriever.corpus.at[i, "doc_id"] for i, _ in hits]
        relevant = {d: g for d, g in qrels[qid].items() if g > 0}
        ndcg.append(ndcg_at_k(ranked, relevant, k))
        recall.append(len(set(ranked) & set(relevant)) / len(relevant))
    return len(ids), sum(ndcg) / len(ndcg), sum(recall) / len(recall)


def main():
    """Search for one query, or with --eval score the retriever on a SciFact split."""
    parser = argparse.ArgumentParser(description="Search the corpus with the trained retriever.")
    parser.add_argument("query", nargs="?", default="Glucose restriction extends lifespan in yeast.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--eval", action="store_true", help="Score on SciFact (see --split)")
    parser.add_argument("--split", choices=("test", "val", "train"), default="test",
                        help="Questions to score: official test, or the notebook's val/train split")
    args = parser.parse_args()

    retriever = DenseRetriever()
    print(f"Loaded {retriever.model_dir} on {retriever.device}: pooling {'+'.join(retriever.modes)}"
          f"{', prompt ' + repr(retriever.prompt) if retriever.prompt else ''}, "
          f"{len(retriever.corpus)} abstracts")
    if args.eval:
        n, ndcg, recall = evaluate(retriever, args.split)
        print(f"SciFact {args.split} ({n} queries): nDCG@10 {ndcg:.4f}, Recall@10 {recall:.4f}")
        return
    for hit in retriever.retrieve(args.query, k=args.k):
        print(hit["doc_id"], hit["score"], hit["title"][:80])


if __name__ == "__main__":
    main()