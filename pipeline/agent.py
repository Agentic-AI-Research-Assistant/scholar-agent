"""
agent.py

The full Scholar Agent pipeline, as in the system diagram:

    question -> retrieval -> entity extraction -> generator -> claim splitting
             -> verification -> (revise once if a claim is unsupported) -> cited answer

Each component is passed in, so any of them can be swapped or left out:
    retrieve    retrieval/infer.py's retrieve(), or the TF-IDF stand-in below
    extractor   extraction.extractor.EntityExtractor
    llm         pipeline.llm.LLM (generator, claim splitting, revision)
    verifier    verification's Verifier (verify_batch), or None to skip

Without a verifier the pipeline still answers, with every claim marked
unchecked (supported = None) and no revision.

Settings (API key, model, paths, k, support threshold) come from .env
in the repo root, see .env.example and pipeline/config.py; command-line
options override them.

Usage (from the repo root):
    python -m pipeline.agent "Does glucose restriction extend lifespan in yeast?"
    python -m pipeline.agent "..." --retriever tfidf --no-verify --json
"""

import argparse
import json
from pathlib import Path

from pipeline import config
from pipeline.generator import generate, revise, split_claims

# Fixed in retrieval/infer.py, which loads it on import; checked here only
# to decide whether the trained retriever is available
RETRIEVER_DIR = config.REPO_ROOT / "checkpoints/retrieval/hardneg_seed44/best"


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------

class ScholarAgent:
    """
    Answers a research question with cited, verified claims.

    Args:
        retrieve (callable): retrieve(query, k) -> list of {doc_id, score, title, text}.
        extractor: Has extract_many(docs) -> entity spans, or None to skip.
        llm: Has json(system, user) -> dict.
        verifier: Has verify_batch([(claim, evidence)]) -> [{label, score, evidence}],
            or None to skip verification.
        k (int): Abstracts to retrieve.
        min_support_score (float): A claim counts as supported only if
            a cited abstract gets SUPPORT with at least this score.
        max_revisions (int): Revision rounds for unsupported claims.
    """

    def __init__(self, retrieve, extractor, llm, verifier=None, k=5,
                 min_support_score=0.5, max_revisions=1):
        self.retrieve = retrieve
        self.extractor = extractor
        self.llm = llm
        self.verifier = verifier
        self.k = k
        self.min_support_score = min_support_score
        self.max_revisions = max_revisions

    def answer(self, question):
        """
        Run the whole pipeline for one question.

        Returns:
            dict: question, sources, entities, answer, revised, claims
            (each with its verification results and a 'supported' flag),
            and citations (claim_id, doc_id, evidence_text) for supported claims.
        """
        docs = self.retrieve(question, k=self.k)
        result = {"question": question,
                  "sources": [{k: d[k] for k in ("doc_id", "score", "title") if k in d} for d in docs],
                  "entities": [], "answer": "", "revised": False, "claims": [], "citations": []}
        if not docs:
            result["answer"] = "No relevant abstracts were found for this question."
            return result

        entities = self.extractor.extract_many(docs) if self.extractor else []
        answer = generate(self.llm, question, docs, entities)
        claims = self._check(answer, docs)

        for _ in range(self.max_revisions):
            flagged = [c for c in claims if c["supported"] is False]
            if not flagged:
                break
            answer = revise(self.llm, question, docs, entities, answer, flagged)
            claims = self._check(answer, docs)
            result["revised"] = True

        result.update(entities=entities, answer=answer, claims=claims)
        result["citations"] = [{"claim_id": v["claim_id"], "doc_id": v["doc_id"],
                                "evidence_text": v["evidence_text"]}
                               for c in claims if c["supported"]
                               for v in c["verification"] if self._supports(v)]
        return result

    def _supports(self, v):
        return v["label"] == "SUPPORT" and v["score"] >= self.min_support_score

    def _check(self, answer, docs):
        """Split an answer into claims and verify each against the abstracts it cites."""
        texts = {d["doc_id"]: d["text"] for d in docs}
        claims = split_claims(self.llm, answer, set(texts))
        for claim in claims:
            claim["verification"] = []
            claim["supported"] = None

        if self.verifier is None:
            return claims

        pairs, owners = [], []
        for claim in claims:
            for doc_id in claim["doc_ids"]:
                pairs.append((claim["text"], texts[doc_id]))
                owners.append((claim, doc_id))
        outputs = self.verifier.verify_batch(pairs) if pairs else []

        for (claim, doc_id), out in zip(owners, outputs):
            claim["verification"].append({
                "claim_id": claim["claim_id"], "doc_id": doc_id, "label": out["label"],
                "score": round(float(out["score"]), 4), "evidence_text": out.get("evidence", "")})
        for claim in claims:
            claim["supported"] = any(self._supports(v) for v in claim["verification"])
            if not claim["supported"]:
                claim["reason"] = ("no valid citation" if not claim["doc_ids"] else
                                   "contradicted or not supported by its cited abstract")
        return claims


# ---------------------------------------------------------------------------
# Loading the components
# ---------------------------------------------------------------------------

def tfidf_retriever(corpus_path=None):
    """
    A keyword stand-in for the trained retriever, with the same output.
    Lets the pipeline run before the retriever weights are available.
    """
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer

    corpus_path = corpus_path or config.CORPUS_PATH
    if not Path(corpus_path).exists():
        raise SystemExit(f"{corpus_path} is missing. Run: python -m retrieval.build_corpus")
    corpus = pd.read_json(corpus_path, lines=True, dtype={"doc_id": str})
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    matrix = vectorizer.fit_transform(corpus["model_text"])

    def retrieve(query, k=5):
        if not query.strip():
            return []
        scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
        return [{"doc_id": corpus.at[i, "doc_id"], "score": round(float(scores[i]), 4),
                 "title": corpus.at[i, "title"], "text": corpus.at[i, "abstract"]}
                for i in scores.argsort()[::-1][:k]]
    return retrieve


def load_retriever(kind):
    """The trained retriever if its weights are present (or requested), else TF-IDF."""
    if kind == "trained" or (kind == "auto" and RETRIEVER_DIR.is_dir() and any(RETRIEVER_DIR.iterdir())):
        from retrieval.infer import retrieve  # loads the model and embeds the corpus
        return retrieve, "trained retriever"
    return tfidf_retriever(), "TF-IDF stand-in (trained retriever weights not found)"


def load_verifier(checkpoint):
    """Shreyas's Verifier, or None with the reason it is unavailable."""
    try:
        from verification.infer import Verifier
    except ImportError as err:
        return None, f"verification/infer.py could not be imported ({err})"
    if not Path(checkpoint).exists():
        return None, f"no verification checkpoint at {checkpoint}"
    return Verifier(checkpoint_dir=str(checkpoint)), None


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def print_result(result):
    marks = {True: "✓", False: "✗", None: "?"}
    print(f"\nQuestion: {result['question']}\n\nSources:")
    for s in result["sources"]:
        print(f"  [{s['doc_id']}] {s.get('title', '')[:90]}  ({s.get('score')})")
    print(f"\nAnswer{' (revised once)' if result['revised'] else ''}:\n  {result['answer']}\n\nClaims:")
    for c in result["claims"]:
        checks = ", ".join(f"{v['doc_id']}: {v['label']} {v['score']}" for v in c["verification"])
        cited = ", ".join(c["doc_ids"]) or "no citation"
        print(f"  {marks[c['supported']]} {c['text']}  [{cited}]" + (f"  ({checks})" if checks else ""))
    print(f"\n{len(result['entities'])} entities extracted from {len(result['sources'])} abstracts.")


def main():
    from extraction.extractor import EntityExtractor
    from pipeline.llm import LLM

    parser = argparse.ArgumentParser(description="Answer a research question with verified citations.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=config.TOP_K, help="Abstracts to retrieve")
    parser.add_argument("--model", default=config.OPENAI_MODEL, help="OpenAI model for generation")
    parser.add_argument("--retriever", choices=("auto", "trained", "tfidf"), default="auto")
    parser.add_argument("--no-verify", action="store_true", help="Skip verification")
    parser.add_argument("--verifier-checkpoint", type=Path, default=config.VERIFIER_DIR)
    parser.add_argument("--min-support-score", type=float, default=config.MIN_SUPPORT_SCORE)
    parser.add_argument("--json", action="store_true", help="Print the full result as JSON")
    args = parser.parse_args()

    retrieve, retriever_name = load_retriever(args.retriever)
    verifier, reason = (None, "skipped (--no-verify)") if args.no_verify else \
        load_verifier(args.verifier_checkpoint)
    print(f"Retrieval: {retriever_name}")
    print(f"Verification: {'on' if verifier else 'off, ' + reason}")

    agent = ScholarAgent(retrieve, EntityExtractor(model_root=config.EXTRACTOR_DIR),
                         LLM(model=args.model), verifier,
                         k=args.k, min_support_score=args.min_support_score)
    result = agent.answer(args.question)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print_result(result)


if __name__ == "__main__":
    main()