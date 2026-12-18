"""
agent.py

The full Scholar Agent pipeline, as in the system diagram:

    question -> retrieval -> entity extraction -> generator -> claim splitting
             -> verification -> (revise once if a claim is unsupported) -> cited answer

The orchestration is a LangGraph graph, built in pipeline/graph.py;
'python -m pipeline.agent --graph' prints it as a Mermaid diagram.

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
import sys
from pathlib import Path

from pipeline import config
from pipeline.graph import build_graph



# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------

class ScholarAgent:
    """
    Answers a research question with cited, verified claims.

    The steps and the revision loop are a LangGraph graph (pipeline/graph.py);
    this class builds it once and turns its final state into the result.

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
        self.min_support_score = min_support_score
        self.graph = build_graph(retrieve, extractor, llm, verifier, k=k,
                                 min_support_score=min_support_score,
                                 max_revisions=max_revisions)

    def run(self, question, k=None, on_step=None, query=None):
        """
        Run the pipeline, reporting each finished step.

        Args:
            question (str): The research question.
            k (int, optional): Abstracts to retrieve for this question.
            on_step (callable, optional): Called as on_step(step_name, state)
                after each graph node, e.g. to show progress in a UI.
            query (str, optional): Text to retrieve with, if it should differ
                from the question (e.g. a bare claim).

        Returns:
            dict: The same result as answer().
        """
        state = {"question": question}
        if k:
            state["k"] = k
        if query:
            state["query"] = query
        for chunk in self.graph.stream(dict(state), stream_mode="updates"):
            for step, update in chunk.items():
                state.update(update or {})
                if on_step:
                    on_step(step, state)
        return self._result(state)

    def answer(self, question):
        """
        Run the whole pipeline for one question.

        Returns:
            dict: question, sources (with their abstract text), entities,
            answer, revised, claims (each with its verification results and
            a 'supported' flag), removed_claims (unsupported after the last
            revision), and citations (claim_id, doc_id, evidence_text) for
            supported claims.
        """
        return self.run(question)

    def _result(self, state):
        claims = state.get("claims", [])
        return {
            "question": state["question"],
            "sources": [{k: d[k] for k in ("doc_id", "score", "title", "text") if k in d}
                        for d in state.get("docs", [])],
            "entities": state.get("entities", []),
            "answer": state.get("answer", ""),
            "revised": state.get("revisions", 0) > 0,
            "claims": claims,
            "removed_claims": state.get("removed_claims", []),
            "checked_claims": state.get("checked", []),
            "citations": [{"claim_id": v["claim_id"], "doc_id": v["doc_id"],
                           "evidence_text": v["evidence_text"]}
                          for c in claims if c["supported"] for v in c["verification"]
                          if v["label"] == "SUPPORT" and v["score"] >= self.min_support_score],
        }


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
    """The trained retriever from RETRIEVER_DIR (.env) if its weights are there, else TF-IDF."""
    if kind == "trained" or (kind == "auto" and (config.RETRIEVER_DIR / "config.json").exists()):
        from pipeline.retriever import DenseRetriever
        retriever = DenseRetriever(config.RETRIEVER_DIR, config.CORPUS_PATH)
        return retriever.retrieve, (f"trained retriever from {config.RETRIEVER_DIR} "
                                    f"(pooling {'+'.join(retriever.modes)})")
    return tfidf_retriever(), f"TF-IDF stand-in (no retriever weights in {config.RETRIEVER_DIR})"


def load_verifier(checkpoint):
    """Shreyas's Verifier, or None with the reason it is unavailable."""
    # infer.py imports its neighbours as top-level modules (from dataset import ...),
    # as when run inside verification/, so that folder must be on the import path
    verification_dir = str(config.REPO_ROOT / "verification")
    if verification_dir not in sys.path:
        sys.path.append(verification_dir)
    try:
        from verification.infer import Verifier
    except ImportError as err:
        return None, f"verification/infer.py could not be imported ({err})"
    if not Path(checkpoint).exists():
        return None, f"no verification checkpoint at {checkpoint}"
    return Verifier(checkpoint_dir=str(checkpoint)), None


def build_system(retriever="auto", verify=True, model=None):
    """
    Load every component once and assemble the agent.

    Args:
        retriever (str): 'auto', 'trained' or 'tfidf'.
        verify (bool): Load the verifier (if its code and weights are there).
        model (str, optional): OpenAI model; defaults to OPENAI_MODEL.

    Returns:
        tuple: (ScholarAgent, info) where info describes what was loaded:
        retriever, verifier (None if off), verifier_note, model.
    """
    from extraction.extractor import EntityExtractor
    from pipeline.llm import LLM

    retrieve, retriever_name = load_retriever(retriever)
    verifier, reason = (None, "switched off") if not verify else load_verifier(config.VERIFIER_DIR)
    llm = LLM(model=model)
    agent = ScholarAgent(retrieve, EntityExtractor(model_root=config.EXTRACTOR_DIR), llm, verifier,
                         k=config.TOP_K, min_support_score=config.MIN_SUPPORT_SCORE)
    info = {"retriever": retriever_name, "verifier": "on" if verifier else None,
            "verifier_note": reason, "model": llm.model}
    return agent, info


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
    for c in result.get("removed_claims", []):
        print(f"  removed: {c['text']}  ({c.get('reason', 'not supported')})")
    print(f"\n{len(result['entities'])} entities extracted from {len(result['sources'])} abstracts.")


def main():
    from extraction.extractor import EntityExtractor
    from pipeline.llm import LLM

    parser = argparse.ArgumentParser(description="Answer a research question with verified citations.")
    parser.add_argument("question", nargs="?", help="The research question")
    parser.add_argument("--graph", action="store_true", help="Print the pipeline graph (Mermaid) and exit")
    parser.add_argument("--k", type=int, default=config.TOP_K, help="Abstracts to retrieve")
    parser.add_argument("--model", default=config.OPENAI_MODEL, help="OpenAI model for generation")
    parser.add_argument("--retriever", choices=("auto", "trained", "tfidf"), default="auto")
    parser.add_argument("--no-verify", action="store_true", help="Skip verification")
    parser.add_argument("--verifier-checkpoint", type=Path, default=config.VERIFIER_DIR)
    parser.add_argument("--min-support-score", type=float, default=config.MIN_SUPPORT_SCORE)
    parser.add_argument("--json", action="store_true", help="Print the full result as JSON")
    args = parser.parse_args()

    if args.graph:
        dummy = ScholarAgent(lambda q, k: [], None, None)
        print(dummy.graph.get_graph().draw_mermaid())
        return
    if not args.question:
        parser.error("a question is required (or use --graph)")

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