"""
graph.py

The Scholar Agent pipeline as a LangGraph state graph, mirroring the
system diagram:

    START -> retrieve -> extract -> generate -> verify -> finalize -> END
                |                                 |   ^
                v                                 v   |
            no_sources -> END                   revise (at most max_revisions times)

Nodes share one state dict (AgentState). Each node reads what it needs
and returns only the keys it changes; LangGraph merges them.

Retries happen at two levels:
    - Inside each OpenAI call (pipeline/llm.py): rate limits, server and
      network errors, with exponential backoff.
    - Per node (RetryPolicy below): the generator and reviser are run
      again if the model returns an empty answer.
The revision loop itself is the 'verify -> revise -> verify' cycle,
bounded by max_revisions.

finalize makes sure the user only sees what was checked: if some claims
are still unsupported after the last revision, the answer is rebuilt
from the supported claims alone, and the removed ones are reported.
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from pipeline.generator import generate, revise, split_claims


class EmptyReply(Exception):
    """The model answered with valid JSON but no answer text."""


class AgentState(TypedDict, total=False):
    question: str
    query: str            # text to retrieve with (optional; defaults to the question)
    k: int                # abstracts to retrieve (optional; defaults to the graph's k)
    docs: list            # retrieval results: doc_id, score, title, text
    entities: list        # entity spans from the extractor
    answer: str           # current answer, with [doc_id] citations
    claims: list          # claims of the current answer, with verification
    revisions: int        # revision rounds done so far
    removed_claims: list  # unsupported claims taken out by finalize
    checked: list         # every claim verified, in every round (for evaluation)


def check_claims(llm, verifier, answer, docs, supports):
    """
    Split an answer into claims and verify each against the abstracts it cites.

    Args:
        llm: Has json(system, user) -> dict.
        verifier: Has verify_batch(pairs), or None to leave claims unchecked.
        answer (str): The answer with [doc_id] citations.
        docs (list[dict]): Retrieval results.
        supports (callable): Decides whether one verification result supports.

    Returns:
        list[dict]: Claims with 'verification' results and a 'supported'
        flag (None when there is no verifier).
    """
    texts = {d["doc_id"]: d["text"] for d in docs}
    claims = split_claims(llm, answer, set(texts))
    for claim in claims:
        claim["verification"], claim["supported"] = [], None
    if verifier is None:
        return claims

    pairs, owners = [], []
    for claim in claims:
        for doc_id in claim["doc_ids"]:
            pairs.append((claim["text"], texts[doc_id]))
            owners.append((claim, doc_id))
    outputs = verifier.verify_batch(pairs) if pairs else []

    for (claim, doc_id), out in zip(owners, outputs):
        claim["verification"].append({
            "claim_id": claim["claim_id"], "doc_id": doc_id, "label": out["label"],
            "score": round(float(out["score"]), 4), "evidence_text": out.get("evidence", "")})
    for claim in claims:
        claim["supported"] = any(supports(v) for v in claim["verification"])
        if not claim["supported"]:
            claim["reason"] = ("no valid citation" if not claim["doc_ids"] else
                               "contradicted or not supported by its cited abstract")
    return claims


def build_graph(retrieve, extractor, llm, verifier=None, k=5,
                min_support_score=0.5, max_revisions=1):
    """
    Build and compile the pipeline graph.

    Args:
        retrieve (callable): retrieve(query, k) -> retrieval results.
        extractor: Has extract_many(docs), or None to skip extraction.
        llm: Has json(system, user) -> dict.
        verifier: Has verify_batch(pairs), or None to skip verification.
        k (int): Abstracts to retrieve.
        min_support_score (float): Minimum SUPPORT score that counts.
        max_revisions (int): Revision rounds for unsupported claims.

    Returns:
        A compiled LangGraph graph; call .invoke({"question": ...}).
    """
    def supports(v):
        return v["label"] == "SUPPORT" and v["score"] >= min_support_score

    # --- nodes -------------------------------------------------------------

    def retrieve_node(state):
        return {"docs": retrieve(state.get("query") or state["question"], k=state.get("k") or k)}

    def no_sources_node(state):
        return {"answer": "No relevant abstracts were found for this question.",
                "claims": [], "entities": [], "revisions": 0, "removed_claims": [], "checked": []}

    def extract_node(state):
        return {"entities": extractor.extract_many(state["docs"]) if extractor else []}

    def generate_node(state):
        answer = generate(llm, state["question"], state["docs"], state["entities"])
        if not answer:
            raise EmptyReply("The generator returned no answer.")
        return {"answer": answer, "revisions": 0}

    def verify_node(state):
        claims = check_claims(llm, verifier, state["answer"], state["docs"], supports)
        round_ = state.get("revisions", 0)
        checked = (state.get("checked") or []) + [dict(c, round=round_) for c in claims]
        return {"claims": claims, "checked": checked}

    def revise_node(state):
        flagged = [c for c in state["claims"] if c["supported"] is False]
        answer = revise(llm, state["question"], state["docs"], state["entities"],
                        state["answer"], flagged)
        if not answer:
            raise EmptyReply("The reviser returned no answer.")
        return {"answer": answer, "revisions": state["revisions"] + 1}

    def finalize_node(state):
        claims = state["claims"]
        removed = [c for c in claims if c["supported"] is False]
        if not removed:  # all supported, or unchecked without a verifier
            return {"removed_claims": []}
        kept = [c for c in claims if c["supported"]]
        if not kept:
            answer = ("The retrieved abstracts did not support any of the generated claims, "
                      "so no answer can be given with confidence.")
        else:
            # Rebuild from verified claims only, each cited by the abstracts that support it
            sentences = []
            for c in kept:
                ids = [v["doc_id"] for v in c["verification"] if supports(v)]
                sentences.append(c["text"].rstrip(". ") + ". " + "".join(f"[{i}]" for i in ids))
            answer = " ".join(sentences)
        answer += f" ({len(removed)} unsupported claim{'s' if len(removed) > 1 else ''} removed.)"
        return {"answer": answer, "claims": kept, "removed_claims": removed}

    # --- routing -----------------------------------------------------------

    def after_retrieve(state):
        return "extract" if state["docs"] else "no_sources"

    def after_verify(state):
        flagged = any(c["supported"] is False for c in state["claims"])
        return "revise" if flagged and state["revisions"] < max_revisions else "finalize"

    # --- wiring ------------------------------------------------------------

    retry_empty = RetryPolicy(max_attempts=2, retry_on=EmptyReply)
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("no_sources", no_sources_node)
    graph.add_node("extract", extract_node)
    graph.add_node("generate", generate_node, retry_policy=retry_empty)
    graph.add_node("verify", verify_node)
    graph.add_node("revise", revise_node, retry_policy=retry_empty)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", after_retrieve, ["extract", "no_sources"])
    graph.add_edge("no_sources", END)
    graph.add_edge("extract", "generate")
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges("verify", after_verify, ["revise", "finalize"])
    graph.add_edge("revise", "verify")
    graph.add_edge("finalize", END)
    return graph.compile()