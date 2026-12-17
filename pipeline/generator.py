"""
generator.py

The three LLM steps of the system (the gray boxes in the system diagram):

    generate()      Writes a short answer from the retrieved abstracts only,
                    citing an abstract after every sentence, like [4983].
                    The extracted entities are given as key concepts.
    split_claims()  Splits the answer into single claims, each with the
                    abstracts it cites, so verification can check them one by one.
    revise()        Rewrites the answer once, fixing or removing the claims
                    verification could not support.

Every citation is checked against the retrieved abstracts: an ID the
model made up is dropped, never passed on (README: "never a fabricated
citation").
"""

from collections import defaultdict

MAX_CONCEPTS_PER_DOC = 15

SYSTEM = ("You are a scientific research assistant. You answer only from the abstracts "
          "you are given, never from outside knowledge. Reply with JSON only.")

ANSWER_RULES = """Rules:
- Write a concise answer of 2 to 6 sentences.
- End every sentence with the IDs of the abstracts that support it, in square brackets, like [4983] or [4983][12240507].
- Cite only the IDs listed above, and only for what that abstract actually says.
- If the abstracts do not answer the question, say so in one sentence without a citation.

Answer with JSON: {"answer": "..."}"""


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

def format_sources(docs, entities):
    """
    The retrieved abstracts as prompt text, each with its key concepts.

    Args:
        docs (list[dict]): Retrieval results ('doc_id', 'title', 'text').
        entities (list[dict]): Entity spans from the extractor.

    Returns:
        str: One block per abstract.
    """
    concepts = defaultdict(dict)  # doc_id -> {text: entity_type}, first type wins
    for entity in entities:
        concepts[entity["doc_id"]].setdefault(entity["text"], entity["entity_type"])

    blocks = []
    for doc in docs:
        block = f"[{doc['doc_id']}] {doc.get('title', '')}\n{doc['text']}"
        found = list(concepts[doc["doc_id"]].items())[:MAX_CONCEPTS_PER_DOC]
        if found:
            block += "\nKey concepts: " + "; ".join(f"{text} ({kind})" for text, kind in found)
        blocks.append(block)
    return "\n\n".join(blocks)


def clean_ids(ids, valid_ids):
    """Keep only IDs of retrieved abstracts, as strings, without duplicates."""
    kept = []
    for doc_id in ids or []:
        doc_id = str(doc_id).strip().strip("[]")
        if doc_id in valid_ids and doc_id not in kept:
            kept.append(doc_id)
    return kept


# ---------------------------------------------------------------------------
# The three steps
# ---------------------------------------------------------------------------

def generate(llm, question, docs, entities):
    """
    Write a cited answer from the retrieved abstracts.

    Args:
        llm: An object with json(system, user) -> dict (see llm.py).
        question (str): The user's question.
        docs (list[dict]): Retrieval results.
        entities (list[dict]): Entity spans for those abstracts.

    Returns:
        str: The answer, with [doc_id] citations.
    """
    user = (f"Question: {question}\n\nAbstracts:\n\n{format_sources(docs, entities)}\n\n"
            f"{ANSWER_RULES}")
    return str(llm.json(SYSTEM, user).get("answer", "")).strip()


def split_claims(llm, answer, valid_ids):
    """
    Split an answer into single claims that can be checked one by one.

    Args:
        llm: An object with json(system, user) -> dict.
        answer (str): The answer, with [doc_id] citations.
        valid_ids (set[str]): IDs of the retrieved abstracts.

    Returns:
        list[dict]: {"claim_id", "text", "doc_ids"} per claim; doc_ids
        holds only retrieved abstracts and may be empty.
    """
    user = f"""Split this answer into single factual claims, each one checkable on its own against a scientific abstract.

Answer:
{answer}

Rules:
- Each claim is one short, self-contained sentence without citation brackets.
- Give each claim the abstract IDs cited in the sentence it came from.
- Leave out sentences that make no factual claim, such as saying the abstracts do not answer the question.

Answer with JSON: {{"claims": [{{"text": "...", "doc_ids": ["4983"]}}]}}"""
    claims = []
    for entry in llm.json(SYSTEM, user).get("claims", []):
        text = str(entry.get("text", "")).strip() if isinstance(entry, dict) else ""
        if text:
            claims.append({"claim_id": len(claims) + 1, "text": text,
                           "doc_ids": clean_ids(entry.get("doc_ids"), valid_ids)})
    return claims


def revise(llm, question, docs, entities, answer, flagged):
    """
    Rewrite the answer so the flagged claims are corrected or removed.

    Args:
        llm: An object with json(system, user) -> dict.
        question (str): The user's question.
        docs (list[dict]): Retrieval results.
        entities (list[dict]): Entity spans for those abstracts.
        answer (str): The previous answer.
        flagged (list[dict]): Claims verification could not support.

    Returns:
        str: The revised answer, with [doc_id] citations.
    """
    problems = "\n".join(f"- {c['text']} (cited: {', '.join(c['doc_ids']) or 'nothing'}; "
                         f"{c.get('reason', 'not supported')})" for c in flagged)
    user = (f"Question: {question}\n\nAbstracts:\n\n{format_sources(docs, entities)}\n\n"
            f"Previous answer:\n{answer}\n\n"
            f"These claims were not supported by the abstracts they cite:\n{problems}\n\n"
            "Rewrite the answer: correct each of these claims so its cited abstract supports it, "
            "or remove it. Keep everything else.\n\n" + ANSWER_RULES)
    return str(llm.json(SYSTEM, user).get("answer", "")).strip()