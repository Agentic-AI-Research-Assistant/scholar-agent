"""
apply_labels.py

Turns phrase-level labels into the biomedical gold file, with exact
character offsets.

The labels (data/processed/biomed_eval/llm_labels.json) list, for each
abstract, the phrases to label and their entity types. Every listed
phrase is labeled at each place it occurs as whole words, using the same
word splitting as the extractor. Where two listed phrases overlap, the
longer one wins, so 'prostate cancer cells' (Material) takes precedence
over 'prostate cancer' (OtherScientificTerm) inside it.

The output has the same format as annotate.html's export, so it can be
opened there to review or correct the labels:
    data/processed/biomed_eval/biomed_gold.jsonl
    {"doc_id", "title", "text", "done", "entities": [entity span, ...]}

Usage (from the repo root):
    python -m extraction.apply_labels
"""

import argparse
import json
from pathlib import Path

from extraction.extractor import tokenize

EVAL_DIR = Path("data/processed/biomed_eval")
ENTITY_TYPES = {"Task", "Method", "Metric", "Material", "OtherScientificTerm", "Generic"}


def find_phrase(text, phrase, starts, ends):
    """
    Find every whole-word occurrence of a phrase in a text.

    Args:
        text (str): The abstract.
        phrase (str): The exact phrase to find.
        starts, ends (set[int]): Character offsets where words start / end.

    Returns:
        list[tuple]: (start, end) of each occurrence.
    """
    found, pos = [], text.find(phrase)
    while pos != -1:
        end = pos + len(phrase)
        if pos in starts and end in ends:
            found.append((pos, end))
        pos = text.find(phrase, pos + 1)
    return found


def label_document(text, phrases):
    """
    Label one abstract from its phrase list.

    Args:
        text (str): The abstract.
        phrases (list[list[str]]): [phrase, entity_type] pairs.

    Returns:
        tuple: (spans, problems) where spans is a sorted list of
        (start, end, entity_type) and problems lists phrases that were
        not found as whole words or never won against a longer phrase.
    """
    words = tokenize(text)
    starts, ends = {s for _, s, _ in words}, {e for _, _, e in words}

    taken = [False] * len(text)
    spans, problems = [], []
    # Longest phrases first, so they claim their words before shorter ones do
    for phrase, entity_type in sorted(phrases, key=lambda p: -len(p[0])):
        if entity_type not in ENTITY_TYPES:
            problems.append(f"unknown type {entity_type!r} for {phrase!r}")
            continue
        occurrences = find_phrase(text, phrase, starts, ends)
        if not occurrences:
            problems.append(f"not found as whole words: {phrase!r}")
            continue
        used = 0
        for start, end in occurrences:
            if not any(taken[start:end]):
                taken[start:end] = [True] * (end - start)
                spans.append((start, end, entity_type))
                used += 1
        if not used:
            problems.append(f"always inside a longer phrase: {phrase!r}")
    return sorted(spans), problems


def main():
    parser = argparse.ArgumentParser(description="Build the biomedical gold file from phrase labels.")
    parser.add_argument("--sample", type=Path, default=EVAL_DIR / "sample.jsonl")
    parser.add_argument("--labels", type=Path, default=EVAL_DIR / "llm_labels.json")
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "biomed_gold.jsonl")
    args = parser.parse_args()

    docs = [json.loads(line) for line in open(args.sample, encoding="utf-8") if line.strip()]
    labels = json.loads(args.labels.read_text(encoding="utf-8"))["labels"]

    missing = [d["doc_id"] for d in docs if d["doc_id"] not in labels]
    if missing:
        raise SystemExit(f"No labels for doc_ids {missing}. Is this the same sample?")

    total, all_problems = 0, {}
    with open(args.out, "w", encoding="utf-8") as f:
        for doc in docs:
            spans, problems = label_document(doc["text"], labels[doc["doc_id"]])
            if problems:
                all_problems[doc["doc_id"]] = problems
            entities = [{"doc_id": doc["doc_id"], "entity_type": t, "text": doc["text"][s:e],
                         "start": s, "end": e} for s, e, t in spans]
            total += len(entities)
            row = {"doc_id": doc["doc_id"], "title": doc.get("title", ""), "text": doc["text"],
                   "done": True, "entities": entities}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    for doc_id, problems in all_problems.items():
        for p in problems:
            print(f"  {doc_id}: {p}")
    print(f"Wrote {total} entities in {len(docs)} abstracts to {args.out}")


if __name__ == "__main__":
    main()