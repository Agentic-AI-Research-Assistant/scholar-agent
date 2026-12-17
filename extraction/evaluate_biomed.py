"""
evaluate_biomed.py

Measures domain shift: scores one or more trained ensembles on both the
SciERC test set and the biomedical sample (SciFact abstracts with
silver-standard labels), side by side. With the original models and the
models trained on SciERC + biomedical data, this shows both what the
biomedical training gained and whether anything was lost on SciERC.

Gold and predicted entities go through exactly the same steps as in the
SciERC evaluation, so the numbers are directly comparable:
    1. Each abstract is split into words and sentences, as the
       extractor does at inference time.
    2. Gold entities (character offsets) become word-level BIO tags;
       predictions are the ensemble's constrained-decoding tags.
    3. Both go through bio_to_spans() and evaluate() from the existing
       code, the same functions used for the SciERC results.

Both test sets are scored by the same path (ensemble, constrained
decoding, bio_to_spans, evaluate), so for the original models the SciERC
column reproduces the 'ensemble/constrained' test result of improve_ner.py.

Inputs:
    data/processed/biomed_eval/biomed_gold.jsonl  (apply_labels.py or annotate.html)
    data/processed/scierc_bio/test.jsonl          (SciERC test, already in words)

Outputs (in experiments/ner/):
    domain_eval.json   Full evaluate() results per model folder and test set
    domain_eval.txt    The comparison table printed at the end

Usage (from the repo root):
    python -m extraction.evaluate_biomed            # original and biomedical-trained models
    python -m extraction.evaluate_biomed --model-roots experiments/ner/medium/final
"""

import argparse
import json
from pathlib import Path

from extraction.convert_bio import ENTITY_TYPES, bio_to_spans
from extraction.evaluate_ner import evaluate
from extraction.extractor import DEFAULT_MODE, split_sentences, tokenize


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GOLD_PATH = Path("data/processed/biomed_eval/biomed_gold.jsonl")
SCIERC_TEST = Path("data/processed/scierc_bio/test.jsonl")
DEFAULT_ROOTS = [Path("experiments/ner/medium/final"), Path("experiments/ner/medium_biomed/final")]
OUT_DIR = Path("experiments/ner")


# ---------------------------------------------------------------------------
# Gold entities -> word-level BIO tags (pure Python, testable without a model)
# ---------------------------------------------------------------------------

def gold_tags(sentence, entities):
    """
    Word-level BIO tags for one sentence from character-offset entities.

    A word belongs to an entity if it lies inside the entity's span. An
    entity that crosses a sentence break restarts with B- in the next
    sentence, which is how a sentence-level model would have to tag it.

    Args:
        sentence (list[tuple]): (word, start, end) per word, from split_sentences().
        entities (list[dict]): Entities of the whole document.

    Returns:
        list[str]: One BIO tag per word.
    """
    tags = ["O"] * len(sentence)
    for entity in entities:
        inside = [i for i, (_, s, e) in enumerate(sentence)
                  if s >= entity["start"] and e <= entity["end"]]
        for n, i in enumerate(inside):
            tags[i] = ("B-" if n == 0 else "I-") + entity["entity_type"]
    return tags


def check_alignment(text, entities):
    """
    Find entities whose boundaries fall inside a word, so they cannot be
    represented exactly at the word level.

    Args:
        text (str): The abstract.
        entities (list[dict]): Its entities.

    Returns:
        list[str]: The text of each misaligned entity.
    """
    words = tokenize(text)
    starts, ends = {s for _, s, _ in words}, {e for _, _, e in words}
    return [e["text"] for e in entities if e["start"] not in starts or e["end"] not in ends]


def prepare(docs):
    """
    Split every document into sentences and build its gold tags.

    Args:
        docs (list[dict]): Rows of the gold file.

    Returns:
        tuple: (sentences, gold) where sentences holds the words of each
        sentence and gold its BIO tags, over all documents in order.
    """
    sentences, gold = [], []
    for doc in docs:
        for sentence in split_sentences(tokenize(doc["text"])):
            sentences.append([word for word, _, _ in sentence])
            gold.append(gold_tags(sentence, doc["entities"]))
    return sentences, gold


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def format_table(results, supports):
    """
    One column per (model folder, test set), one row per score.

    Args:
        results (dict): {column name: evaluate() result}.
        supports (dict): {test set: {entity type: gold count}}.

    Returns:
        str: Multi-line table.
    """
    names = list(results)
    width = max(14, *(len(n) + 2 for n in names))

    def row(label, get):
        cells = ""
        for name in names:
            try:
                cells += f"{get(results[name]):>{width}.3f}"
            except (KeyError, TypeError):
                cells += f"{'-':>{width}}"
        return f"  {label:<30}{cells}"

    first = next(iter(results.values()))
    lines = [f"  {'':<30}" + "".join(f"{n:>{width}}" for n in names), "", "F1 by scheme"]
    for scheme in first["schemes"]:
        lines.append(row(scheme, lambda r, s=scheme: r["schemes"][s]["f1"]))
    lines.append(row("macro F1 (strict)", lambda r: r["macro_f1"]))
    lines += ["", "Strict F1 by type"]
    for entity_type in ENTITY_TYPES:
        counts = "/".join(str(supports[test].get(entity_type, "?")) for test in supports)
        lines.append(row(f"{entity_type} [{counts}]", lambda r, t=entity_type: r["per_type"][t]["f1"]))
    lines += ["", "  [n/m] = gold entities in " + " / ".join(supports) + " test sets"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    import torch
    from extraction.extractor import EntityExtractor

    parser = argparse.ArgumentParser(description="Score ensembles on SciERC and biomedical test sets.")
    parser.add_argument("--model-roots", type=Path, nargs="+", default=None,
                        help="Folders of final runs (default: original and biomedical-trained)")
    parser.add_argument("--gold", type=Path, default=GOLD_PATH)
    parser.add_argument("--mode", default=DEFAULT_MODE, help="Weighting mode of the ensemble")
    args = parser.parse_args()

    roots = args.model_roots or [r for r in DEFAULT_ROOTS if r.exists()]

    # Biomedical: raw text, split exactly as at inference time
    rows = [json.loads(line) for line in open(args.gold, encoding="utf-8") if line.strip()]
    docs = [r for r in rows if r.get("done", True)]
    if len(docs) < len(rows):
        print(f"Skipping {len(rows) - len(docs)} abstracts not marked done.")
    for doc in docs:
        bad = check_alignment(doc["text"], doc["entities"])
        if bad:
            print(f"  {doc['doc_id']}: {len(bad)} entities not on word boundaries, scored "
                  f"by the words they cover: {bad[:3]}")
    bio_sentences, bio_gold = prepare(docs)

    # SciERC: already split into words and sentences
    scierc = [json.loads(line) for line in open(SCIERC_TEST, encoding="utf-8") if line.strip()]
    test_sets = {"SciERC": ([ex["tokens"] for ex in scierc], [ex["tags"] for ex in scierc]),
                 "Bio": (bio_sentences, bio_gold)}

    results, supports = {}, {}
    for test, (_, gold) in test_sets.items():
        # Each gold entity starts with exactly one B- tag
        supports[test] = {t: sum(tag == f"B-{t}" for tags in gold for tag in tags)
                          for t in ENTITY_TYPES}

    for root in roots:
        extractor = EntityExtractor(model_root=root, mode=args.mode)
        tag = root.parent.name  # 'medium' or 'medium_biomed'
        print(f"{tag}: {len(extractor.models)} models on {extractor.device}", flush=True)
        for test, (sentences, gold) in test_sets.items():
            predicted = extractor.predict_tags(sentences)
            results[f"{tag} {test}"] = evaluate([bio_to_spans(t) for t in gold],
                                                [bio_to_spans(t) for t in predicted], ENTITY_TYPES)
        del extractor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Group columns by test set: SciERC columns first, then biomedical
    ordered = {k: results[k] for test in test_sets for k in results if k.endswith(" " + test)}
    table = format_table(ordered, supports)
    print("\n" + table)
    (OUT_DIR / "domain_eval.txt").write_text(table + "\n", encoding="utf-8")
    with open(OUT_DIR / "domain_eval.json", "w", encoding="utf-8") as f:
        json.dump(ordered, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'domain_eval.txt'} and {OUT_DIR / 'domain_eval.json'}")


if __name__ == "__main__":
    main()