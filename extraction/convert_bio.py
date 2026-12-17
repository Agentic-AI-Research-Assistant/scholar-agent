"""
convert_bio.py

Converts the processed SciERC splits into sentence-level BIO-tagged
examples for token classification. Each output line is one sentence
with its tokens and one tag per token (e.g. B-Method, I-Method, O).

Preprocessing decisions (documented here and in the report):
    - Nested spans: a flat BIO scheme can give each token only one tag,
      so overlapping spans must be resolved. The default policy keeps
      the OUTER (longest) span and drops any span inside it. The
      'inner' policy keeps the shortest spans instead. SciERC has no
      partially overlapping (crossing) spans, so these two policies
      cover every case. Dropped spans are counted and reported.
    - Bracket tokens: SciERC writes brackets as Penn Treebank codes
      (-LRB-, -RRB-, ...). They are converted back to real characters,
      because new abstracts seen at inference time contain real
      brackets.
    - Indices: SciERC spans use DOCUMENT-level token indices with an
      INCLUSIVE end. They are converted to sentence-level indices here.

Every converted sentence is verified: decoding its BIO tags must give
back exactly the spans that were kept, so no entity is silently lost
or shifted during conversion.

Usage:
    python extraction/convert_bio.py --data-dir <folder_with_split_files> \
        --out-dir data/processed/scierc_bio [--nested outer|inner]
"""

import argparse
import json
from collections import Counter
from pathlib import Path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Names of the three official SciERC splits (files are <split>.json)
SPLITS = ("train", "dev", "test")

# The six SciERC entity types, in a fixed order so label IDs never change
ENTITY_TYPES = ("Task", "Method", "Metric", "Material", "OtherScientificTerm", "Generic")

# Full BIO label set: "O" first, then B-/I- for each type
LABELS = ["O"] + [f"{prefix}-{t}" for t in ENTITY_TYPES for prefix in ("B", "I")]

# Penn Treebank bracket codes found in SciERC, mapped to real characters
PTB_BRACKETS = {
    "-LRB-": "(", "-RRB-": ")",
    "-LSB-": "[", "-RSB-": "]",
    "-LCB-": "{", "-RCB-": "}",
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_split(path):
    """
    Load one SciERC split file, where each line is one JSON document.

    Args:
        path (Path): Path to the split file (e.g. train.json).

    Returns:
        list[dict]: One dictionary per document.
    """
    with open(path, encoding="utf-8") as f:
        # Skip blank lines (e.g. a trailing newline at end of file)
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------

def normalize_tokens(tokens):
    """
    Replace Penn Treebank bracket codes with real bracket characters.

    Args:
        tokens (list[str]): Tokens of one sentence.

    Returns:
        list[str]: Tokens with -LRB-, -RRB- etc. replaced; all other
        tokens are unchanged.
    """
    return [PTB_BRACKETS.get(t, t) for t in tokens]


def resolve_nested(spans, policy="outer"):
    """
    Choose a set of non-overlapping spans from possibly nested ones.

    Spans are considered longest-first ('outer') or shortest-first
    ('inner'), and each span is kept only if it does not overlap a span
    already kept. Because SciERC has no crossing spans, this keeps the
    outermost (or innermost) span of every nesting chain.

    Args:
        spans (list[tuple]): Spans as (start, end, label), end inclusive,
            using sentence-level indices.
        policy (str): 'outer' to keep the longest spans, 'inner' to keep
            the shortest.

    Returns:
        tuple: (kept, dropped), each a list of spans sorted by start.
    """
    if policy not in ("outer", "inner"):
        raise ValueError(f"Unknown nested-span policy: {policy}")

    # Order by length: longest first for 'outer', shortest first for 'inner'.
    # Ties are broken by start position so the result is deterministic.
    longest_first = policy == "outer"
    ordered = sorted(spans, key=lambda s: (-(s[1] - s[0]) if longest_first else (s[1] - s[0]), s[0]))

    kept, dropped = [], []
    used = set()  # token positions already covered by a kept span
    for start, end, label in ordered:
        positions = set(range(start, end + 1))  # +1 because end is inclusive
        if positions & used:
            dropped.append((start, end, label))
        else:
            kept.append((start, end, label))
            used |= positions

    return sorted(kept), sorted(dropped)


def spans_to_bio(num_tokens, spans):
    """
    Turn non-overlapping spans into one BIO tag per token.

    Args:
        num_tokens (int): Number of tokens in the sentence.
        spans (list[tuple]): Non-overlapping (start, end, label) spans,
            end inclusive, sentence-level indices.

    Returns:
        list[str]: Tags such as 'B-Method', 'I-Method' or 'O'.
    """
    tags = ["O"] * num_tokens
    for start, end, label in spans:
        tags[start] = f"B-{label}"           # first token of the entity
        for i in range(start + 1, end + 1):  # remaining tokens, end inclusive
            tags[i] = f"I-{label}"
    return tags


def bio_to_spans(tags):
    """
    Decode BIO tags back into (start, end, label) spans.

    Used to verify the conversion, and later to turn model predictions
    into entities. An I- tag that does not continue an entity of the
    same type is treated as the start of a new entity.

    Args:
        tags (list[str]): One BIO tag per token.

    Returns:
        list[tuple]: Spans as (start, end, label), end inclusive.
    """
    spans = []
    start, label = None, None  # the entity currently being read, if any

    for i, tag in enumerate(tags):
        prefix, _, tag_type = tag.partition("-")

        # Continue the current entity only on a matching I- tag
        if prefix == "I" and label == tag_type:
            continue

        # Anything else closes the current entity
        if label is not None:
            spans.append((start, i - 1, label))
            start, label = None, None

        # B- (or a stray I-) opens a new entity
        if prefix in ("B", "I"):
            start, label = i, tag_type

    # Close an entity that runs to the end of the sentence
    if label is not None:
        spans.append((start, len(tags) - 1, label))

    return spans


# ---------------------------------------------------------------------------
# Split conversion
# ---------------------------------------------------------------------------

def convert_split(docs, policy):
    """
    Convert every sentence in a split to a BIO-tagged example.

    Args:
        docs (list[dict]): Documents returned by load_split().
        policy (str): Nested-span policy passed to resolve_nested().

    Returns:
        tuple: (examples, stats) where examples is a list of dicts with
        doc_key, sent_idx, tokens and tags, and stats holds counts of
        kept and dropped entities per type.
    """
    examples = []
    stats = {"kept": Counter(), "dropped": Counter()}

    for doc in docs:
        offset = 0  # document-level index of the current sentence's first token
        for sent_idx, (tokens, doc_spans) in enumerate(zip(doc["sentences"], doc["ner"])):
            # Shift document-level indices so they count from this sentence
            spans = [(s - offset, e - offset, label) for s, e, label in doc_spans]

            kept, dropped = resolve_nested(spans, policy)
            tags = spans_to_bio(len(tokens), kept)

            # Verify: decoding the tags must give back exactly the kept spans
            if bio_to_spans(tags) != kept:
                raise AssertionError(
                    f"{doc['doc_key']} sentence {sent_idx}: BIO round-trip mismatch"
                )

            examples.append({
                "doc_key": doc["doc_key"],  # keeps every example traceable to its source
                "sent_idx": sent_idx,
                "tokens": normalize_tokens(tokens),
                "tags": tags,
            })
            stats["kept"].update(label for _, _, label in kept)
            stats["dropped"].update(label for _, _, label in dropped)
            offset += len(tokens)  # move to the next sentence's first token

    return examples, stats


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_jsonl(examples, path):
    """
    Write examples to a JSON Lines file, one example per line.

    Args:
        examples (list[dict]): Examples from convert_split().
        path (Path): Output file path.
    """
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")


def report(name, examples, stats):
    """
    Print how many sentences were converted and which entities were dropped.

    Args:
        name (str): Split name.
        examples (list[dict]): Converted examples.
        stats (dict): Kept and dropped entity counts from convert_split().
    """
    kept, dropped = sum(stats["kept"].values()), sum(stats["dropped"].values())
    print(f"{name:<6} {len(examples):>5} sentences   {kept:>5} entities kept   "
          f"{dropped:>3} dropped ({100 * dropped / (kept + dropped):.1f}%)")
    if dropped:
        detail = ", ".join(f"{t} {n}" for t, n in stats["dropped"].most_common())
        print(f"       dropped by type: {detail}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    """
    Entry point: convert each split to BIO examples, verify them, write
    them as JSON Lines, and save the label list used for training.
    """
    parser = argparse.ArgumentParser(description="Convert SciERC to sentence-level BIO examples.")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Folder containing train.json, dev.json and test.json")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/scierc_bio"),
                        help="Folder to write <split>.jsonl and labels.json into")
    parser.add_argument("--nested", choices=("outer", "inner"), default="outer",
                        help="Which span to keep when spans are nested (default: outer)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Nested-span policy: {args.nested}\n")

    for split in SPLITS:
        examples, stats = convert_split(load_split(args.data_dir / f"{split}.json"), args.nested)
        write_jsonl(examples, args.out_dir / f"{split}.jsonl")
        report(split, examples, stats)

    # Save the label list so training and inference use identical label IDs
    with open(args.out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(LABELS, f, indent=2)

    print(f"\nAll sentences passed the BIO round-trip check. Output written to {args.out_dir}")


if __name__ == "__main__":
    main()