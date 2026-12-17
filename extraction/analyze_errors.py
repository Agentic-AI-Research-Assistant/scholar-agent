"""
analyze_errors.py

Error analysis for the NER models: explains WHERE and WHY the model
loses points, to guide improvements. Run it on DEV only, because
changes made based on this analysis are modelling decisions.

Sections of the report:
    1. Type confusion matrix: for every gold entity, which type (if any)
       the model gave the overlapping prediction, plus spurious
       predictions per type.
    2. Boundary errors: whether wrong-boundary predictions are too long,
       too short or shifted, and which words are most often wrongly
       included or left out at the edges.
    3. Recall by span length: whether longer entities are harder.
    4. Examples: real sentences for each error scenario, with gold and
       predicted spans, so the patterns can be read directly.
    5. Comparison (optional): what a second model (e.g. class-weighted)
       finds that the first misses, and what extra errors it makes.

Usage (from the repo root):
    python -m extraction.analyze_errors --model <model_dir> [<model_dir> ...]
    python -m extraction.analyze_errors --model <baseline_dirs> --compare <weighted_dirs>

Passing several folders to --model or --compare averages their
predictions (a seed ensemble).
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from extraction.convert_bio import ENTITY_TYPES, bio_to_spans
from extraction.decoding import decode
from extraction.evaluate_ner import classify_sentence


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Span-length buckets for the recall-by-length table (in words)
LENGTH_BUCKETS = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 100))

# Examples printed per error scenario
EXAMPLES_PER_SCENARIO = 8

# Edge words listed in the boundary section
TOP_EDGE_WORDS = 10

# Error scenarios shown with examples (correct ones are skipped)
ERROR_SCENARIOS = ("wrong_type", "wrong_boundary", "wrong_boundary_and_type",
                   "missing", "spurious")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def span_text(tokens, span):
    """
    Return the words of a span as a string.

    Args:
        tokens (list[str]): Words of the sentence.
        span (tuple): (start, end, label), end inclusive.

    Returns:
        str: The span's words joined by spaces.
    """
    return " ".join(tokens[span[0]:span[1] + 1])


def length_bucket(span):
    """
    Return the label of the length bucket a span falls into.

    Args:
        span (tuple): (start, end, label), end inclusive.

    Returns:
        str: e.g. '1', '4-5' or '6+'.
    """
    length = span[1] - span[0] + 1
    for low, high in LENGTH_BUCKETS:
        if low <= length <= high:
            if low == high:
                return str(low)
            return f"{low}+" if high >= 100 else f"{low}-{high}"
    return "?"


def all_outcomes(examples, pred_spans):
    """
    Classify every gold and predicted entity in a split.

    Args:
        examples (list[dict]): BIO examples with 'tokens' and 'tags'.
        pred_spans (list[list[tuple]]): Predicted spans per sentence.

    Returns:
        list[tuple]: (sentence_index, scenario, gold_span, pred_span).
    """
    outcomes = []
    for i, (ex, pred) in enumerate(zip(examples, pred_spans)):
        gold = bio_to_spans(ex["tags"])
        outcomes.extend((i, s, g, p) for s, g, p in classify_sentence(gold, pred))
    return outcomes


# ---------------------------------------------------------------------------
# 1. Type confusion
# ---------------------------------------------------------------------------

def confusion_section(outcomes):
    """
    Build a gold-type by predicted-type matrix.

    Rows are gold types; columns are the type of the overlapping
    prediction, or MISSED if nothing overlapped. A final row counts
    spurious predictions by predicted type.

    Args:
        outcomes (list[tuple]): Output of all_outcomes().

    Returns:
        str: The formatted matrix.
    """
    cols = list(ENTITY_TYPES) + ["MISSED"]
    matrix = defaultdict(Counter)
    for _, scenario, g, p in outcomes:
        if scenario == "spurious":
            matrix["SPURIOUS"][p[2]] += 1
        else:
            matrix[g[2]][p[2] if p else "MISSED"] += 1

    short = {t: t[:7] for t in cols}  # keep columns narrow
    lines = ["1. TYPE CONFUSION (rows: gold type; columns: predicted type of the overlapping span)",
             f"{'':<21}" + "".join(f"{short[c]:>9}" for c in cols)]
    for row in list(ENTITY_TYPES) + ["SPURIOUS"]:
        lines.append(f"{row:<21}" + "".join(f"{matrix[row][c]:>9}" for c in cols))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Boundary errors
# ---------------------------------------------------------------------------

def boundary_section(outcomes, examples):
    """
    Describe how predicted boundaries differ from the gold boundaries.

    Args:
        outcomes (list[tuple]): Output of all_outcomes().
        examples (list[dict]): BIO examples, for the words at the edges.

    Returns:
        str: Counts of too-long / too-short / shifted spans and the words
        most often wrongly included or excluded.
    """
    shape = Counter()
    extra_words, missing_words = Counter(), Counter()

    for i, scenario, g, p in outcomes:
        if scenario not in ("wrong_boundary", "wrong_boundary_and_type"):
            continue
        tokens = examples[i]["tokens"]
        gold_pos, pred_pos = set(range(g[0], g[1] + 1)), set(range(p[0], p[1] + 1))

        if gold_pos < pred_pos:
            shape["too long (contains the gold span)"] += 1
        elif pred_pos < gold_pos:
            shape["too short (inside the gold span)"] += 1
        else:
            shape["shifted (partly overlapping)"] += 1

        # Words the prediction wrongly added, and gold words it left out
        extra_words.update(tokens[k].lower() for k in pred_pos - gold_pos)
        missing_words.update(tokens[k].lower() for k in gold_pos - pred_pos)

    lines = ["2. BOUNDARY ERRORS"]
    lines += [f"  {k:<38}{v:>6}" for k, v in shape.most_common()]
    lines.append(f"  Words wrongly INCLUDED: {dict(extra_words.most_common(TOP_EDGE_WORDS))}")
    lines.append(f"  Words wrongly LEFT OUT: {dict(missing_words.most_common(TOP_EDGE_WORDS))}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Recall by span length
# ---------------------------------------------------------------------------

def length_section(outcomes):
    """
    Compute strict recall for gold entities of each length.

    Args:
        outcomes (list[tuple]): Output of all_outcomes().

    Returns:
        str: One row per length bucket with gold count and strict recall.
    """
    total, correct = Counter(), Counter()
    for _, scenario, g, _ in outcomes:
        if g is None:
            continue  # spurious predictions have no gold span
        bucket = length_bucket(g)
        total[bucket] += 1
        correct[bucket] += scenario == "correct"

    lines = ["3. STRICT RECALL BY GOLD SPAN LENGTH (words)",
             f"  {'length':<8}{'gold':>6}{'recall':>9}"]
    for low, high in LENGTH_BUCKETS:
        b = length_bucket((0, low - 1, ""))
        if total[b]:
            lines.append(f"  {b:<8}{total[b]:>6}{correct[b] / total[b]:>9.3f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Examples
# ---------------------------------------------------------------------------

def examples_section(outcomes, examples, seed=0):
    """
    Print real sentences for each error scenario.

    Args:
        outcomes (list[tuple]): Output of all_outcomes().
        examples (list[dict]): BIO examples, for the sentence text.
        seed (int): Random seed for choosing examples.

    Returns:
        str: Examples grouped by scenario.
    """
    rng = random.Random(seed)
    by_scenario = defaultdict(list)
    for o in outcomes:
        by_scenario[o[1]].append(o)

    lines = ["4. EXAMPLES"]
    for scenario in ERROR_SCENARIOS:
        chosen = by_scenario[scenario]
        chosen = rng.sample(chosen, min(EXAMPLES_PER_SCENARIO, len(chosen)))
        lines.append(f"\n--- {scenario} ({len(by_scenario[scenario])} total) ---")
        for i, _, g, p in chosen:
            tokens = examples[i]["tokens"]
            gold = f"{g[2]}: '{span_text(tokens, g)}'" if g else "-"
            pred = f"{p[2]}: '{span_text(tokens, p)}'" if p else "-"
            lines.append(f"  gold {gold}\n  pred {pred}\n    in: {' '.join(tokens)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. Comparison between two models
# ---------------------------------------------------------------------------

def comparison_section(examples, pred_a, pred_b, focus_types=("Metric", "Material")):
    """
    Show what model B gets right that A misses, and the reverse.

    Args:
        examples (list[dict]): BIO examples.
        pred_a (list[list[tuple]]): Predicted spans of the first model.
        pred_b (list[list[tuple]]): Predicted spans of the second model.
        focus_types (tuple): Entity types to list examples for.

    Returns:
        str: Per-type gains and losses, plus examples for the focus types.
    """
    gained, lost, new_spurious = Counter(), Counter(), Counter()
    gained_examples = defaultdict(list)

    for i, (ex, a, b) in enumerate(zip(examples, pred_a, pred_b)):
        gold = set(bio_to_spans(ex["tags"]))
        a, b = set(a), set(b)
        for g in gold:
            if g in b and g not in a:
                gained[g[2]] += 1
                gained_examples[g[2]].append((i, g))
            elif g in a and g not in b:
                lost[g[2]] += 1
        # Predictions only B makes that are not gold
        for p in b - a - gold:
            new_spurious[p[2]] += 1

    lines = ["5. COMPARISON (A = --model, B = --compare)",
             f"  {'type':<22}{'B finds, A misses':>18}{'A finds, B misses':>18}{'B-only wrong preds':>20}"]
    for t in ENTITY_TYPES:
        lines.append(f"  {t:<22}{gained[t]:>18}{lost[t]:>18}{new_spurious[t]:>20}")
    for t in focus_types:
        lines.append(f"\n  {t} entities only B finds (up to {EXAMPLES_PER_SCENARIO}):")
        for i, g in gained_examples[t][:EXAMPLES_PER_SCENARIO]:
            lines.append(f"    '{span_text(examples[i]['tokens'], g)}'  in: {' '.join(examples[i]['tokens'])}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def predict_spans(model_dirs, examples, labels, constrained):
    """
    Predict spans for a split with one model or an averaged ensemble.

    Args:
        model_dirs (list[Path]): One or more saved model folders.
        examples (list[dict]): BIO examples.
        labels (list[str]): Label list, indexed by label ID.
        constrained (bool): Use constrained decoding if True.

    Returns:
        list[list[tuple]]: Predicted spans per sentence.
    """
    from extraction.improve_ner import word_probabilities

    all_probs = [word_probabilities(d, examples) for d in model_dirs]
    averaged = [np.mean(sentence, axis=0) for sentence in zip(*all_probs)]
    return [bio_to_spans(decode(p, labels, constrained)) for p in averaged]


def main():
    """
    Entry point: predict on the chosen split and write the analysis report.
    """
    parser = argparse.ArgumentParser(description="NER error analysis.")
    parser.add_argument("--model", type=Path, nargs="+", required=True,
                        help="Model folder(s) to analyse; several are averaged")
    parser.add_argument("--compare", type=Path, nargs="+",
                        help="Optional second model folder(s) to compare against")
    parser.add_argument("--split", default="dev", choices=("dev", "train"),
                        help="Split to analyse (dev by default; test is deliberately excluded)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/scierc_bio"))
    parser.add_argument("--constrained", action="store_true", help="Use constrained decoding")
    parser.add_argument("--out", type=Path, default=Path("experiments/ner/analysis/error_analysis.txt"))
    args = parser.parse_args()

    labels = json.loads((args.data_dir / "labels.json").read_text(encoding="utf-8"))
    with open(args.data_dir / f"{args.split}.jsonl", encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]

    pred = predict_spans(args.model, examples, labels, args.constrained)
    outcomes = all_outcomes(examples, pred)

    sections = [f"Error analysis on {args.split}: {', '.join(str(m) for m in args.model)}",
                confusion_section(outcomes), boundary_section(outcomes, examples),
                length_section(outcomes)]
    if args.compare:
        pred_b = predict_spans(args.compare, examples, labels, args.constrained)
        sections.append(comparison_section(examples, pred, pred_b))
    sections.append(examples_section(outcomes, examples))

    report = "\n\n".join(sections)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()