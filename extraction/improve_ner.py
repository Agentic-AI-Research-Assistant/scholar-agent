"""
improve_ner.py

Evaluates two inference-time improvements on the final trained models,
without any retraining:
    1. Constrained BIO decoding (see decoding.py) instead of argmax.
    2. Seed ensembling: averaging the label probabilities of the five
       final models of a weighting mode, so their errors partly cancel.

For each weighting mode, four variants are compared:
    single / argmax        each final model on its own (mean ± std over seeds);
                           this matches the 'report' step of grid_search.py
    single / constrained   each model on its own, with constrained decoding
    ensemble / argmax      averaged probabilities, argmax
    ensemble / constrained averaged probabilities, constrained decoding

Choose the variant on DEV; test is reported for completeness. Every
variant is applied identically to every weighting mode, so the
weighted-vs-unweighted comparison stays fair.

Outputs (in experiments/ner/):
    improvements.json   Full results for every mode, variant and split
    improvements.txt    The summary table printed at the end

Usage (from the repo root, after 'grid_search final' has finished):
    python -m extraction.improve_ner [--profile medium]

With --profile medium, the bert-medium final models are used and the
outputs are written to experiments/ner/medium/ instead.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from extraction.convert_bio import ENTITY_TYPES, bio_to_spans
from extraction.decoding import build_transition_rules, decode
from extraction.evaluate_ner import evaluate


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SPLITS = ("dev", "test")
VARIANTS = (
    ("single", False), ("single", True),
    ("ensemble", False), ("ensemble", True),
)

# Headline numbers shown in the summary table
HEADLINE = {
    "strict_f1": lambda r: r["schemes"]["strict"]["f1"],
    "macro_f1": lambda r: r["macro_f1"],
    "Metric_recall": lambda r: r["per_type"]["Metric"]["recall"],
    "Metric_f1": lambda r: r["per_type"]["Metric"]["f1"],
    "spurious": lambda r: r["scenarios"]["overall"]["spurious"],
}


# ---------------------------------------------------------------------------
# Model predictions (needs PyTorch)
# ---------------------------------------------------------------------------

def word_probabilities(model_dir, examples, batch_size=32, max_length=256):
    """
    Run one trained model and return label probabilities for every word.

    Probabilities are read at the first subword of each word, the same
    positions the model was trained and evaluated on.

    Args:
        model_dir (Path): Folder with the saved model and tokenizer.
        examples (list[dict]): BIO examples with 'tokens' and 'tags'.
        batch_size (int): Sentences per forward pass.
        max_length (int): Maximum subword length (as in training).

    Returns:
        list[np.ndarray]: One array of shape (num_words, num_labels) per sentence.
    """
    import torch
    from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                              DataCollatorForTokenClassification)
    from extraction.align_subwords import IGNORE_INDEX, encode_examples

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    label2id = model.config.label2id
    features, _ = encode_examples(examples, tokenizer, label2id, max_length)
    collator = DataCollatorForTokenClassification(tokenizer, label_pad_token_id=IGNORE_INDEX)

    results = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            batch_feats = [{k: f[k] for k in ("input_ids", "attention_mask", "labels")}
                           for f in features[start:start + batch_size]]
            batch = {k: v.to(device) for k, v in collator(batch_feats).items()}
            labels = batch.pop("labels")
            probs = torch.softmax(model(**batch).logits, dim=-1)

            # Keep only the first subword of each word
            for p, l in zip(probs.cpu().numpy(), labels.cpu().numpy()):
                results.append(p[l != IGNORE_INDEX])

    # Each sentence must have exactly one probability row per word
    for probs, ex in zip(results, examples):
        assert len(probs) == len(ex["tokens"]), "Word count mismatch (truncation?)"
    return results


# ---------------------------------------------------------------------------
# Scoring the variants (pure NumPy, testable without a model)
# ---------------------------------------------------------------------------

def score_predictions(sentence_probs, gold_spans, labels, constrained, rules):
    """
    Decode per-word probabilities and evaluate them against gold spans.

    Args:
        sentence_probs (list[np.ndarray]): Per-word probabilities per sentence.
        gold_spans (list[list[tuple]]): Gold spans per sentence.
        labels (list[str]): Label list, indexed by label ID.
        constrained (bool): Use constrained decoding if True.
        rules (tuple): Precomputed build_transition_rules(labels).

    Returns:
        dict: Results from evaluate().
    """
    pred_spans = [bio_to_spans(decode(p, labels, constrained, rules)) for p in sentence_probs]
    return evaluate(gold_spans, pred_spans, ENTITY_TYPES)


def evaluate_variants(model_probs, gold_spans, labels):
    """
    Score all four variants for one weighting mode on one split.

    Args:
        model_probs (list[list[np.ndarray]]): For each model, the
            per-word probabilities of every sentence.
        gold_spans (list[list[tuple]]): Gold spans per sentence.
        labels (list[str]): Label list, indexed by label ID.

    Returns:
        dict: For each variant name, a list of evaluate() results
        (one per model for 'single', a single entry for 'ensemble').
    """
    rules = build_transition_rules(labels)

    # Ensemble: average the models' probabilities sentence by sentence
    ensemble = [np.mean(sentence, axis=0) for sentence in zip(*model_probs)]

    results = {}
    for kind, constrained in VARIANTS:
        name = f"{kind}/{'constrained' if constrained else 'argmax'}"
        sources = model_probs if kind == "single" else [ensemble]
        results[name] = [score_predictions(p, gold_spans, labels, constrained, rules)
                         for p in sources]
    return results


def summarize(variant_results):
    """
    Reduce each variant's results to mean ± std of the headline metrics.

    Args:
        variant_results (dict): Output of evaluate_variants().

    Returns:
        dict: For each variant, {metric: (mean, std)}.
    """
    summary = {}
    for name, runs in variant_results.items():
        summary[name] = {}
        for metric, get in HEADLINE.items():
            values = [get(r) for r in runs]
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            summary[name][metric] = (statistics.mean(values), std)
    return summary


def format_table(all_summaries):
    """
    Build the comparison table for every mode, variant and split.

    Args:
        all_summaries (dict): {mode: {split: summarize() output}}.

    Returns:
        str: Multi-line table.
    """
    lines = []
    for split in SPLITS:
        lines.append(f"\n=== {split} ===")
        lines.append(f"{'mode':<9}{'variant':<24}" + "".join(f"{m:>18}" for m in HEADLINE))
        for mode, by_split in all_summaries.items():
            for variant, metrics in by_split[split].items():
                cells = ""
                for metric, (mean, std) in metrics.items():
                    # Spurious is a count; the rest are proportions
                    cell = f"{mean:.0f}" if metric == "spurious" else f"{mean:.3f}"
                    if std:
                        cell += f" ± {std:.0f}" if metric == "spurious" else f" ± {std:.3f}"
                    cells += f"{cell:>18}"
                lines.append(f"{mode:<9}{variant:<24}{cells}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    """
    Entry point: load every final model, score all variants per mode on
    dev and test, and save the results.
    """
    from extraction.grid_search import PROFILES, get_profile, weighting_mode

    parser = argparse.ArgumentParser(description="Evaluate constrained decoding and ensembling.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/scierc_bio"))
    parser.add_argument("--profile", choices=tuple(PROFILES), default="mini",
                        help="Which model's final runs to use (default: mini)")
    args = parser.parse_args()

    prof = get_profile(args.profile)
    root, final_dir = prof["root"], prof["final_dir"]

    labels = json.loads((args.data_dir / "labels.json").read_text(encoding="utf-8"))
    examples = {s: [json.loads(line) for line in open(args.data_dir / f"{s}.jsonl", encoding="utf-8")]
                for s in SPLITS}
    gold = {s: [bio_to_spans(ex["tags"]) for ex in examples[s]] for s in SPLITS}

    # Group the final models by weighting mode
    models = defaultdict(list)
    for model_dir in sorted(final_dir.glob("*/model")):
        cfg = json.loads((model_dir.parent / "config.json").read_text(encoding="utf-8"))
        models[weighting_mode(cfg, model_dir.parent.name)].append(model_dir)
    if not models:
        raise SystemExit(f"No saved models in {final_dir}. Run 'grid_search final' first.")

    all_results, all_summaries = {}, {}
    for mode in prof["modes"]:
        if mode not in models:
            continue
        print(f"{mode}: {len(models[mode])} models", flush=True)
        all_results[mode], all_summaries[mode] = {}, {}
        for split in SPLITS:
            probs = [word_probabilities(d, examples[split]) for d in models[mode]]
            results = evaluate_variants(probs, gold[split], labels)
            all_results[mode][split] = results
            all_summaries[mode][split] = summarize(results)

    table = format_table(all_summaries)
    print(table)
    (root / "improvements.txt").write_text(table, encoding="utf-8")
    with open(root / "improvements.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {root / 'improvements.txt'} and {root / 'improvements.json'}")


if __name__ == "__main__":
    main()