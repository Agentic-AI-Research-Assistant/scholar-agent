"""
train_ner.py

Fine-tunes BERT-mini for scientific entity extraction on SciERC, with
or without class-weighted loss, and evaluates the best checkpoint on
dev and test.

The two runs for the research question differ ONLY in the loss:
    --class-weights none   Baseline: standard (unweighted) cross-entropy.
    --class-weights sqrt   Weighted: each label's loss is scaled by the
                           inverse square root of its training frequency.
    --class-weights inverse  Stronger weighting (inverse frequency), for
                           an extra comparison if time allows.
Weights are computed from the TRAINING split only, so dev and test
never influence training.

Model selection uses strict entity F1 on dev; the test split is
evaluated once, at the end, with the selected checkpoint.

Outputs (in --output-dir/<run-name>/):
    model/          Best checkpoint and tokenizer, loadable for inference
    config.json     All arguments, the label list and the class weights
    dev_results.json, test_results.json
    dev_report.txt, test_report.txt
    run_summary.json  Best epoch, best dev strict F1 and training time

Flags used by grid_search.py:
    --skip-test       Do not evaluate on test (hyperparameter search must
                      never look at test results)
    --no-save-model   Do not save the final model (checkpoints are always
                      deleted at the end; the model/ folder is what is kept)

Usage:
    # Smoke test: a few sentences, one epoch, just checks the pipeline runs
    python extraction/train_ner.py --run-name smoke --smoke-test

    # Baseline and weighted runs
    python extraction/train_ner.py --run-name baseline --class-weights none
    python extraction/train_ner.py --run-name weighted_sqrt --class-weights sqrt
"""

import argparse
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

from extraction.align_subwords import IGNORE_INDEX, encode_examples
from extraction.convert_bio import ENTITY_TYPES, bio_to_spans
from extraction.evaluate_ner import evaluate, format_report


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "prajjwal1/bert-mini"

# Number of training sentences used by --smoke-test
SMOKE_TEST_SIZE = 64


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_jsonl(path):
    """
    Load a JSON Lines file written by convert_bio.py.

    Args:
        path (Path): Path to <split>.jsonl.

    Returns:
        list[dict]: One example per sentence.
    """
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_model_inputs(features):
    """
    Drop fields the model does not accept before batching.

    Args:
        features (list[dict]): Output of encode_examples().

    Returns:
        list[dict]: Features with only input_ids, attention_mask and labels.
    """
    keep = ("input_ids", "attention_mask", "labels")
    return [{k: f[k] for k in keep} for f in features]


# ---------------------------------------------------------------------------
# Class weights
# ---------------------------------------------------------------------------

def compute_class_weights(features, num_labels, mode):
    """
    Compute one loss weight per label from the training labels.

    Only labels that contribute to the loss are counted (first subwords,
    not special tokens or continuation pieces). Weights are rescaled so
    their frequency-weighted average is 1, which keeps the overall loss
    on the same scale as the unweighted baseline.

    Args:
        features (list[dict]): Encoded TRAINING features.
        num_labels (int): Size of the label set.
        mode (str): 'none', 'sqrt' (1 / sqrt(freq)) or 'inverse' (1 / freq).

    Returns:
        torch.Tensor or None: Weights indexed by label ID, or None for 'none'.
    """
    if mode == "none":
        return None

    counts = Counter(l for f in features for l in f["labels"] if l != IGNORE_INDEX)
    # Labels never seen in training get a count of 1 to avoid dividing by zero
    freq = np.array([max(counts[i], 1) for i in range(num_labels)], dtype=float)

    power = 0.5 if mode == "sqrt" else 1.0
    weights = (1.0 / freq) ** power

    # Rescale so the average weight over training tokens is 1
    weights /= (weights * freq).sum() / freq.sum()
    return torch.tensor(weights, dtype=torch.float)


class WeightedTrainer(Trainer):
    """
    Hugging Face Trainer whose loss can weight each label differently.

    With class_weights=None it behaves exactly like the standard
    unweighted cross-entropy, so the baseline and the weighted run use
    the same code path.
    """

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        Compute (optionally weighted) token-level cross-entropy.

        Args:
            model: The token classification model.
            inputs (dict): A batch with input_ids, attention_mask and labels.
            return_outputs (bool): Also return the model outputs if True.
            **kwargs: Extra arguments passed by newer Trainer versions.

        Returns:
            torch.Tensor or tuple: The loss, plus outputs if requested.
        """
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight, ignore_index=IGNORE_INDEX)
        # Flatten (batch, seq_len, num_labels) to (batch * seq_len, num_labels)
        loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))

        return (loss, outputs) if return_outputs else loss


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def word_level_spans(logits, label_ids, id2label):
    """
    Turn model outputs into gold and predicted entity spans per sentence.

    Only positions with a real label (the first subword of each word)
    are read, so each sentence yields one tag per word, matching how the
    labels were aligned.

    Args:
        logits (np.ndarray): Model outputs, shape (sentences, seq_len, labels).
        label_ids (np.ndarray): Gold label IDs, IGNORE_INDEX where unused.
        id2label (dict): Maps label IDs to tag strings.

    Returns:
        tuple: (gold_sentences, pred_sentences), each a list of span lists.
    """
    pred_ids = logits.argmax(axis=-1)
    gold_sentences, pred_sentences = [], []

    for preds, golds in zip(pred_ids, label_ids):
        mask = golds != IGNORE_INDEX  # first subword of each word
        gold_tags = [id2label[int(i)] for i in golds[mask]]
        pred_tags = [id2label[int(i)] for i in preds[mask]]
        gold_sentences.append(bio_to_spans(gold_tags))
        pred_sentences.append(bio_to_spans(pred_tags))

    return gold_sentences, pred_sentences


def make_compute_metrics(id2label):
    """
    Build the metrics function the Trainer calls after each evaluation.

    Args:
        id2label (dict): Maps label IDs to tag strings.

    Returns:
        callable: Takes an EvalPrediction and returns a dict of metrics.
    """
    def compute_metrics(eval_pred):
        logits, label_ids = eval_pred
        gold, pred = word_level_spans(logits, label_ids, id2label)
        results = evaluate(gold, pred, ENTITY_TYPES)
        strict = results["schemes"]["strict"]
        return {
            "strict_f1": strict["f1"],
            "strict_precision": strict["precision"],
            "strict_recall": strict["recall"],
            "partial_f1": results["schemes"]["partial"]["f1"],
            "macro_f1": results["macro_f1"],
        }

    return compute_metrics


def full_evaluation(trainer, dataset, id2label, name, out_dir):
    """
    Evaluate a split with all schemes and save the results.

    Args:
        trainer (Trainer): Trainer holding the selected model.
        dataset (list[dict]): Encoded split, as given to the Trainer.
        id2label (dict): Maps label IDs to tag strings.
        name (str): Split name, used in file names.
        out_dir (Path): Run folder to write results into.

    Returns:
        dict: Full results from evaluate().
    """
    output = trainer.predict(dataset)
    gold, pred = word_level_spans(output.predictions, output.label_ids, id2label)
    results = evaluate(gold, pred, ENTITY_TYPES)

    with open(out_dir / f"{name}_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    report = format_report(results)
    (out_dir / f"{name}_report.txt").write_text(report, encoding="utf-8")

    print(f"\n===== {name} =====\n{report}")
    return results


def write_run_summary(trainer, train_seconds, out_dir):
    """
    Save the selected epoch, its dev score and the training time.

    The best epoch is read from the Trainer's log history: it is the
    evaluation with the highest dev strict F1.

    Args:
        trainer (Trainer): Trainer after training has finished.
        train_seconds (float): Wall-clock training time in seconds.
        out_dir (Path): Run folder to write run_summary.json into.
    """
    evals = [e for e in trainer.state.log_history if "eval_strict_f1" in e]
    best = max(evals, key=lambda e: e["eval_strict_f1"])
    summary = {
        "best_epoch": best["epoch"],
        "best_dev_strict_f1": best["eval_strict_f1"],
        "total_epochs": evals[-1]["epoch"],
        "dev_strict_f1_by_epoch": [e["eval_strict_f1"] for e in evals],
        "train_seconds": round(train_seconds, 1),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    """
    Parse command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments.
    """
    p = argparse.ArgumentParser(description="Fine-tune BERT-mini on SciERC NER.")
    p.add_argument("--data-dir", type=Path, default=Path("data/processed/scierc_bio"),
                   help="Folder with train/dev/test.jsonl and labels.json")
    p.add_argument("--output-dir", type=Path, default=Path("experiments/ner"))
    p.add_argument("--run-name", required=True, help="Subfolder name for this run")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--class-weights", choices=("none", "sqrt", "inverse"), default="none")
    p.add_argument("--epochs", type=float, default=10)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-test", action="store_true",
                   help="Do not evaluate on test (used during hyperparameter search)")
    p.add_argument("--no-save-model", action="store_true",
                   help="Do not save the final model (used during hyperparameter search)")
    p.add_argument("--smoke-test", action="store_true",
                   help="Train on a few sentences for one epoch to check the pipeline")
    return p.parse_args()


def main():
    """
    Entry point: load data, encode it, train with the chosen loss,
    select the best checkpoint on dev, then evaluate dev and test.
    """
    args = parse_args()
    set_seed(args.seed)  # fixes Python, NumPy and PyTorch random seeds
    out_dir = args.output_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Labels come from the file written by convert_bio.py, so IDs never drift
    labels = json.loads((args.data_dir / "labels.json").read_text(encoding="utf-8"))
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    # Load and encode each split
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    splits = {}
    for name in ("train", "dev", "test"):
        examples = load_jsonl(args.data_dir / f"{name}.jsonl")
        if args.smoke_test:
            examples = examples[:SMOKE_TEST_SIZE]
        features, n_truncated = encode_examples(examples, tokenizer, label2id, args.max_length)
        if n_truncated:
            print(f"Warning: {n_truncated} {name} sentences were truncated at {args.max_length} subwords")
        splits[name] = features

    # Class weights from the training split only
    class_weights = compute_class_weights(splits["train"], len(labels), args.class_weights)

    # Save every setting needed to reproduce this run
    # The mode and the computed weight values are stored under separate keys
    config = {**{k: str(v) for k, v in vars(args).items()}, "labels": labels,
              "class_weight_mode": args.class_weights,
              "class_weight_values": class_weights.tolist() if class_weights is not None else None}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name, num_labels=len(labels), id2label=id2label, label2id=label2id
    )

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=1 if args.smoke_test else args.epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        load_best_model_at_end=True,       # keep the epoch with the best dev score
        metric_for_best_model="strict_f1",
        greater_is_better=True,
        save_total_limit=2,                # limit disk use from checkpoints
        logging_steps=50,
        seed=args.seed,
        report_to="none",
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=to_model_inputs(splits["train"]),
        eval_dataset=to_model_inputs(splits["dev"]),
        # Pads each batch; padded label positions get IGNORE_INDEX
        data_collator=DataCollatorForTokenClassification(tokenizer, label_pad_token_id=IGNORE_INDEX),
        compute_metrics=make_compute_metrics(id2label),
        class_weights=class_weights,
    )

    start = time.time()
    trainer.train()
    train_seconds = time.time() - start

    # Save the selected model and tokenizer together for inference
    if not args.no_save_model:
        trainer.save_model(str(out_dir / "model"))
        tokenizer.save_pretrained(str(out_dir / "model"))

    # Dev for analysis; test only when this is not a hyperparameter-search run
    full_evaluation(trainer, to_model_inputs(splits["dev"]), id2label, "dev", out_dir)
    if not args.skip_test:
        full_evaluation(trainer, to_model_inputs(splits["test"]), id2label, "test", out_dir)

    # Record which epoch was selected, so undertraining is easy to spot
    write_run_summary(trainer, train_seconds, out_dir)

    # Checkpoints are large and only needed during training; the selected
    # model has already been saved to model/ (unless --no-save-model)
    shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)

    print(f"\nRun saved to {out_dir}")


if __name__ == "__main__":
    main()