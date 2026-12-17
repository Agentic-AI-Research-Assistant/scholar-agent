"""
SciFact dataset loading and preprocessing for claim verification.

Each training example is a (claim, evidence) pair with a SUPPORT/CONTRADICT label.
Evidence is derived from annotated rationale sentence indices in the corpus.

Two modes controlled by `context_window`:
  - context_window=0 : baseline — annotated sentences only
  - context_window=1 : proposed — annotated sentences + 1 neighbor on each side

Input format to BERT-mini:
  [CLS] claim [SEP] evidence [SEP]
"""

import json
import os
from torch.utils.data import Dataset
from transformers import BertTokenizer

LABEL2ID = {"SUPPORT": 0, "CONTRADICT": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

DATA_DIR = os.path.join(
    os.path.dirname(__file__), "..", "data", "raw", "scifact", "data"
)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(data_dir=DATA_DIR):
    """Returns dict: doc_id (int) -> {title, abstract (list of sentences)}."""
    records = load_jsonl(os.path.join(data_dir, "corpus.jsonl"))
    return {r["doc_id"]: r for r in records}


def load_claims(split, data_dir=DATA_DIR):
    """Returns list of claim dicts for 'train', 'dev', or 'test'."""
    path = os.path.join(data_dir, f"claims_{split}.jsonl")
    return load_jsonl(path)


def get_evidence_text(abstract, rationale_indices, context_window=0):
    """
    Build the evidence string from rationale sentence indices.

    Args:
        abstract:          list of sentences (strings)
        rationale_indices: list of int sentence indices annotated as evidence
        context_window:    number of neighboring sentences to add on each side
                           0 = baseline (annotated only)
                           1 = proposed method (±1 neighbor)

    Returns:
        A single string joining the selected sentences in order.
    """
    n = len(abstract)
    selected = set(rationale_indices)

    if context_window > 0:
        expanded = set()
        for idx in rationale_indices:
            for offset in range(-context_window, context_window + 1):
                neighbor = idx + offset
                if 0 <= neighbor < n:
                    expanded.add(neighbor)
        selected = expanded

    indices = sorted(selected)
    return " ".join(abstract[i] for i in indices)


def build_examples(split, corpus, context_window=0):
    """
    Build a list of dicts with keys: claim, evidence, label, claim_id, doc_id.

    Only includes claims that have at least one labeled evidence entry
    (unlabeled claims are skipped).

    Each (claim, doc_id, label) triple becomes one example. If a claim has
    multiple rationale sentence sets for the same doc/label, they are merged.
    """
    claims = load_claims(split)
    examples = []

    for record in claims:
        claim_text = record["claim"]
        claim_id = record["id"]

        for doc_id_str, evidence_list in record.get("evidence", {}).items():
            doc_id = int(doc_id_str)
            if doc_id not in corpus:
                continue

            abstract = corpus[doc_id]["abstract"]

            # group rationale indices by label (a doc can have multiple entries)
            label_to_sentences = {}
            for ev in evidence_list:
                label = ev["label"]
                label_to_sentences.setdefault(label, [])
                label_to_sentences[label].extend(ev["sentences"])

            for label, sentence_indices in label_to_sentences.items():
                if label not in LABEL2ID:
                    continue
                evidence_text = get_evidence_text(
                    abstract, sentence_indices, context_window
                )
                examples.append(
                    {
                        "claim_id": claim_id,
                        "doc_id": doc_id,
                        "claim": claim_text,
                        "evidence": evidence_text,
                        "label": LABEL2ID[label],
                    }
                )

    return examples


class ScifactDataset(Dataset):
    """
    PyTorch Dataset for SciFact claim verification.

    Args:
        split:          'train', 'dev', or 'test'
        tokenizer:      HuggingFace tokenizer
        context_window: 0 for baseline, 1 for proposed method
        max_length:     max token length (256 or 512 per plan)
        data_dir:       path to scifact data folder
    """

    def __init__(
        self,
        split,
        tokenizer,
        context_window=0,
        max_length=256,
        data_dir=DATA_DIR,
    ):
        corpus = load_corpus(data_dir)
        self.examples = build_examples(split, corpus, context_window)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        encoding = self.tokenizer(
            ex["claim"],
            ex["evidence"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        tti = encoding.get("token_type_ids")
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": tti.squeeze(0) if tti is not None else None,
            "label": ex["label"],
            "claim_id": ex["claim_id"],
            "doc_id": ex["doc_id"],
        }


if __name__ == "__main__":
    # quick sanity check
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-mini")
    corpus = load_corpus()

    for window, name in [(0, "baseline"), (1, "proposed (+/-1 neighbor)")]:
        examples = build_examples("train", corpus, context_window=window)
        print(f"\n[{name}] train examples: {len(examples)}")
        ex = examples[0]
        print(f"  Claim   : {ex['claim']}")
        print(f"  Evidence: {ex['evidence'][:120]}...")
        print(f"  Label   : {ID2LABEL[ex['label']]}")

    print("\nTokenizing with BERT-mini...")
    ds_base = ScifactDataset("train", tokenizer, context_window=0)
    ds_prop = ScifactDataset("train", tokenizer, context_window=1)
    item = ds_base[0]
    print(f"  input_ids shape : {item['input_ids'].shape}")
    print(f"  Baseline  examples : {len(ds_base)}")
    print(f"  Proposed  examples : {len(ds_prop)}")
    print("\nSanity check passed.")
