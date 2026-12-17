"""
Inference interface for claim verification (Member 3).

Loads a trained BERT-mini checkpoint and exposes:

    verify(claim, evidence) -> {"label": "SUPPORT"|"CONTRADICT", "score": float}

Agent integration:
    - Call with gold rationale text (oracle) or retrieved sentence text (realistic)
    - If evidence is empty/missing, returns {"label": "UNCERTAIN", "score": 0.0}
    - Do NOT equate low confidence with a trained NOINFO class — this is a 2-class model

Usage (CLI):
    python verification/infer.py --claim "Aspirin reduces fever." \
                                  --evidence "Aspirin inhibits prostaglandin synthesis." \
                                  --checkpoint verification/checkpoints/baseline

Usage (Python):
    from verification.infer import Verifier
    v = Verifier("verification/checkpoints/baseline")
    result = v.verify("Aspirin reduces fever.", "Aspirin inhibits prostaglandin synthesis.")
    # {"label": "SUPPORT", "score": 0.91, "claim": ..., "evidence": ...}
"""

import argparse
import os

import torch
import torch.nn.functional as F
from transformers import BertForSequenceClassification, BertTokenizer

from dataset import ID2LABEL, LABEL2ID

DEFAULT_CHECKPOINT = os.path.join(os.path.dirname(__file__), "checkpoints", "baseline")
MAX_LENGTH = 256


class Verifier:
    """
    Wraps a trained BERT-mini checkpoint for claim verification inference.

    Args:
        checkpoint_dir: path to a saved checkpoint (from train.py)
        max_length:     max token length, should match training (default 256)
        device:         torch device string; auto-detected if None
    """

    def __init__(self, checkpoint_dir=DEFAULT_CHECKPOINT, max_length=MAX_LENGTH, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.max_length = max_length

        self.tokenizer = BertTokenizer.from_pretrained(checkpoint_dir)
        self.model = BertForSequenceClassification.from_pretrained(checkpoint_dir)
        self.model.to(self.device)
        self.model.train()  # keep in train mode (see train.py for why)

        print(f"Verifier loaded from: {checkpoint_dir}")
        print(f"Device: {self.device}")

    def verify(self, claim: str, evidence: str) -> dict:
        """
        Classify a (claim, evidence) pair.

        Args:
            claim:    the claim text to verify
            evidence: evidence text (gold rationale or retrieved sentences)

        Returns:
            {
                "label":    "SUPPORT" | "CONTRADICT" | "UNCERTAIN",
                "score":    float — confidence in the predicted label (0.0–1.0),
                "claim":    the input claim,
                "evidence": the input evidence,
            }

        Note:
            "UNCERTAIN" is returned when evidence is empty or whitespace only.
            It does NOT represent a trained class — the model only knows
            SUPPORT and CONTRADICT. Flag it in the agent as missing evidence.
        """
        if not evidence or not evidence.strip():
            return {
                "label": "UNCERTAIN",
                "score": 0.0,
                "claim": claim,
                "evidence": evidence,
            }

        encoding = self.tokenizer(
            claim,
            evidence,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids      = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        token_type_ids = encoding.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

        probs     = F.softmax(outputs.logits, dim=-1).squeeze(0)
        label_id  = probs.argmax().item()
        label     = ID2LABEL[label_id]
        score     = round(probs[label_id].item(), 4)

        return {
            "label":    label,
            "score":    score,
            "claim":    claim,
            "evidence": evidence,
        }

    def verify_batch(self, pairs: list) -> list:
        """
        Verify a list of (claim, evidence) dicts or tuples.

        Args:
            pairs: list of {"claim": ..., "evidence": ...} dicts
                   or list of (claim, evidence) tuples

        Returns:
            list of verify() result dicts
        """
        results = []
        for pair in pairs:
            if isinstance(pair, dict):
                claim    = pair["claim"]
                evidence = pair["evidence"]
            else:
                claim, evidence = pair
            results.append(self.verify(claim, evidence))
        return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify a claim against evidence.")
    parser.add_argument("--claim",      required=True,              help="Claim text")
    parser.add_argument("--evidence",   required=True,              help="Evidence text")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Path to checkpoint dir")
    parser.add_argument("--run-demo",   action="store_true",        help="Run built-in demo examples")
    args = parser.parse_args()

    verifier = Verifier(args.checkpoint)

    if args.run_demo:
        demo_pairs = [
            {
                "claim":    "1 in 5 million in UK have abnormal PrP positivity.",
                "evidence": "Of the 32,441 appendix samples 16 were positive for abnormal PrP, "
                            "indicating an overall prevalence of 493 per million.",
            },
            {
                "claim":    "Smoking is beneficial for lung health.",
                "evidence": "Cigarette smoking is the leading cause of preventable death and is "
                            "associated with a 15–30 fold increase in lung cancer risk.",
            },
            {
                "claim":    "Aspirin reduces fever in adults.",
                "evidence": "",  # missing evidence — should return UNCERTAIN
            },
        ]
        print("\n--- Demo results ---")
        for r in verifier.verify_batch(demo_pairs):
            print(f"  Label: {r['label']:12s}  Score: {r['score']:.4f}")
            print(f"  Claim   : {r['claim'][:80]}")
            print(f"  Evidence: {r['evidence'][:80] if r['evidence'] else '(empty)'}")
            print()
    else:
        result = verifier.verify(args.claim, args.evidence)
        print(f"\nLabel : {result['label']}")
        print(f"Score : {result['score']}")
