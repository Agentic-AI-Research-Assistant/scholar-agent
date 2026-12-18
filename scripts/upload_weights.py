"""
upload_weights.py

Uploads the local weights/ folder to one model repository on the
Hugging Face Hub, so anyone can download it with scripts/setup.py.
Run once by whoever has the weights, and again after retraining.

The repository mirrors the folder:
    extraction/   the five entity-extraction runs (each with model/)
    retrieval/    the trained retriever
    verification/ the claim verifier

Only what inference needs is uploaded: training logs, optimizer states
and Windows download leftovers are skipped.

Usage (from the repo root, after 'hf auth login' with a write token):
    python -m scripts.upload_weights --repo <user or org>/scholar-agent-weights
    python -m scripts.upload_weights --repo ... --private     # needs a token to download
"""

import argparse
from pathlib import Path

from pipeline import config

SKIP = ["*:Zone.Identifier", "*.log", "**/optimizer.pt", "**/scheduler.pt", "**/rng_state*.pth",
        "**/checkpoint-*/**", "**/__pycache__/**"]
COMPONENTS = ("extraction", "retrieval", "verification")


def main():
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description="Upload weights/ to the Hugging Face Hub.")
    parser.add_argument("--repo", required=True, help="Hub repository, e.g. myname/scholar-agent-weights")
    parser.add_argument("--private", action="store_true", help="Make the repository private")
    parser.add_argument("--weights-dir", type=Path, default=config.REPO_ROOT / "weights")
    args = parser.parse_args()

    missing = [c for c in COMPONENTS if not (args.weights_dir / c).is_dir()]
    if missing:
        raise SystemExit(f"Missing in {args.weights_dir}: {', '.join(missing)}")

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    for component in COMPONENTS:
        print(f"Uploading {component}/ ...", flush=True)
        api.upload_folder(repo_id=args.repo, repo_type="model",
                          folder_path=str(args.weights_dir / component), path_in_repo=component,
                          ignore_patterns=SKIP, commit_message=f"Upload {component} weights")
    print(f"\nDone: https://huggingface.co/{args.repo}")
    print(f"Set WEIGHTS_REPO={args.repo} in .env.example, so setup downloads from it.")


if __name__ == "__main__":
    main()
