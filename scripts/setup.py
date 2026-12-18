"""
setup.py

Gets a fresh clone ready to run, then checks everything the pipeline needs.

    1. .env          created from .env.example if missing
    2. weights       downloaded from the Hugging Face Hub (WEIGHTS_REPO) if missing
    3. corpus        data/processed/corpus.jsonl built from SciFact if missing
    4. check         libraries, GPU, weights, corpus, verification code, API key

Safe to run again: it only does what is still missing.

Usage (from the repo root, inside the project's environment):
    python -m scripts.setup            # set up and check
    python -m scripts.setup --check    # only check, change nothing
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

from pipeline import config

ROOT = config.REPO_ROOT
WEIGHTS_DIR = ROOT / "weights"


def ok(msg):
    print(f"  ✓ {msg}")


def bad(msg):
    print(f"  ✗ {msg}")
    return False


# ---------------------------------------------------------------------------
# What each component needs on disk
# ---------------------------------------------------------------------------

def weights_present():
    """{component: (present, description)} for the three weight folders."""
    runs = sorted(config.EXTRACTOR_DIR.glob("*/model")) if config.EXTRACTOR_DIR.is_dir() else []
    return {
        "extraction": (len(runs) > 0, f"{len(runs)} extraction model(s) in {config.EXTRACTOR_DIR}"),
        "retrieval": ((config.RETRIEVER_DIR / "config.json").exists()
                      and (config.RETRIEVER_DIR / "1_Pooling").is_dir(),
                      f"retriever in {config.RETRIEVER_DIR}"),
        "verification": ((config.VERIFIER_DIR / "config.json").exists(),
                         f"verifier in {config.VERIFIER_DIR}"),
    }


# ---------------------------------------------------------------------------
# Setup steps
# ---------------------------------------------------------------------------

def ensure_env_file():
    env, example = ROOT / ".env", ROOT / ".env.example"
    if env.exists():
        return
    shutil.copy(example, env)
    config.load_env(env)
    print(f"Created .env from .env.example. Add your OpenAI key to {env}.")


def download_weights():
    missing = [name for name, (present, _) in weights_present().items() if not present]
    if not missing:
        return
    repo = os.environ.get("WEIGHTS_REPO", "").strip()
    if not repo:
        print(f"Weights missing ({', '.join(missing)}) and WEIGHTS_REPO is not set in .env; skipping download.")
        return
    from huggingface_hub import snapshot_download

    print(f"Downloading {', '.join(missing)} weights from {repo} ...", flush=True)
    snapshot_download(repo_id=repo, repo_type="model", local_dir=str(WEIGHTS_DIR),
                      allow_patterns=[f"{name}/*" for name in missing])


def build_corpus():
    if config.CORPUS_PATH.exists():
        return
    print("Building the retrieval corpus ...", flush=True)
    from retrieval import build_corpus as bc
    bc.main()


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check():
    print("\nChecking the setup:")
    good = True

    if sys.version_info < (3, 10):
        good = bad(f"Python {sys.version.split()[0]}: 3.10 or newer is needed")
    else:
        ok(f"Python {sys.version.split()[0]}")

    from importlib.metadata import PackageNotFoundError, version
    for package in ("torch", "transformers", "langgraph", "pandas", "scikit-learn", "huggingface_hub"):
        try:
            ok(f"{package} {version(package)}")
        except PackageNotFoundError:
            good = bad(f"{package} is not installed (pip install -r requirements.txt)")

    try:
        import torch
        if torch.cuda.is_available():
            ok(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("  - no GPU found: everything runs on the CPU, more slowly")
    except ImportError:
        pass

    for name, (present, description) in weights_present().items():
        if present:
            ok(description)
        else:
            good = bad(f"missing {description}")

    if config.CORPUS_PATH.exists():
        with open(config.CORPUS_PATH, encoding="utf-8") as f:
            ok(f"corpus: {sum(1 for _ in f)} abstracts in {config.CORPUS_PATH}")
    else:
        good = bad(f"missing corpus {config.CORPUS_PATH} (python -m retrieval.build_corpus)")

    if (ROOT / "verification" / "infer.py").exists():
        ok("verification code (verification/infer.py)")
    else:
        good = bad("verification/infer.py is missing: pull the latest main")

    key = os.environ.get("OPENAI_API_KEY", "")
    if key and not key.startswith("sk-..."):
        ok("OPENAI_API_KEY is set")
    else:
        good = bad("OPENAI_API_KEY is not set: add your key to .env")

    print("\nReady: python -m pipeline.agent \"your question\"" if good else
          "\nFix the ✗ items above, then run this again.")
    return good


def main():
    parser = argparse.ArgumentParser(description="Set up and check the Scholar Agent project.")
    parser.add_argument("--check", action="store_true", help="Only check, change nothing")
    args = parser.parse_args()

    os.chdir(ROOT)  # the data scripts use paths relative to the repo root
    if not args.check:
        ensure_env_file()
        download_weights()
        build_corpus()
    sys.exit(0 if check() else 1)


if __name__ == "__main__":
    main()
