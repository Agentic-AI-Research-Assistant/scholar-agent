"""
config.py

Settings for the pipeline, read from a .env file in the repo root.

Order of precedence, highest first:
    1. Command-line options (e.g. --model)
    2. Environment variables already set in the shell
    3. Values in .env
    4. The defaults below

.env holds secrets such as OPENAI_API_KEY and is ignored by git;
.env.example lists every setting and is committed.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = REPO_ROOT / ".env"


def load_env(path=ENV_FILE):
    """
    Read KEY=value lines into the environment, without overriding
    variables that are already set.

    Accepts blank lines, # comments, an optional 'export ' prefix and
    values in single or double quotes.

    Args:
        path (Path): The .env file; nothing happens if it is missing.

    Returns:
        dict: The variables that were set from the file.
    """
    path = Path(path)
    if not path.exists():
        return {}
    loaded = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:  # trailing comment after an unquoted value
            value = value.split(" #", 1)[0].rstrip()
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def repo_path(value):
    """A path from .env: absolute as given, relative to the repo root otherwise."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


load_env()

OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-6.1-terra")
CORPUS_PATH = repo_path(os.environ.get("CORPUS_PATH", "data/processed/corpus.jsonl"))
EXTRACTOR_DIR = repo_path(os.environ.get("EXTRACTOR_DIR", "weights/extraction"))
RETRIEVER_DIR = repo_path(os.environ.get("RETRIEVER_DIR", "weights/retrieval"))
VERIFIER_DIR = repo_path(os.environ.get("VERIFIER_DIR", "weights/verification"))
TOP_K = int(os.environ.get("TOP_K", "5"))
MIN_SUPPORT_SCORE = float(os.environ.get("MIN_SUPPORT_SCORE", "0.5"))

# Web app (app.py)
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
QUESTIONS_PER_SESSION = int(os.environ.get("QUESTIONS_PER_SESSION", "10"))
QUESTIONS_TOTAL = int(os.environ.get("QUESTIONS_TOTAL", "200"))