"""
llm_label.py

Labels biomedical abstracts with an OpenAI model, to make silver-standard
training data for adapting the entity extractor to biomedical text.

The labeling rules match the ones used for the biomedical test set
(extraction/annotate.html, data/processed/biomed_eval/llm_labels.json).
The test abstracts are always excluded, so they never reach training.

Steps:
    1. Draws N abstracts from the corpus (BEIR SciFact), excluding the
       test sample, with a fixed seed.
    2. Asks the model for the entity phrases of each abstract and their
       types, as JSON. Answers are cached one file per abstract, so an
       interrupted run continues where it stopped and nothing is paid twice.
    3. Places every phrase in the text with apply_labels.label_document()
       (whole words, longest phrase first) and writes the silver file.

Outputs (in data/processed/biomed_silver/):
    abstracts.jsonl   The drawn abstracts
    raw/<doc_id>.json The model's answer per abstract (the cache)
    llm_labels.json   All phrase labels, same format as the test set's
    silver.jsonl      Entities with character offsets (annotate.html format)

Usage (from the repo root, with OPENAI_API_KEY set):
    python -m extraction.llm_label --model <model name> [--n 400] [--workers 4]
    python -m extraction.llm_label --model <model name> --n 10   # a cheap trial first
    python -m extraction.llm_label --model <model name> --n 0    # every eligible abstract
"""

import argparse
import json
import os
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from extraction.apply_labels import ENTITY_TYPES, label_document
from extraction.biomed_sample import DEFAULT_CORPUS, MAX_WORDS, MIN_WORDS, load_corpus


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

API_URL = "https://api.openai.com/v1/chat/completions"
OUT_DIR = Path("data/processed/biomed_silver")
TEST_SAMPLE = Path("data/processed/biomed_eval/sample.jsonl")

# Variants a model may return, mapped to the label names the extractor uses
TYPE_ALIASES = {
    "otherscientificterm": "OtherScientificTerm",
    "other scientific term": "OtherScientificTerm", "ost": "OtherScientificTerm",
    "task": "Task", "method": "Method", "metric": "Metric", "material": "Material", "generic": "Generic",
}

SYSTEM_PROMPT = "You annotate scientific entities in biomedical abstracts. Reply with JSON only."

GUIDELINES = """Label the entities in the abstract below with these six types (from the SciERC dataset).

Task: the problem, goal or application studied. Examples: "identify genes associated with spontaneous HCV clearance", "treatment stratification", "cell fate decisions".
Method: a technique, procedure, assay, treatment, intervention, or statistical or computational model. Examples: "multivariate logistic regression", "positron emission tomography", "sodium hyaluronate", "small interfering RNAs", "meta-analyses".
Metric: a measure used to evaluate or quantify something. Examples: "odds ratio", "prevalence", "sensitivity", "95% confidence interval", "P-values", "fractional turnover rate".
Material: data, samples, subjects or experimental systems that were used. Examples: "patients with Graves' disease", "C2C12 myotubes", "serum", "Nlrp3-deficient mice", "questionnaire data", "Drosophila".
OtherScientificTerm: any other scientific concept: genes, proteins, molecules, diseases, biological processes, pathways, and cells or organisms discussed as concepts. Examples: "TolC", "insulin resistance", "Alzheimer's disease", "apoptosis", "IL-6".
Generic: a general phrase standing for an entity named elsewhere. Examples: "these antibodies", "this mechanism", "this complex".

Rules:
- Copy every entity exactly as it appears in the abstract: same spelling, capitalization, punctuation and spacing.
- Use whole words only, and leave out a leading "the" or "a".
- Label the longest span that names one thing, such as "outer membrane channel TolC". Entities cannot overlap.
- List each distinct phrase once; it is applied to every place it appears. If a shorter form also appears on its own elsewhere, such as "TolC", list it too.
- Do not label plain numbers, statistics values or section headings such as BACKGROUND or METHODS.

Answer with JSON of this form:
{"entities": [{"text": "...", "type": "Task|Method|Metric|Material|OtherScientificTerm|Generic"}]}

Example abstract:
We measured ferritin in serum from 120 patients with chronic kidney disease using a chemiluminescence immunoassay. Ferritin was associated with anemia (odds ratio 2.1), suggesting that ferritin could guide iron supplementation.

Example answer:
{"entities": [{"text": "ferritin", "type": "OtherScientificTerm"}, {"text": "Ferritin", "type": "OtherScientificTerm"}, {"text": "serum", "type": "Material"}, {"text": "120 patients with chronic kidney disease", "type": "Material"}, {"text": "chemiluminescence immunoassay", "type": "Method"}, {"text": "anemia", "type": "OtherScientificTerm"}, {"text": "odds ratio", "type": "Metric"}, {"text": "iron supplementation", "type": "Method"}]}

Abstract:
"""


# ---------------------------------------------------------------------------
# Choosing abstracts
# ---------------------------------------------------------------------------

def draw_nested(records, n, seed):
    """
    Draw n abstracts so that a larger n always contains a smaller one.

    The eligible abstracts are shuffled once with the seed and the first
    n are taken, so going from --n 400 to --n 1000 keeps the same 400
    (already labeled and cached) and adds 600 new ones.

    Args:
        records (list[dict]): Corpus records with '_id', 'title', 'text'.
        n (int): Number of abstracts; 0 or more than available means all.
        seed (int): Random seed.

    Returns:
        list[dict]: {"doc_id", "title", "text"} per abstract.
    """
    eligible = [r for r in records if MIN_WORDS <= len(r.get("text", "").split()) <= MAX_WORDS]
    eligible.sort(key=lambda r: str(r["_id"]))
    random.Random(seed).shuffle(eligible)
    chosen = eligible[:n] if 0 < n < len(eligible) else eligible
    return [{"doc_id": str(r["_id"]), "title": r.get("title", ""), "text": r["text"]} for r in chosen]


# ---------------------------------------------------------------------------
# Talking to the model
# ---------------------------------------------------------------------------

def call_model(text, model, api_key, max_retries=5):
    """
    Ask the model for the entities of one abstract.

    Args:
        text (str): The abstract.
        model (str): OpenAI model name.
        api_key (str): OpenAI API key.
        max_retries (int): Attempts on rate limits and server errors.

    Returns:
        dict: The parsed JSON answer.
    """
    body = json.dumps({
        "model": model,
        # No temperature: newer reasoning models accept only their default
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": GUIDELINES + text}],
    }).encode("utf-8")
    request = urllib.request.Request(API_URL, data=body, headers={
        "Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})

    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                reply = json.loads(response.read())
            return json.loads(reply["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as err:
            # Retry rate limits and server errors; anything else is a real problem
            if err.code != 429 and err.code < 500 or attempt == max_retries - 1:
                raise RuntimeError(f"API error {err.code}: {err.read().decode()[:300]}") from err
            time.sleep(float(err.headers.get("retry-after") or 2 ** (attempt + 1)))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            if attempt == max_retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))


def to_phrases(answer):
    """
    Turn the model's answer into [phrase, entity_type] pairs.

    Args:
        answer (dict): Parsed JSON from call_model().

    Returns:
        tuple: (phrases, dropped) where dropped counts entries with a
        missing text or an unknown type.
    """
    phrases, seen, dropped = [], set(), 0
    for entry in answer.get("entities", []):
        text = entry.get("text") if isinstance(entry, dict) else None
        raw_type = str(entry.get("type", "")) if isinstance(entry, dict) else ""
        entity_type = TYPE_ALIASES.get(raw_type.strip().lower().replace("_", " ").replace("-", " "),
                                       raw_type if raw_type in ENTITY_TYPES else None)
        if not text or not text.strip() or entity_type is None:
            dropped += 1
            continue
        if text not in seen:
            seen.add(text)
            phrases.append([text, entity_type])
    return phrases, dropped


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def label_all(docs, model, api_key, raw_dir, workers, call=call_model):
    """
    Get an answer for every abstract, reusing cached answers.

    Args:
        docs (list[dict]): Abstracts with 'doc_id' and 'text'.
        model, api_key: Passed on to the model call.
        raw_dir (Path): Cache folder, one JSON file per abstract.
        workers (int): Parallel requests.
        call (callable): The model call (replaceable in tests).

    Returns:
        tuple: (answers by doc_id, list of (doc_id, error) for failures)
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    answers, failures, todo = {}, [], []
    for doc in docs:
        cached = raw_dir / f"{doc['doc_id']}.json"
        if cached.exists():
            answers[doc["doc_id"]] = json.loads(cached.read_text(encoding="utf-8"))
        else:
            todo.append(doc)
    print(f"{len(answers)} cached, {len(todo)} to label with {model}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(call, doc["text"], model, api_key): doc for doc in todo}
        for done, future in enumerate(as_completed(futures), 1):
            doc = futures[future]
            try:
                answer = future.result()
            except Exception as err:  # keep going; failed abstracts are retried on the next run
                failures.append((doc["doc_id"], str(err)[:200]))
                continue
            (raw_dir / f"{doc['doc_id']}.json").write_text(json.dumps(answer, ensure_ascii=False),
                                                         encoding="utf-8")
            answers[doc["doc_id"]] = answer
            if done % 25 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} labeled", flush=True)
    return answers, failures


def main():
    parser = argparse.ArgumentParser(description="Label biomedical abstracts with an OpenAI model.")
    parser.add_argument("--model", required=True, help="OpenAI model name, as in your API dashboard")
    parser.add_argument("--n", type=int, default=400, help="Abstracts to label; 0 means all (default: 400)")
    parser.add_argument("--seed", type=int, default=1, help="Sampling seed (default: 1)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel requests (default: 4)")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    from pipeline.config import load_env
    load_env()  # OPENAI_API_KEY may be in .env
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set: add it to .env (see .env.example)")

    # Never label (and so never train on) the test abstracts
    test_ids = {json.loads(line)["doc_id"] for line in open(TEST_SAMPLE, encoding="utf-8") if line.strip()}
    records = [r for r in load_corpus(args.corpus) if str(r["_id"]) not in test_ids]
    docs = draw_nested(records, args.n, args.seed)
    print(f"{len(docs)} abstracts drawn from {len(records)} (test abstracts excluded)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "abstracts.jsonl", "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    answers, failures = label_all(docs, args.model, api_key, args.out_dir / "raw", args.workers)

    # Phrases -> character offsets, exactly as for the test set
    labels, total, not_placed, dropped = {}, 0, 0, 0
    with open(args.out_dir / "silver.jsonl", "w", encoding="utf-8") as f:
        for doc in docs:
            if doc["doc_id"] not in answers:
                continue
            phrases, n_dropped = to_phrases(answers[doc["doc_id"]])
            dropped += n_dropped
            labels[doc["doc_id"]] = phrases
            spans, problems = label_document(doc["text"], phrases)
            not_placed += sum(p.startswith("not found") for p in problems)
            entities = [{"doc_id": doc["doc_id"], "entity_type": t, "text": doc["text"][s:e],
                         "start": s, "end": e} for s, e, t in spans]
            total += len(entities)
            f.write(json.dumps({"doc_id": doc["doc_id"], "title": doc["title"], "text": doc["text"],
                                "done": True, "entities": entities}, ensure_ascii=False) + "\n")

    meta = {"annotator": f"OpenAI {args.model}, single pass; not human-verified",
            "scheme": "SciERC entity types, same rules as the biomedical test set",
            "labels": labels}
    (args.out_dir / "llm_labels.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")

    print(f"\nLabeled {len(labels)} of {len(docs)} abstracts: {total} entities.")
    print(f"Skipped {not_placed} phrases not found as whole words, {dropped} with an unknown type.")
    if failures:
        print(f"{len(failures)} abstracts failed (rerun to retry them). First: {failures[0]}")
    print(f"Saved {args.out_dir / 'silver.jsonl'}")


if __name__ == "__main__":
    main()