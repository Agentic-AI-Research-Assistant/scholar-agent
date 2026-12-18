"""
evaluate_system.py

End-to-end evaluation of Scholar Agent, answering the project question
"Do the trained components improve overall system quality?"

Data: SciFact dev claims (300 expert-written claims, each with the
abstracts that support or contradict it, or none). No component was
trained on them. Each claim is asked as a question; retrieval searches
with the bare claim, as the retriever was trained to.

Configurations (each trained component switched off in turn):
    full          trained retriever + entities + verification loop
    tfidf         keyword retrieval instead of the trained retriever
    no_entities   no extracted entities in the generator's prompt
    no_verify     no verification and no revision loop
    llm_only      the same OpenAI model alone: no retrieval, answers from its own
                  knowledge and names the papers it relies on

Measures, per configuration:
    evidence recall@k   a gold abstract is among the retrieved ones (automatic)
    citation precision  share of citations that point to a gold evidence abstract (automatic)
    gold paper found    for claims with evidence: the answer cites (system) or names by
                        title (llm_only) a gold evidence paper (automatic)
    answer accuracy     the answer's verdict matches SciFact's label (LLM judge)
    faithfulness        share of final claims their cited abstract supports (LLM judge)
    verifier agreement  the verifier's SUPPORT/CONTRADICT against the judge (full config)
    time and LLM calls per question

The judge should be a stronger model than the generator, so it does not
grade its own work. judge_sample.csv holds judge decisions to check by hand;
fill in its 'human' column and run with --agreement to report agreement.

Every answer and judgment is cached in experiments/system_eval/<run>/,
so an interrupted run resumes and nothing is paid for twice.

Usage (from the repo root):
    python -m pipeline.evaluate_system --n 10              # a cheap trial first
    python -m pipeline.evaluate_system --n 100
    python -m pipeline.evaluate_system --n 100 --label      # hand-check the judge
    python -m pipeline.evaluate_system --n 100 --agreement  # then its agreement with you
"""

import argparse
import csv
import json
import random
import re
import tarfile
from difflib import SequenceMatcher
import time
import urllib.request
from collections import Counter
from pathlib import Path

from pipeline import config

RELEASE_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
RELEASE_DIR = config.REPO_ROOT / "data/raw/scifact"       # the archive unpacks into data/
CLAIMS_DEV = RELEASE_DIR / "data/claims_dev.jsonl"
RELEASE_CORPUS = RELEASE_DIR / "data/corpus.jsonl"
OUT_ROOT = config.REPO_ROOT / "experiments/system_eval"

CONFIGS = {
    "full": {"retriever": "trained", "entities": True, "verify": True},
    "tfidf": {"retriever": "tfidf", "entities": True, "verify": True},
    "no_entities": {"retriever": "trained", "entities": False, "verify": True},
    "no_verify": {"retriever": "trained", "entities": True, "verify": False},
    "llm_only": {"retriever": None, "entities": False, "verify": False},
}

QUESTION = "Does the research literature support this claim? {claim}"
GOLD_STANCE = {"SUPPORT": "supports", "CONTRADICT": "contradicts", "NOT_ENOUGH_INFO": "unclear"}
JUDGE_SYSTEM = "You are a careful scientific fact-checker. You judge only from the texts given. Reply with JSON only."


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def download_release():
    """The official SciFact release (claims with gold evidence), downloaded once."""
    if CLAIMS_DEV.exists():
        return
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    archive = RELEASE_DIR / "scifact_release.tar.gz"
    print(f"Downloading {RELEASE_URL}")
    urllib.request.urlretrieve(RELEASE_URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(RELEASE_DIR)


def load_claims(path=CLAIMS_DEV):
    """
    SciFact dev claims with their gold verdict and abstracts.

    Returns:
        list[dict]: id, claim, label (SUPPORT, CONTRADICT or NOT_ENOUGH_INFO),
        evidence_docs (abstracts with a verdict), cited_docs (all relevant abstracts).
    """
    claims = []
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        evidence = row.get("evidence") or {}
        labels = Counter(ev["label"] for docs in evidence.values() for ev in docs)
        label = labels.most_common(1)[0][0] if labels else "NOT_ENOUGH_INFO"
        claims.append({
            "id": str(row["id"]), "claim": row["claim"], "label": label,
            "evidence_docs": sorted(str(d) for d in evidence),
            "cited_docs": sorted({str(d) for d in row.get("cited_doc_ids", [])} | {str(d) for d in evidence}),
        })
    return claims


def draw(claims, n, seed):
    """n claims in a fixed random order; a larger n contains a smaller one."""
    ordered = sorted(claims, key=lambda c: int(c["id"]))
    random.Random(seed).shuffle(ordered)
    return ordered[:n] if 0 < n < len(ordered) else ordered


def load_titles(path=RELEASE_CORPUS):
    """doc_id -> title, from the SciFact release corpus."""
    titles = {}
    if Path(path).exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                titles[str(row["doc_id"])] = row["title"]
    return titles


def same_title(a, b, threshold=0.85):
    """Whether two paper titles match, ignoring case, punctuation and small differences."""
    norm = lambda t: " ".join(re.sub(r"[^a-z0-9]+", " ", str(t).lower()).split())
    a, b = norm(a), norm(b)
    return bool(a and b) and SequenceMatcher(None, a, b).ratio() >= threshold


# ---------------------------------------------------------------------------
# Running the configurations
# ---------------------------------------------------------------------------

LLM_ONLY_PROMPT = """{question}

Answer from your own knowledge, in 2 to 6 sentences: does the research evidence support this claim, contradict it, or is it unclear?
Then list the published papers your answer rests on, by their exact titles, with first author and year if you know them. List only papers you are confident exist.

Answer with JSON: {{"answer": "...", "papers": [{{"title": "...", "first_author": "...", "year": 2015}}]}}"""


class LLMOnly:
    """The generator model alone: no retrieval, no entities, no verification."""

    def __init__(self, llm):
        self.llm = llm

    def run(self, question, query=None):
        reply = self.llm.json("You are a scientific research assistant. Reply with JSON only.",
                              LLM_ONLY_PROMPT.format(question=question))
        papers = [p for p in reply.get("papers", []) if isinstance(p, dict) and p.get("title")]
        return {"question": question, "retrieval": False, "sources": [], "entities": [],
                "answer": str(reply.get("answer", "")).strip(), "revised": False, "claims": [],
                "removed_claims": [], "checked_claims": [], "papers": papers}

class CountingLLM:
    """Wraps the LLM to count calls per question."""

    def __init__(self, llm):
        self.llm, self.calls = llm, 0

    def json(self, system, user):
        self.calls += 1
        return self.llm.json(system, user)


def build_agents(names, model):
    """One agent per configuration, sharing every loaded model."""
    from extraction.extractor import EntityExtractor
    from pipeline.agent import ScholarAgent, load_verifier, tfidf_retriever
    from pipeline.llm import LLM
    from pipeline.retriever import DenseRetriever

    llm = CountingLLM(LLM(model=model))
    systems = [n for n in names if CONFIGS[n]["retriever"] is not None]
    if not systems:
        return {n: LLMOnly(llm) for n in names}, llm
    extractor = EntityExtractor(model_root=config.EXTRACTOR_DIR)
    dense = DenseRetriever().retrieve if any(CONFIGS[n]["retriever"] == "trained" for n in names) else None
    tfidf = tfidf_retriever() if any(CONFIGS[n]["retriever"] == "tfidf" for n in names) else None
    verifier = None
    if any(CONFIGS[n]["verify"] for n in names):
        verifier, reason = load_verifier(config.VERIFIER_DIR)
        if verifier is None:
            raise SystemExit(f"Verification is needed but unavailable: {reason}")

    agents = {}
    for name in names:
        c = CONFIGS[name]
        if c["retriever"] is None:
            agents[name] = LLMOnly(llm)
            continue
        agents[name] = ScholarAgent(dense if c["retriever"] == "trained" else tfidf,
                                    extractor if c["entities"] else None, llm,
                                    verifier if c["verify"] else None,
                                    k=config.TOP_K, min_support_score=config.MIN_SUPPORT_SCORE)
    return agents, llm


def read_cache(path):
    if not path.exists():
        return {}
    return {r["claim_id"]: r for r in map(json.loads, open(path, encoding="utf-8")) if r}


def run_config(name, agent, llm, claims, out_dir):
    """Answer every claim with one configuration; cached per claim."""
    path = out_dir / f"answers_{name}.jsonl"
    done = read_cache(path)
    todo = [c for c in claims if c["id"] not in done]
    print(f"{name}: {len(done)} cached, {len(todo)} to run", flush=True)
    with open(path, "a", encoding="utf-8") as f:
        for i, c in enumerate(todo, 1):
            llm.calls, start = 0, time.time()
            try:
                result = agent.run(QUESTION.format(claim=c["claim"]), query=c["claim"])
            except Exception as err:  # keep going; rerun to retry
                print(f"  claim {c['id']} failed: {err}")
                continue
            record = {"claim_id": c["id"], "seconds": round(time.time() - start, 2),
                      "llm_calls": llm.calls, "result": result}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            done[c["id"]] = record
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    return done


# ---------------------------------------------------------------------------
# The judge
# ---------------------------------------------------------------------------

def stance_prompt(claim, answer):
    return f"""Claim: {claim}

An assistant answered whether research abstracts support this claim:
{answer}

What does the answer conclude about the claim?
- "supports": the answer says the evidence supports the claim
- "contradicts": the answer says the evidence contradicts it
- "unclear": the answer says the evidence is insufficient, mixed, or does not address it

Answer with JSON: {{"stance": "supports" | "contradicts" | "unclear"}}"""


def judged_items(result):
    """
    Every distinct claim to judge, with the abstracts it cites: the final
    claims plus every claim the verifier checked in any round (including
    those later removed), so the verifier can be scored on all its decisions.
    """
    items = {}
    for c in list(result.get("checked_claims", [])) + list(result["claims"]):
        if c["doc_ids"]:
            items.setdefault(c["text"], set()).update(c["doc_ids"])
    return [(text, sorted(docs)) for text, docs in items.items()]


def claims_prompt(result, items):
    texts = {s["doc_id"]: s for s in result["sources"]}
    cited = sorted({d for _, docs in items for d in docs})
    abstracts = "\n\n".join(f"[{d}] {texts[d].get('title', '')}\n{texts[d].get('text', '')}" for d in cited)
    lines = "\n".join(f"{i}. {text} (cites: {', '.join(docs)})" for i, (text, docs) in enumerate(items, 1))
    return f"""Abstracts:

{abstracts}

Claims, each with the abstracts it cites:
{lines}

For each claim and each abstract it cites, decide from the abstract alone:
- "supported": the abstract states the claim or clearly implies it
- "contradicted": the abstract says the opposite
- "not_addressed": the abstract does not say this

Answer with JSON: {{{{"judgments": [{{{{"claim": 1, "doc_id": "123", "verdict": "supported"}}}}]}}}}"""


def parse_judgments(answer, items):
    """[(claim text, doc_id, verdict)] for every pair; missing pairs count as not_addressed."""
    verdicts = {}
    for j in answer.get("judgments", []) if isinstance(answer, dict) else []:
        try:
            key = (int(j["claim"]), str(j["doc_id"]).strip("[] "))
        except (KeyError, TypeError, ValueError):
            continue
        v = str(j.get("verdict", "")).lower()
        verdicts[key] = v if v in ("supported", "contradicted", "not_addressed") else "not_addressed"
    return [[text, d, verdicts.get((i, d), "not_addressed")]
            for i, (text, docs) in enumerate(items, 1) for d in docs]


def judge_config(name, answers, claims, judge, out_dir):
    """Stance and claim judgments for one configuration; cached per claim."""
    path = out_dir / f"judgments_{name}.jsonl"
    done = read_cache(path)
    by_id = {c["id"]: c for c in claims}
    todo = [cid for cid in answers if cid not in done and cid in by_id]
    print(f"judging {name}: {len(done)} cached, {len(todo)} to judge", flush=True)
    with open(path, "a", encoding="utf-8") as f:
        for cid in todo:
            result = answers[cid]["result"]
            try:
                stance = str(judge.json(JUDGE_SYSTEM, stance_prompt(by_id[cid]["claim"], result["answer"]))
                             .get("stance", "unclear")).lower()
                items = judged_items(result)
                pairs = (parse_judgments(judge.json(JUDGE_SYSTEM, claims_prompt(result, items)), items)
                         if items else [])
            except Exception as err:
                print(f"  judging claim {cid} failed: {err}")
                continue
            record = {"claim_id": cid, "stance": stance if stance in GOLD_STANCE.values() else "unclear",
                      "pairs": pairs}
            f.write(json.dumps(record) + "\n")
            f.flush()
            done[cid] = record
    return done


# ---------------------------------------------------------------------------
# Scores (pure Python, testable without models)
# ---------------------------------------------------------------------------

def gold_found(claim, result, titles):
    """For a claim with gold evidence: whether the answer cites or names a gold paper (else None)."""
    if not claim["evidence_docs"]:
        return None
    if result.get("retrieval", True):
        return any(d in claim["evidence_docs"] for c in result["claims"] for d in c["doc_ids"])
    gold = [titles[d] for d in claim["evidence_docs"] if d in titles]
    return any(same_title(p["title"], g) for p in result.get("papers", []) for g in gold)


def score(claims, answers, judgments, titles=None):
    """
    All measures for one configuration.

    Args:
        claims (list[dict]): From load_claims().
        answers (dict): claim_id -> answer record.
        judgments (dict): claim_id -> judgment record.

    Returns:
        dict: The measures, each with its number of cases.
    """
    by_id = {c["id"]: c for c in claims}
    recall_hits = recall_n = cite_good = cite_n = acc_hits = acc_n = 0
    faithful = final_claims = empty = 0
    acc_by_label = Counter(), Counter()
    agree = Counter()  # (verifier says support, judge says supported) -> count
    seconds, calls, revised, removed = [], [], 0, 0
    found = found_n = 0
    titles = titles or {}
    has_retrieval = any(rec["result"].get("retrieval", True) for rec in answers.values())

    for cid, rec in answers.items():
        c, result = by_id.get(cid), rec["result"]
        if c is None:
            continue
        retrieved = {s["doc_id"] for s in result["sources"]}
        g = gold_found(c, result, titles)
        if g is not None:
            found_n += 1
            found += g
        if c["cited_docs"] and result.get("retrieval", True):
            recall_n += 1
            recall_hits += bool(retrieved & set(c["cited_docs"]))
        if c["evidence_docs"]:
            for claim in result["claims"]:
                for d in claim["doc_ids"]:
                    cite_n += 1
                    cite_good += d in c["evidence_docs"]
        seconds.append(rec["seconds"])
        calls.append(rec["llm_calls"])
        revised += result.get("revised", False)
        removed += len(result.get("removed_claims", []))

        j = judgments.get(cid)
        if j is None:
            continue
        gold = GOLD_STANCE[c["label"]]
        acc_n += 1
        acc_hits += j["stance"] == gold
        acc_by_label[0][c["label"]] += 1
        acc_by_label[1][c["label"]] += j["stance"] == gold

        verdict = {(text, d): v for text, d, v in j["pairs"]}
        empty += not result["claims"]
        for claim in result["claims"]:
            final_claims += 1
            faithful += any(verdict.get((claim["text"], d)) == "supported" for d in claim["doc_ids"])
        seen = set()
        for claim in result.get("checked_claims", []):
            for v in claim.get("verification", []):
                key = (claim["text"], v["doc_id"])
                if key in seen or key not in verdict:
                    continue
                seen.add(key)
                agree[(v["label"] == "SUPPORT", verdict[key] == "supported")] += 1

    def rate(a, b):
        return round(a / b, 4) if b else None

    out = {
        "questions": len(seconds),
        "evidence_recall@k": rate(recall_hits, recall_n),
        "citation_precision": rate(cite_good, cite_n),
        "answer_accuracy": rate(acc_hits, acc_n),
        "gold_paper_found": rate(found, found_n),
        "faithfulness": rate(faithful, final_claims),
        "claims_per_answer": rate(final_claims, acc_n) if has_retrieval else None,
        "empty_answers": rate(empty, acc_n) if has_retrieval else None,
        "revised_share": rate(revised, len(seconds)),
        "removed_claims": removed,
        "seconds_per_question": rate(sum(seconds), len(seconds)),
        "llm_calls_per_question": rate(sum(calls), len(calls)),
        "accuracy_by_label": {lab: rate(acc_by_label[1][lab], n) for lab, n in acc_by_label[0].items()},
        "counts": {"recall": recall_n, "citations": cite_n, "judged": acc_n, "final_claims": final_claims,
                   "gold_paper": found_n},
    }
    pairs = sum(agree.values())
    if pairs:
        says_support = agree[(True, True)] + agree[(True, False)]
        judge_not = agree[(True, False)] + agree[(False, False)]
        judge_yes = agree[(True, True)] + agree[(False, True)]
        out["verifier"] = {
            "pairs": pairs,
            "judge_supported": judge_yes,
            "judge_unsupported": judge_not,
            "agreement": rate(agree[(True, True)] + agree[(False, False)], pairs),
            "support_precision": rate(agree[(True, True)], says_support),
            "unsupported_caught": rate(agree[(False, False)], judge_not),
            "supported_rejected": rate(agree[(False, True)], judge_yes),
        }
    return out


def format_table(scores):
    rows = [("Evidence recall@k", "evidence_recall@k"), ("Citation precision", "citation_precision"),
            ("Gold paper cited or named", "gold_paper_found"),
            ("Answer accuracy", "answer_accuracy"), ("Faithfulness", "faithfulness"),
            ("Claims per answer", "claims_per_answer"), ("Answers with no claims", "empty_answers"),
            ("Revised (share)", "revised_share"),
            ("Seconds per question", "seconds_per_question"), ("LLM calls per question", "llm_calls_per_question")]
    names = list(scores)
    lines = [f"{'':<26}" + "".join(f"{n:>14}" for n in names)]
    for label, key in rows:
        lines.append(f"{label:<26}" + "".join(
            f"{scores[n][key]:>14.3f}" if isinstance(scores[n][key], (int, float)) else f"{'-':>14}"
            for n in names))
    lines.append(f"{'Questions':<26}" + "".join(f"{scores[n]['questions']:>14}" for n in names))
    if "verifier" in scores.get("full", {}):
        v = scores["full"]["verifier"]
        def show(x, why):
            return f"{x:.3f}" if x is not None else f"n/a ({why})"
        lines += ["", f"Verifier against the judge, full system: {v['pairs']} claim-abstract pairs it checked, "
                      f"{v['judge_supported']} supported and {v['judge_unsupported']} unsupported by the judge",
                  f"  agreement                       {show(v['agreement'], 'no pairs')}",
                  f"  supported pairs it rejected     {show(v['supported_rejected'], 'the judge found none supported')}",
                  f"  unsupported pairs it caught     {show(v['unsupported_caught'], 'the judge found none unsupported')}",
                  f"  precision of its SUPPORT        {show(v['support_precision'], 'it never said SUPPORT')}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Hand-checking the judge
# ---------------------------------------------------------------------------

def write_judge_sample(answers, judgments, path, n=20, seed=0):
    """judge_sample.csv: n claim-abstract decisions for a human to check."""
    rows = []
    for cid, j in judgments.items():
        texts = {s["doc_id"]: s.get("text", "") for s in answers[cid]["result"]["sources"]}
        for text, d, v in j["pairs"]:
            rows.append({"claim_id": cid, "claim": text, "doc_id": d,
                         "abstract": texts.get(d, ""), "judge": v, "human": ""})
    random.Random(seed).shuffle(rows)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["claim_id", "claim", "doc_id", "abstract", "judge", "human"])
        writer.writeheader()
        writer.writerows(rows[:n])


def label_judge_sample(path, ask=input, show=print):
    """
    Hand-label judge_sample.csv in the terminal, without showing the judge's verdict.
    Saves after every answer; rows already labeled are skipped, so labeling can resume.
    """
    import textwrap

    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    names = {"s": "supported", "c": "contradicted", "n": "not_addressed"}
    todo = [r for r in rows if not r["human"].strip()]
    show(f"{len(rows) - len(todo)} of {len(rows)} already labeled. Judge only from the abstract's text.")
    for r in todo:
        show(f"\n===== {rows.index(r) + 1} of {len(rows)} =====\nCLAIM: {r['claim']}\n\nABSTRACT:")
        show(textwrap.fill(r["abstract"], 100))
        answer = ""
        while answer not in names:
            answer = ask("\nDoes the abstract support the claim? "
                         "s = supported, c = contradicted, n = not addressed: ").strip().lower()
        r["human"] = names[answer]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    show("All rows labeled. Now run with --agreement.")


def judge_agreement(path):
    """Agreement of the judge with the filled-in 'human' column."""
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["human"].strip()]
    same = sum(r["human"].strip().lower() == r["judge"] for r in rows)
    return len(rows), (round(same / len(rows), 3) if rows else None)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    from pipeline.llm import LLM

    parser = argparse.ArgumentParser(description="Evaluate the whole system on SciFact dev claims.")
    parser.add_argument("--n", type=int, default=100, help="Claims to use; 0 means all 300")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--configs", default=",".join(CONFIGS), help="Comma-separated: " + ", ".join(CONFIGS))
    parser.add_argument("--model", default=config.OPENAI_MODEL, help="Generator model")
    parser.add_argument("--judge-model", default="gpt-6.2-sol", help="Judge model (stronger than the generator)")
    parser.add_argument("--run-name", default=None, help="Output folder name (default: n<N>_seed<S>)")
    parser.add_argument("--label", action="store_true", help="Hand-label judge_sample.csv in the terminal")
    parser.add_argument("--agreement", action="store_true", help="Report judge agreement from judge_sample.csv")
    args = parser.parse_args()

    out_dir = OUT_ROOT / (args.run_name or f"n{args.n}_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.label:
        label_judge_sample(out_dir / "judge_sample.csv")
        return
    if args.agreement:
        n, agree = judge_agreement(out_dir / "judge_sample.csv")
        print(f"Judge agrees with the human labels on {agree} of {n} checked decisions.")
        return

    names = [n.strip() for n in args.configs.split(",") if n.strip()]
    unknown = set(names) - set(CONFIGS)
    if unknown:
        raise SystemExit(f"Unknown configurations: {', '.join(sorted(unknown))}")

    download_release()
    claims = draw(load_claims(), args.n, args.seed)
    print(f"{len(claims)} SciFact dev claims: {dict(Counter(c['label'] for c in claims))}")

    titles = load_titles()
    agents, llm = build_agents(names, args.model)
    judge = LLM(model=args.judge_model)
    scores = {}
    for name in names:
        answers = run_config(name, agents[name], llm, claims, out_dir)
        judgments = judge_config(name, answers, claims, judge, out_dir)
        scores[name] = score(claims, answers, judgments, titles)
        if name == "full":
            write_judge_sample(answers, judgments, out_dir / "judge_sample.csv")

    table = format_table(scores)
    print("\n" + table)
    (out_dir / "summary.txt").write_text(table + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(
        {"generator": args.model, "judge": args.judge_model, "n": len(claims), "seed": args.seed,
         "scores": scores}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir}/summary.txt and summary.json; hand-check {out_dir}/judge_sample.csv")


if __name__ == "__main__":
    main()