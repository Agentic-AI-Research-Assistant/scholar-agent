"""Tests for the system evaluation, with fake components and a fake judge."""

import csv
import json

from pipeline import evaluate_system as es
from pipeline.agent import ScholarAgent
from tests.test_pipeline import DOCS, FakeExtractor, FakeLLM, FakeVerifier, retrieve


def write_claims(path):
    rows = [
        {"id": 1, "claim": "Glucose restriction extends yeast lifespan.",
         "evidence": {"1": [{"sentences": [0], "label": "SUPPORT"}]}, "cited_doc_ids": [1]},
        {"id": 2, "claim": "Caloric restriction extends mouse lifespan.",
         "evidence": {"2": [{"sentences": [0], "label": "CONTRADICT"}]}, "cited_doc_ids": [2]},
        {"id": 3, "claim": "Something nobody studied.", "evidence": {}, "cited_doc_ids": [7]},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


class FakeJudge:
    """Says 'supports' for yeast answers; judges a pair supported only for doc 1."""

    def json(self, system, user):
        if user.startswith("Claim:"):
            return {"stance": "supports" if "yeast" in user.split("answered")[1] else "unclear"}
        judgments = []
        for line in user.split("Claims, each")[1].splitlines():
            if "(cites:" in line:
                cid = int(line.split(".")[0])
                for d in line.split("(cites:")[1].strip(" )").split(", "):
                    judgments.append({"claim": cid, "doc_id": d,
                                      "verdict": "supported" if d == "1" else "not_addressed"})
        return {"judgments": judgments}


def test_load_claims_labels_and_docs(tmp_path):
    claims = es.load_claims(write_claims(tmp_path / "c.jsonl"))
    assert [c["label"] for c in claims] == ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]
    assert claims[2]["evidence_docs"] == [] and claims[2]["cited_docs"] == ["7"]


def test_draw_is_nested():
    claims = [{"id": str(i)} for i in range(50)]
    assert es.draw(claims, 20, 0) == es.draw(claims, 30, 0)[:20]


def test_full_run_judge_and_scores(tmp_path):
    claims = es.load_claims(write_claims(tmp_path / "c.jsonl"))
    llm = es.CountingLLM(FakeLLM())
    agent = ScholarAgent(retrieve, FakeExtractor(), llm, FakeVerifier())
    answers = es.run_config("full", agent, llm, claims, tmp_path)
    assert len(answers) == 3 and all(r["llm_calls"] > 0 for r in answers.values())

    # A second run uses the cache: no new calls
    llm.calls = 0
    assert len(es.run_config("full", agent, llm, claims, tmp_path)) == 3 and llm.calls == 0

    judgments = es.judge_config("full", answers, claims, FakeJudge(), tmp_path)
    s = es.score(claims, answers, judgments)
    assert s["questions"] == 3
    assert s["evidence_recall@k"] == round(2 / 3, 4)   # docs 1 and 2 retrieved; doc 7 never is
    assert s["citation_precision"] == 0.5              # claims 1 and 2 cite doc 1; gold only for claim 1
    assert s["answer_accuracy"] == round(1 / 3, 4)     # only the SUPPORT claim's stance is right
    assert s["faithfulness"] == 1.0                    # every final claim cites doc 1, judged supported
    assert s["verifier"]["support_precision"] == 1.0
    assert "full" in es.format_table({"full": s}).splitlines()[0]


def test_judge_sample_and_agreement(tmp_path):
    claims = es.load_claims(write_claims(tmp_path / "c.jsonl"))
    llm = es.CountingLLM(FakeLLM())
    agent = ScholarAgent(retrieve, FakeExtractor(), llm, FakeVerifier())
    answers = es.run_config("full", agent, llm, claims, tmp_path)
    judgments = es.judge_config("full", answers, claims, FakeJudge(), tmp_path)
    sample = tmp_path / "judge_sample.csv"
    es.write_judge_sample(answers, judgments, sample, n=5)
    rows = list(csv.DictReader(open(sample)))
    assert rows and rows[0]["abstract"]
    for r in rows:
        r["human"] = r["judge"]
    rows[0]["human"] = "contradicted"
    with open(sample, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n, agree = es.judge_agreement(sample)
    assert n == len(rows) and agree == round((n - 1) / n, 3)


def test_missing_judgments_count_as_not_addressed():
    items = [("A claim.", ["1", "2"])]
    pairs = es.parse_judgments({"judgments": [{"claim": 1, "doc_id": "[1]", "verdict": "SUPPORTED"}]}, items)
    assert pairs == [["A claim.", "1", "supported"], ["A claim.", "2", "not_addressed"]]


def test_removed_claims_are_judged_for_the_verifier(tmp_path):
    """The verifier must be scored on the claims it rejected, not only on the survivors."""
    claims = es.load_claims(write_claims(tmp_path / "c.jsonl"))
    llm = es.CountingLLM(FakeLLM())
    agent = ScholarAgent(retrieve, FakeExtractor(), llm, FakeVerifier())
    answers = es.run_config("full", agent, llm, claims, tmp_path)
    first = answers["1"]["result"]
    assert {c["round"] for c in first["checked_claims"]} == {0, 1}       # both rounds recorded
    judgments = es.judge_config("full", answers, claims, FakeJudge(), tmp_path)
    s = es.score(claims, answers, judgments)
    v = s["verifier"]
    # FakeVerifier contradicts the mouse claim and FakeJudge finds doc 2 'not addressed':
    # that rejected pair now counts, so 'unsupported caught' is measured
    assert v["unsupported_caught"] == 1.0 and v["pairs"] > 3