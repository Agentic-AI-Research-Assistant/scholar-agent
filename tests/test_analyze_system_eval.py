"""Tests for the significance analysis, on known cases and a fake evaluation run."""

from pipeline import analyze_system_eval as an
from pipeline import evaluate_system as es
from pipeline.agent import ScholarAgent
from tests.test_system_eval import FakeJudge, write_claims
from tests.test_pipeline import FakeExtractor, FakeLLM, FakeVerifier, retrieve


def test_mcnemar_exact_known_values():
    # 10 items only the first system got right, none the other way: p = 2 / 2^10
    assert an.mcnemar_exact([True] * 10, [False] * 10) == (10, 0, 2 / 1024)
    # Disagreements split evenly: no evidence of a difference
    assert an.mcnemar_exact([True, False] * 5, [False, True] * 5)[2] == 1.0
    # Identical systems
    assert an.mcnemar_exact([True, False], [True, False]) == (0, 0, 1.0)


def test_bootstrap_interval_contains_the_difference():
    first = {str(i): {"num": i % 2, "den": 1} for i in range(40)}
    second = {str(i): {"num": 0, "den": 1} for i in range(40)}
    diff, low, high = an.bootstrap_diff(first, second, "num", "den", rounds=2000)
    assert diff == 0.5 and low <= diff <= high and low > 0


def test_analysis_runs_on_a_fake_evaluation(tmp_path):
    claims = es.load_claims(write_claims(tmp_path / "c.jsonl"))
    llm = es.CountingLLM(FakeLLM())
    outcomes = {}
    for name, verifier in (("full", FakeVerifier()), ("no_verify", None)):
        agent = ScholarAgent(retrieve, FakeExtractor(), llm, verifier)
        answers = es.run_config(name, agent, llm, claims, tmp_path)
        judgments = es.judge_config(name, answers, claims, FakeJudge(), tmp_path)
        outcomes[name] = an.per_claim(claims, answers, judgments)
    report = an.analyze(outcomes)
    assert "SUPPORT" in report and "full vs no_verify" in report and "McNemar p" in report