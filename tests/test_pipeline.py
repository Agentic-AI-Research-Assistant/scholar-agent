"""Tests for the pipeline, with fake components: no model, API key or GPU needed."""

import json
import math

from pipeline.agent import ScholarAgent, tfidf_retriever
from pipeline.generator import clean_ids, format_sources, split_claims

DOCS = [{"doc_id": "1", "score": 0.9, "title": "Yeast lifespan", "text": "Glucose restriction extends lifespan in yeast."},
        {"doc_id": "2", "score": 0.5, "title": "Mice", "text": "Caloric restriction had no effect on mice."}]


class FakeLLM:
    """Answers by prompt type; the second answer (after revision) drops the bad claim."""

    def __init__(self):
        self.calls = []

    def json(self, system, user):
        self.calls.append(user)
        revised = any("Previous answer" in c for c in self.calls)
        if user.startswith("Split this answer"):
            claims = [{"text": "Glucose restriction extends yeast lifespan.", "doc_ids": ["1"]}]
            if not revised:
                claims.append({"text": "Caloric restriction extends mouse lifespan.", "doc_ids": ["2", "999"]})
            return {"claims": claims}
        return {"answer": "Glucose restriction extends yeast lifespan [1]." +
                ("" if revised else " It also extends mouse lifespan [2].")}


class FakeVerifier:
    def verify_batch(self, pairs):
        return [{"label": "SUPPORT" if "yeast" in claim else "CONTRADICT", "score": 0.8, "evidence": ev}
                for claim, ev in pairs]


class FakeExtractor:
    def extract_many(self, docs):
        return [{"doc_id": "1", "entity_type": "Material", "text": "yeast", "start": 39, "end": 44}]


def retrieve(query, k=5):
    return DOCS[:k]


def test_made_up_citations_are_dropped():
    assert clean_ids(["2", "[1]", "999", 2], {"1", "2"}) == ["2", "1"]


def test_sources_include_key_concepts():
    text = format_sources(DOCS, FakeExtractor().extract_many(DOCS))
    assert "[1] Yeast lifespan" in text and "Key concepts: yeast (Material)" in text


def test_split_claims_numbers_and_filters():
    claims = split_claims(FakeLLM(), "answer", {"1", "2"})
    assert [c["claim_id"] for c in claims] == [1, 2]
    assert claims[1]["doc_ids"] == ["2"]  # 999 was not retrieved


def test_unsupported_claim_triggers_one_revision():
    llm = FakeLLM()
    result = ScholarAgent(retrieve, FakeExtractor(), llm, FakeVerifier()).answer("Does it?")
    assert result["revised"] is True
    assert [c["supported"] for c in result["claims"]] == [True]
    assert result["citations"] == [{"claim_id": 1, "doc_id": "1",
                                    "evidence_text": DOCS[0]["text"]}]
    assert sum("Previous answer" in c for c in llm.calls) == 1


def test_without_verifier_claims_are_unchecked():
    result = ScholarAgent(retrieve, FakeExtractor(), FakeLLM(), verifier=None).answer("Does it?")
    assert result["revised"] is False
    assert all(c["supported"] is None for c in result["claims"])
    assert result["citations"] == []


def test_no_documents_gives_explicit_empty_answer():
    result = ScholarAgent(lambda q, k: [], None, FakeLLM()).answer("Anything?")
    assert result["claims"] == [] and "No relevant abstracts" in result["answer"]


def test_tfidf_retriever_returns_contract_fields(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rows = [{"doc_id": d["doc_id"], "title": d["title"], "abstract": d["text"],
             "model_text": d["title"] + ". " + d["text"]} for d in DOCS]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    hits = tfidf_retriever(path)("yeast glucose", k=1)
    assert hits[0]["doc_id"] == "1" and set(hits[0]) == {"doc_id", "score", "title", "text"}


def test_env_file_parsing_and_precedence(tmp_path, monkeypatch):
    from pipeline.config import load_env
    env = tmp_path / ".env"
    env.write_text("# comment\n\nexport A_KEY=plain\nB_KEY=\"quoted # not a comment\"\n"
                   "C_KEY=value # trailing comment\nALREADY=from_file\nnot a setting\n")
    monkeypatch.setenv("ALREADY", "from_shell")
    for key in ("A_KEY", "B_KEY", "C_KEY"):
        monkeypatch.delenv(key, raising=False)
    loaded = load_env(env)
    import os
    assert os.environ["A_KEY"] == "plain"
    assert os.environ["B_KEY"] == "quoted # not a comment"
    assert os.environ["C_KEY"] == "value"
    assert os.environ["ALREADY"] == "from_shell" and "ALREADY" not in loaded


class StubbornLLM(FakeLLM):
    """The revision keeps the unsupported claim, so finalize has to remove it."""

    def json(self, system, user):
        self.calls.append(user)
        if user.startswith("Split this answer"):
            return {"claims": [{"text": "Glucose restriction extends yeast lifespan.", "doc_ids": ["1"]},
                               {"text": "Caloric restriction extends mouse lifespan.", "doc_ids": ["2"]}]}
        return {"answer": "Glucose restriction extends yeast lifespan [1]. It also extends mouse lifespan [2]."}


def test_claims_unsupported_after_revision_are_removed_from_the_answer():
    llm = StubbornLLM()
    result = ScholarAgent(retrieve, FakeExtractor(), llm, FakeVerifier()).answer("Does it?")
    assert sum("Previous answer" in c for c in llm.calls) == 1          # exactly one revision
    assert [c["text"] for c in result["removed_claims"]] == ["Caloric restriction extends mouse lifespan."]
    assert "mouse" not in result["answer"].split("(")[0]                 # gone from the answer text
    assert result["answer"].startswith("Glucose restriction extends yeast lifespan. [1]")
    assert "1 unsupported claim removed" in result["answer"]


def test_empty_answer_is_retried_once():
    class FlakyLLM(FakeLLM):
        def json(self, system, user):
            if not user.startswith("Split") and not any(c == "flaked" for c in self.calls):
                self.calls.append("flaked")
                return {}                                                  # valid JSON, no answer
            return super().json(system, user)
    llm = FlakyLLM()
    result = ScholarAgent(retrieve, None, llm).answer("Does it?")
    assert result["answer"] and "flaked" in llm.calls


def test_graph_has_the_diagram_steps():
    agent = ScholarAgent(retrieve, None, FakeLLM())
    nodes = set(agent.graph.get_graph().nodes)
    assert {"retrieve", "extract", "generate", "verify", "revise", "finalize", "no_sources"} <= nodes


def _model_dir(tmp_path, pooling_cfg, st_cfg=None):
    (tmp_path / "1_Pooling").mkdir()
    (tmp_path / "modules.json").write_text(json.dumps([
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.base.modules.transformer.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.base.modules.pooling.Pooling"},
        {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.base.modules.normalize.Normalize"}]))
    (tmp_path / "1_Pooling" / "config.json").write_text(json.dumps(pooling_cfg))
    if st_cfg is not None:
        (tmp_path / "config_sentence_transformers.json").write_text(json.dumps(st_cfg))
    return tmp_path


def test_pooling_read_from_per_mode_flags(tmp_path):
    from pipeline.retriever import read_pooling
    d = _model_dir(tmp_path, {"word_embedding_dimension": 384, "pooling_mode_cls_token": False,
                              "pooling_mode_mean_tokens": True, "pooling_mode_max_tokens": False})
    assert read_pooling(d) == ["mean"]


def test_pooling_read_from_single_key(tmp_path):
    from pipeline.retriever import read_pooling
    assert read_pooling(_model_dir(tmp_path, {"pooling_mode": ["mean", "cls"]})) == ["cls", "mean"]


def test_default_prompt(tmp_path):
    from pipeline.retriever import default_prompt
    d = _model_dir(tmp_path, {"pooling_mode": "mean"},
                   {"prompts": {"query": "query: ", "document": ""}, "default_prompt_name": None})
    assert default_prompt(d) == ""
    (d / "config_sentence_transformers.json").write_text(json.dumps(
        {"prompts": {"query": "query: "}, "default_prompt_name": "query"}))
    assert default_prompt(d) == "query: "


def test_ndcg():
    from pipeline.retriever import ndcg_at_k
    assert ndcg_at_k(["a", "b"], {"a": 1}) == 1.0
    assert abs(ndcg_at_k(["x", "a"], {"a": 1}) - 1 / math.log2(3)) < 1e-9
    assert ndcg_at_k(["x"], {"a": 1}) == 0.0