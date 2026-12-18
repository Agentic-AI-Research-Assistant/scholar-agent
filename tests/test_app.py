"""Tests for the Streamlit app, with fake components (no models, API key or GPU)."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import pipeline.agent
from pipeline import config, system
from pipeline.agent import ScholarAgent
from tests.test_pipeline import FakeExtractor, FakeLLM, FakeVerifier, retrieve

APP = str(config.REPO_ROOT / "app.py")


@pytest.fixture(autouse=True)
def fake_system(monkeypatch):
    def build_system(retriever="auto", verify=True, model=None):
        agent = ScholarAgent(retrieve, FakeExtractor(), FakeLLM(), FakeVerifier())
        return agent, {"retriever": "trained retriever from weights/retrieval (pooling mean)",
                       "verifier": "on", "verifier_note": None, "model": "fake-model"}
    monkeypatch.setattr(pipeline.agent, "build_system", build_system)
    monkeypatch.setattr(config, "APP_PASSWORD", "")
    system.reset()
    st.cache_resource.clear()
    yield
    system.reset()
    st.cache_resource.clear()


def all_markdown(at):
    return "\n".join(m.value for m in at.markdown)


def submit(at, question):
    at.text_area(key="question_input").input(question)
    next(b for b in at.button if b.label == "Ask").click()
    return at.run()


def test_password_gate(monkeypatch):
    monkeypatch.setattr(config, "APP_PASSWORD", "s3cret")
    at = AppTest.from_file(APP).run()
    assert not at.text_area                                   # nothing usable before login
    at.text_input[0].input("wrong")
    next(b for b in at.button if b.label == "Open the app").click()
    at.run()
    assert "not correct" in at.error[0].value
    at.text_input[0].input("s3cret")
    next(b for b in at.button if b.label == "Open the app").click()
    at.run()
    assert at.text_area(key="question_input")


def test_question_gives_cited_verified_answer():
    at = submit(AppTest.from_file(APP).run(), "Does glucose restriction extend lifespan?")
    assert not at.exception
    md = all_markdown(at)
    assert 'class="sa-answer"' in md and 'class="sa-cite"' in md        # citations became markers
    assert "1 of 1</span> claims are supported" in md and "revised once" in md
    assert '<mark class="sa-ent material"' in md                          # entity highlighted
    assert [t.label for t in at.tabs] == ["Claims (1)", "Sources (2)"]


def test_example_button_asks_the_question():
    at = AppTest.from_file(APP).run()
    next(b for b in at.button if b.label.startswith("Does glucose")).click()
    at.run()
    assert 'class="sa-answer"' in all_markdown(at)


def test_session_question_limit(monkeypatch):
    monkeypatch.setattr(config, "QUESTIONS_PER_SESSION", 1)
    at = submit(AppTest.from_file(APP).run(), "First?")
    at = submit(at, "Second?")
    assert any("used its 1 questions" in e.value for e in at.error)


def test_user_text_is_escaped():
    at = submit(AppTest.from_file(APP).run(), "<script>alert(1)</script>")
    md = all_markdown(at)
    assert "<script>" not in md and "&lt;script&gt;" in md


def test_demo_countdown(monkeypatch):
    import time
    monkeypatch.setenv("DEMO_ENDS_AT", str(int(time.time()) + 9 * 60 + 30))
    at = AppTest.from_file(APP).run()
    assert any("stops in about 10 minutes" in i.value for i in at.sidebar.info)



def test_models_start_loading_before_login(monkeypatch):
    """The password screen starts loading, so logging in does not wait for it."""
    import threading
    release = threading.Event()
    real = pipeline.agent.build_system
    monkeypatch.setattr(pipeline.agent, "build_system", lambda **kw: (release.wait(5), real())[1])
    monkeypatch.setattr(config, "APP_PASSWORD", "s3cret")
    at = AppTest.from_file(APP).run()
    assert system.status() == "loading"
    assert any("loading in the background" in c.value for c in at.caption)
    release.set()
    system.get_system()
    assert system.status() == "ready"


def test_loading_happens_once_and_is_shared():
    calls = []
    real = pipeline.agent.build_system
    pipeline.agent.build_system = lambda **kw: (calls.append(1), real())[1]
    try:
        system.start_loading()
        first, second = system.get_system(), system.get_system()
        assert first is second and len(calls) == 1
    finally:
        pipeline.agent.build_system = real
