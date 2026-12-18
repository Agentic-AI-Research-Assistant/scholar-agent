"""
app.py

The Scholar Agent web app.

    streamlit run app.py

- Every model loads once, when the first visitor arrives, and is shared.
- Visitors must enter APP_PASSWORD (from .env) if it is set.
- Each visitor may ask QUESTIONS_PER_SESSION questions, and the app
  answers QUESTIONS_TOTAL in total until it restarts: every question
  uses the OpenAI key on the server, so this caps the cost.
- Questions run one at a time, so several visitors share the GPU safely.
"""

import hmac
import html
import json
import math
import os
import re
import threading
import time

import streamlit as st

from pipeline import config, system

st.set_page_config(page_title="Scholar Agent", page_icon="📑", layout="centered")

EXAMPLES = [
    "Does glucose restriction extend lifespan in yeast?",
    "Is the AIRE protein expressed in skin tumors?",
    "Does class switching affect the antibodies B cells produce?",
]

STEPS = {
    "retrieve": "Found the most relevant abstracts",
    "no_sources": "Found no relevant abstracts",
    "extract": "Tagged the scientific terms in each abstract",
    "generate": "Wrote an answer that cites the abstracts",
    "verify": "Checked each claim against the abstract it cites",
    "revise": "Rewrote the claims the abstracts did not support",
    "finalize": "Finished",
}

ENTITY_TYPES = {  # type -> (label, css class)
    "Task": ("Task", "task"), "Method": ("Method", "method"), "Metric": ("Metric", "metric"),
    "Material": ("Material", "material"), "OtherScientificTerm": ("Other scientific term", "ost"),
    "Generic": ("Generic", "generic"),
}

SERIF = 'Charter, "Iowan Old Style", "Palatino Linotype", Georgia, serif'

# Colors for the app's own HTML, one set per theme. The Streamlit parts
# (background, sidebar, buttons) come from .streamlit/config.toml.
PALETTES = {
    "light": {
        "ink": "#1C2431", "muted": "#4A5568", "faint": "#6B7480", "primary": "#2B5B84", "on-primary": "#FFFFFF",
        "cite-bg": "rgba(43, 91, 132, .12)", "card": "#FFFFFF",
        "ok": "#2E7356", "no": "#A63D2B", "na": "#9AA3AE",
        "task": "#D3E4FF", "task-line": "#3D74D9", "method": "#CDEED6", "method-line": "#2E8B4F",
        "metric": "#FFD6D3", "metric-line": "#C73A32", "material": "#E8DCFF", "material-line": "#7A4FD0",
        "ost": "#FFE9B0", "ost-line": "#A87A06", "generic": "#E3E6EA", "generic-line": "#6B7280",
    },
    # A night reading room: blue slate rather than black, lifted ink blue,
    # and translucent highlighter marks so the light text stays readable
    "dark": {
        "ink": "#DCE3EA", "muted": "#9EAAB7", "faint": "#8B97A5", "primary": "#8DBAE2", "on-primary": "#141A22",
        "cite-bg": "rgba(141, 186, 226, .18)", "card": "#1B232E",
        "ok": "#72CC9F", "no": "#F0937F", "na": "#7E8A98",
        "task": "rgba(110, 160, 240, .22)", "task-line": "#7FA8F0",
        "method": "rgba(90, 190, 130, .22)", "method-line": "#6CC99B",
        "metric": "rgba(238, 120, 105, .22)", "metric-line": "#F0937F",
        "material": "rgba(170, 135, 245, .22)", "material-line": "#B79CF5",
        "ost": "rgba(235, 190, 80, .22)", "ost-line": "#E3BF5E",
        "generic": "rgba(160, 172, 188, .22)", "generic-line": "#A3AEBB",
    },
}


def palette_css(name):
    return "; ".join(f"--sa-{key}: {value}" for key, value in PALETTES[name].items())


def theme_css():
    """
    Theme variables: light by default, dark when the system prefers it, and
    whichever theme Streamlit reports for this session (covers a visitor who
    picks a theme in the app's settings rather than in their system).
    """
    css = f":root {{ {palette_css('light')} }}\n"
    css += f"@media (prefers-color-scheme: dark) {{ :root {{ {palette_css('dark')} }} }}\n"
    try:
        current = st.context.theme.type
    except Exception:
        current = None
    if current in PALETTES:
        css += f".stApp {{ {palette_css(current)} }}\n"
    return css


CSS = f"""
.sa-title {{ font-family: {SERIF}; font-size: 2.5rem; font-weight: 600; letter-spacing: -0.01em;
  color: var(--sa-ink); margin: 0 0 .3rem; line-height: 1.15; }}
.sa-lede {{ color: var(--sa-muted); max-width: 62ch; font-size: 1.02rem; line-height: 1.55; margin: 0 0 1.4rem; }}
.sa-question {{ font-family: {SERIF}; font-size: 1.3rem; font-style: italic; color: var(--sa-muted);
  margin: 1.6rem 0 .7rem; max-width: 62ch; }}
.sa-answer {{ font-family: {SERIF}; font-size: 1.2rem; line-height: 1.75; color: var(--sa-ink);
  max-width: 66ch; padding: .1rem 0 .1rem 1.1rem; border-left: 3px solid var(--sa-primary); }}
.sa-cite {{ display: inline-block; font-family: system-ui, sans-serif; font-size: .7rem; font-weight: 650;
  color: var(--sa-primary); background: var(--sa-cite-bg); border-radius: 3px; padding: 0 .38em;
  margin-left: .12em; vertical-align: super; line-height: 1.45; cursor: help; }}
.sa-summary {{ color: var(--sa-muted); font-size: .95rem; margin: .9rem 0 1.1rem; }}
.sa-summary .sa-good {{ color: var(--sa-ok); font-weight: 600; }}
.sa-summary .sa-bad {{ color: var(--sa-no); font-weight: 600; }}
.sa-claim {{ font-family: {SERIF}; font-size: 1.04rem; line-height: 1.55; color: var(--sa-ink);
  background: var(--sa-card); padding: .55rem .85rem .6rem; border-left: 4px solid var(--sa-na);
  margin: .5rem 0 .2rem; }}
.sa-claim.ok {{ border-left-color: var(--sa-ok); }}
.sa-claim.no {{ border-left-color: var(--sa-no); }}
.sa-verdict {{ display: block; font-family: system-ui, sans-serif; font-size: .8rem; font-weight: 650;
  color: var(--sa-faint); margin-bottom: .1rem; }}
.sa-claim.ok .sa-verdict {{ color: var(--sa-ok); }}
.sa-claim.no .sa-verdict {{ color: var(--sa-no); }}
.sa-source-title {{ font-family: {SERIF}; font-size: 1.12rem; font-weight: 600; color: var(--sa-ink);
  margin: 1.2rem 0 .1rem; line-height: 1.35; }}
.sa-source-meta {{ color: var(--sa-faint); font-size: .85rem; margin-bottom: .45rem; }}
.sa-abstract {{ font-family: {SERIF}; font-size: 1.02rem; line-height: 1.85; color: var(--sa-ink); max-width: 70ch; }}
mark.sa-ent {{ color: inherit; padding: .04em .12em; border-radius: 2px; border-bottom: 2px solid; }}
mark.task {{ background: var(--sa-task); border-color: var(--sa-task-line); }}
mark.method {{ background: var(--sa-method); border-color: var(--sa-method-line); }}
mark.metric {{ background: var(--sa-metric); border-color: var(--sa-metric-line); }}
mark.material {{ background: var(--sa-material); border-color: var(--sa-material-line); }}
mark.ost {{ background: var(--sa-ost); border-color: var(--sa-ost-line); }}
mark.generic {{ background: var(--sa-generic); border-color: var(--sa-generic-line); }}
.sa-legend {{ font-size: .85rem; color: var(--sa-muted); line-height: 2.1; }}
.sa-legend mark {{ margin-right: .55rem; }}
/* Streamlit keeps white text on primary buttons; on the light dark-mode blue it needs dark text */
button[kind^="primary"], button[kind^="primary"] p {{ color: var(--sa-on-primary) !important; }}
"""

esc = html.escape


# ---------------------------------------------------------------------------
# Shared state: models, question counter and GPU lock, one per app process
# ---------------------------------------------------------------------------

def load_system():
    """The loaded models; they start loading when the server starts (pipeline/serve.py)."""
    if system.status() != "ready":
        with st.spinner("Loading the models. This happens once, when the app starts."):
            return system.get_system()
    return system.get_system()


@st.cache_resource
def shared():
    return {"run_lock": threading.Lock(), "count_lock": threading.Lock(), "answered": 0}


# ---------------------------------------------------------------------------
# Rendering helpers (HTML is built from escaped text only)
# ---------------------------------------------------------------------------

def cite_chips(doc_ids, numbers, titles):
    return "".join(f'<span class="sa-cite" title="{esc(titles.get(d, ""), quote=True)}">{numbers[d]}</span>'
                   for d in doc_ids if d in numbers)


def answer_html(answer, numbers, titles):
    """The answer with each [doc_id] replaced by its numbered citation marker."""
    def replace(match):
        doc_id = match.group(1).strip()
        return cite_chips([doc_id], numbers, titles) if doc_id in numbers else match.group(0)
    # The leading \s* lets the marker sit directly against the word it follows
    return re.sub(r"\s*\[([^\[\]]+)\]", replace, esc(answer))


def highlight(text, entities):
    """The abstract with each extracted entity marked by its type."""
    parts, pos = [], 0
    for e in sorted(entities, key=lambda e: e["start"]):
        if e["start"] < pos or e["entity_type"] not in ENTITY_TYPES:
            continue
        label, cls = ENTITY_TYPES[e["entity_type"]]
        parts.append(esc(text[pos:e["start"]]))
        parts.append(f'<mark class="sa-ent {cls}" title="{label}">{esc(text[e["start"]:e["end"]])}</mark>')
        pos = e["end"]
    parts.append(esc(text[pos:]))
    return "".join(parts)


def summary_html(result, verified):
    claims, removed = result["claims"], result["removed_claims"]
    if not claims and not removed:
        return "The answer contains no claims that could be checked."
    if not verified:
        return "The claims were not checked, because verification is switched off."
    good = sum(1 for c in claims if c["supported"])
    text = (f'<span class="sa-good">{good} of {len(claims)}</span> claims are supported '
            f'by the abstracts they cite.')
    if result["revised"]:
        text += " The answer was revised once."
    if removed:
        text += (f' <span class="sa-bad">{len(removed)} unsupported claim{"s" if len(removed) > 1 else ""}'
                 f'</span> {"were" if len(removed) > 1 else "was"} removed.')
    return text


def render_result(result, verified):
    sources = result["sources"]
    numbers = {s["doc_id"]: i + 1 for i, s in enumerate(sources)}
    titles = {s["doc_id"]: s.get("title", "") for s in sources}

    st.markdown(f'<div class="sa-question">{esc(result["question"])}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sa-answer">{answer_html(result["answer"], numbers, titles)}</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="sa-summary">{summary_html(result, verified)}</div>', unsafe_allow_html=True)

    claims_tab, sources_tab = st.tabs([f"Claims ({len(result['claims'])})", f"Sources ({len(sources)})"])

    with claims_tab:
        if verified:
            st.caption("Verdicts come from a small trained classifier and can be wrong. "
                       "Open a claim to read the evidence yourself.")
        for c in result["claims"]:
            state, verdict = {True: ("ok", "Supported"), False: ("no", "Not supported"),
                              None: ("na", "Not checked")}[c["supported"]]
            st.markdown(f'<div class="sa-claim {state}"><span class="sa-verdict">{verdict}</span>'
                        f'{esc(c["text"])}{cite_chips(c["doc_ids"], numbers, titles)}</div>',
                        unsafe_allow_html=True)
            if c["verification"]:
                with st.expander("Evidence"):
                    for v in c["verification"]:
                        label = "supports" if v["label"] == "SUPPORT" else "contradicts"
                        st.markdown(f"**[{numbers.get(v['doc_id'], '?')}] {titles.get(v['doc_id'], '')}** "
                                    f"{label} this claim (confidence {v['score']:.2f}).")
                        if v.get("evidence_text"):
                            st.markdown(f"> {v['evidence_text']}")
        for c in result["removed_claims"]:
            st.markdown(f'<div class="sa-claim no"><span class="sa-verdict">Removed: not supported '
                        f'after revision</span>{esc(c["text"])}</div>', unsafe_allow_html=True)

    with sources_tab:
        legend = "".join(f'<mark class="sa-ent {cls}">{label}</mark>' for label, cls in ENTITY_TYPES.values())
        st.markdown(f'<div class="sa-legend">Highlighted terms: {legend}</div>', unsafe_allow_html=True)
        for s in sources:
            ents = [e for e in result["entities"] if e["doc_id"] == s["doc_id"]]
            st.markdown(f'<div class="sa-source-title">[{numbers[s["doc_id"]]}] {esc(s.get("title", ""))}</div>'
                        f'<div class="sa-source-meta">SciFact ID {esc(s["doc_id"])}, similarity '
                        f'{s.get("score", 0):.2f}, {len(ents)} terms tagged</div>'
                        f'<div class="sa-abstract">{highlight(s.get("text", ""), ents)}</div>',
                        unsafe_allow_html=True)

    st.download_button("Download the full result (JSON)", json.dumps(result, indent=2, ensure_ascii=False),
                       file_name="scholar-agent-result.json", mime="application/json")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def require_password():
    if not config.APP_PASSWORD or st.session_state.get("authenticated"):
        return
    st.markdown('<div class="sa-title">Scholar Agent</div>', unsafe_allow_html=True)
    system.start_loading()  # if the server was started without pipeline/serve.py
    if system.status() == "loading":
        st.caption("The models are loading in the background. You can log in meanwhile.")
    with st.form("login"):
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Open the app", type="primary"):
            if hmac.compare_digest(password.encode(), config.APP_PASSWORD.encode()):
                st.session_state.authenticated = True
                st.rerun()
            st.error("That password is not correct.")
    st.stop()


def use_example(question):
    st.session_state.question_input = question
    st.session_state.ask_now = True


def sidebar(info):
    with st.sidebar:
        st.markdown("**How it works**")
        st.markdown("1. Finds the most relevant abstracts\n2. Tags scientific terms in them\n"
                    "3. Writes an answer that cites them\n4. Checks each claim against its source\n"
                    "5. Rewrites unsupported claims once")
        st.slider("Abstracts to use", 3, 10, config.TOP_K, key="k")

        st.markdown("**Try a question**")
        for q in EXAMPLES:
            st.button(q, on_click=use_example, args=(q,), width="stretch")

        st.markdown("**System**")
        trained = info["retriever"].startswith("trained")
        st.caption(f"Retrieval: {'trained retriever' if trained else 'keyword search (stand-in)'}  \n"
                   f"Entities: 5-model BERT ensemble  \n"
                   f"Answers: {info['model']}  \n"
                   f"Verification: {'on' if info['verifier'] else 'off (' + info['verifier_note'] + ')'}")
        left = config.QUESTIONS_PER_SESSION - st.session_state.get("asked", 0)
        st.caption(f"Questions left in this session: {max(left, 0)}")
        ends_at = os.environ.get("DEMO_ENDS_AT")  # set by docker/entrypoint.sh in demo mode
        if ends_at and ends_at.isdigit():
            minutes = max(math.ceil((int(ends_at) - time.time()) / 60), 0)
            st.info(f"This demo stops in about {minutes} minute{'s' if minutes != 1 else ''}.")
        if not config.APP_PASSWORD:
            st.warning("No password is set. Anyone with the link can use this app and your OpenAI key. "
                       "Set APP_PASSWORD in .env before sharing it.")


def ask(question, agent, info):
    state = shared()
    if st.session_state.get("asked", 0) >= config.QUESTIONS_PER_SESSION:
        st.error(f"This session has used its {config.QUESTIONS_PER_SESSION} questions. "
                 "Reload the page to start a new session.")
        return
    with state["count_lock"]:
        if state["answered"] >= config.QUESTIONS_TOTAL:
            st.error("The app has reached its question limit for this run. "
                     "Ask the person who shared it to restart it.")
            return
        state["answered"] += 1
    st.session_state.asked = st.session_state.get("asked", 0) + 1

    with st.status("Working on your question", expanded=True) as status:
        if not state["run_lock"].acquire(blocking=False):
            st.write("Another question is being answered. Yours starts right after it.")
            state["run_lock"].acquire()
        try:
            result = agent.run(question, k=st.session_state.get("k"),
                               on_step=lambda step, _: st.write(f"✓ {STEPS.get(step, step)}"))
        except Exception as err:  # shown to the visitor; the run is not counted
            with state["count_lock"]:
                state["answered"] -= 1
            st.session_state.asked -= 1
            status.update(label="The question could not be answered", state="error", expanded=True)
            st.error(f"{type(err).__name__}: {err}")
            return
        finally:
            state["run_lock"].release()
        status.update(label="Done", state="complete", expanded=False)
    st.session_state.result = result


def main():
    st.markdown(f"<style>{theme_css()}{CSS}</style>", unsafe_allow_html=True)
    require_password()

    try:
        agent, info = load_system()
    except Exception as err:
        st.error(f"The models could not be loaded: {err}\n\n"
                 "Run `python -m scripts.setup --check` in the project folder to see what is missing.")
        st.stop()
    st.markdown('<div class="sa-title">Scholar Agent</div>', unsafe_allow_html=True)
    st.markdown('<p class="sa-lede">Ask a question about biomedical research. The answer draws only '
                'on 5,183 abstracts from the SciFact collection, and each of its claims is checked '
                'against the abstract it cites.</p>', unsafe_allow_html=True)

    with st.form("ask"):
        st.text_area("Your question", key="question_input", height=90,
                     placeholder="For example: Does glucose restriction extend lifespan in yeast?")
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted or st.session_state.pop("ask_now", False):
        question = st.session_state.get("question_input", "").strip()
        if question:
            ask(question, agent, info)
        else:
            st.warning("Type a question first.")

    sidebar(info)  # after the question, so 'questions left' is current
    if "result" in st.session_state:
        render_result(st.session_state.result, verified=info["verifier"] is not None)


main()
