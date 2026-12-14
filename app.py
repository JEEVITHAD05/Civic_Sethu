"""Civic Sethu Streamlit interface for connected civic evidence packages."""

import base64
import html
import inspect
import logging
import re
from pathlib import Path
from time import perf_counter

import streamlit as st

_LOGGER = logging.getLogger(__name__)

from civic_saathi.checklist import (
    checked_count,
    checklist_state_key,
    checklist_widget_key,
    get_checklist_state,
    reset_checklist,
)
from civic_saathi.contacts import verified_contacts
from civic_saathi.citation_display import (
    citation_excerpt,
    scoped_section_passage,
    section_for_excerpt,
    section_title_for_passage,
    select_primary_citations,
)
from civic_saathi.demo_service import answer_demo1_question
from civic_saathi.demo_retriever import DemoRetriever
from civic_saathi.procedures import verified_procedures

# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------
LOGO_PATH = Path(__file__).resolve().parent / "civic_saathi" / "civic_sethu_logo.svg"
_LOGO_DATA_URI = (
    "data:image/svg+xml;base64,"
    + base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
)

st.set_page_config(
    page_title="Civic Sethu",
    page_icon=str(LOGO_PATH),
    layout="wide",
    initial_sidebar_state="collapsed",
)

LANGUAGES = ["Auto-detect", "English", "ಕನ್ನಡ (Kannada)", "Kanglish"]
DOMAINS = {
    "property_land": ("Property & Land Revenue", "Available"),
    "municipal": ("Urban Civic & Municipal Governance", "Coming soon"),
    "transport": ("State Transport & RTO Rules", "Coming soon"),
}

# Sample questions are just QUESTIONS (not legal claims), so they are safe here.
SAMPLES_BY_LANGUAGE = {
    "English": [
        "What information is recorded in an RTC?",
        "What should I do if the landowner's name has not been updated after inheritance?",
        "How can I correct incorrect details in my RTC?",
    ],
    "ಕನ್ನಡ (Kannada)": [
        "RTCಯಲ್ಲಿ ಯಾವ ಮಾಹಿತಿಗಳು ದಾಖಲಾಗಿರುತ್ತವೆ?",
        "ಭೂಮಾಲೀಕರ ಮರಣದ ನಂತರ ವಾರಸುದಾರರ ಹೆಸರು RTCಯಲ್ಲಿ ನವೀಕರಿಸದಿದ್ದರೆ ಏನು ಮಾಡಬೇಕು?",
        "RTCಯಲ್ಲಿ ತಪ್ಪಾದ ವಿವರಗಳಿದ್ದರೆ ಅವುಗಳನ್ನು ಹೇಗೆ ಸರಿಪಡಿಸಬಹುದು?",
    ],
    "Kanglish": [
        "RTC alli yaava information record agirutte?",
        "Land owner death aadmele heirs hesaru RTC alli update aagillandre en madbeku?",
        "RTC alli wrong details iddre adanna hege correct madodu?",
    ],
}
SAMPLES = {
    "property_land": SAMPLES_BY_LANGUAGE["English"],
    "municipal": [],
    "transport": [],
}


def sample_questions_for(domain_key: str, selected_language: str) -> list[str]:
    if domain_key != "property_land":
        return []
    return list(SAMPLES_BY_LANGUAGE.get(selected_language, SAMPLES_BY_LANGUAGE["English"]))

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
_CSS = """
<style>
:root {
  color-scheme: light;
  --bg:#FFFFFF; --surface:#F3F6F4; --ink:#172B24; --muted:#42564F;
  --brand:#7A1F2B; --accent:#8A5A00; --line:#D5DFDA; --warning:#FFF5D9;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background:var(--bg) !important; color:var(--ink) !important;
}
html, body, [class*="css"], .stApp, input, textarea, button, select {
  font-family:system-ui, -apple-system, "Segoe UI", "Nirmala UI", Tunga, sans-serif !important;
}
.block-container { max-width:1120px; padding-left:2rem; padding-right:2rem; margin:0 auto; }
header[data-testid="stHeader"] { background:var(--bg) !important; }
h1, h2, h3, h4, h5, h6, p, li, label, .stMarkdown, .stText,
[data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"] {
  color:var(--ink) !important;
}
small, [data-testid="stCaptionContainer"] { color:var(--muted) !important; }
a, .src a { color:#0B5D48 !important; }
.hero { text-align:center; margin:0 0 1rem; }
.hero .logo { width:68px; height:54px; object-fit:contain; }
.hero h1 { color:var(--brand) !important; margin:.2rem 0 0; font-size:clamp(2rem, 5vw, 3rem); }
.hero .tag { color:var(--muted) !important; font-size:1rem; margin:.2rem 0 0; }
.disclaimer, .domain-notice {
  color:#342800 !important; background:var(--warning); border:1px solid #C69B27;
  border-left:5px solid var(--accent); border-radius:10px; padding:.85rem 1.1rem;
  font-size:.94rem; line-height:1.55; margin:.9rem 0 1.25rem;
}
.card { background:#FFFFFF; color:var(--ink); border:1px solid var(--line);
  border-radius:12px; padding:1.15rem 1.35rem; margin:.8rem 0; }
.card h4 { color:var(--brand) !important; margin:0 0 .45rem; }
.simple { color:var(--ink) !important; font-size:1.07rem; line-height:1.78; overflow-wrap:anywhere; }
.letter-doc {
  background:#FFFFFF; color:var(--ink) !important; border:1px solid #C8D3CD;
  border-top:4px solid var(--brand); border-radius:8px; padding:1.35rem 1.6rem;
  margin:.6rem 0 .85rem; font-family:Georgia, "Times New Roman", "Nirmala UI", Tunga, serif !important;
  font-size:1.03rem; line-height:1.78; box-shadow:0 2px 10px rgba(23,43,36,0.06);
  white-space:pre-wrap; overflow-wrap:anywhere;
}
.provision-meta, .trace { color:var(--muted) !important; font-size:.92rem; overflow-wrap:anywhere; }
.passage { color:#172B24 !important; background:#F3F6F4; border-left:4px solid var(--accent);
  padding:.85rem 1rem; line-height:1.7; font-size:1rem; overflow-wrap:anywhere; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
[data-testid="stChatInput"] textarea, [data-testid="stChatInput"] input {
  color:var(--ink) !important; background:#FFFFFF !important;
  border-color:#667A72 !important; caret-color:var(--brand) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stTextInput"] input::placeholder,
[data-testid="stChatInput"] textarea::placeholder { color:var(--muted) !important; }
[data-testid="stChatMessage"] { background:var(--surface) !important; color:var(--ink) !important;
  border-radius:12px; padding:.85rem 1.05rem; margin-bottom:.75rem; }
[data-testid="stChatMessage"] * { color:var(--ink) !important; }
[data-testid="stExpander"] { background:#FFFFFF !important; color:var(--ink) !important;
  border:1px solid var(--line) !important; border-radius:10px; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {
  color:var(--ink) !important;
}
[data-testid="stExpander"] div[data-testid="stMarkdownContainer"] {
  color:var(--ink) !important;
}
[data-testid="stAlert"] * { color:var(--ink) !important; }
[data-baseweb="popover"], [data-baseweb="popover"] *, [role="option"], [role="listbox"] {
  color:var(--ink) !important; background:#FFFFFF !important;
}
div.stButton > button, [data-testid="stFormSubmitButton"] button {
  background:#FFFFFF !important; color:var(--brand) !important;
  border:1px solid var(--brand) !important; border-radius:8px;
  white-space:normal; height:auto; min-height:2.5rem;
}
div.stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover {
  background:#F8EBED !important; color:#56141D !important; border-color:#56141D !important;
}
[data-testid="stAlert"] { color:var(--ink) !important; }
[data-testid="stCode"], [data-testid="stCode"] pre, [data-testid="stCode"] code {
  background:#F3F6F4 !important; color:var(--ink) !important;
  white-space:pre-wrap !important; border-radius:10px;
}
.stMarkdown, .stText, .stCaption, .passage, .card, .disclaimer, .domain-notice {
  overflow-wrap:anywhere;
}
img, svg { max-width:100%; }
@media (max-width:640px) {
  .block-container { padding-left:.8rem; padding-right:.8rem; }
  .hero .logo { width:56px; height:46px; }
  .hero .tag { font-size:.93rem; }
  .disclaimer, .domain-notice { font-size:.86rem; padding:.7rem .8rem; }
  .card { padding:.85rem .9rem; }
  .simple { font-size:1rem; }
  [data-testid="stChatMessage"] { padding:.35rem; }
}
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Language and answer-service adapters
# --------------------------------------------------------------------------
KANNADA_RANGE = re.compile(r"[\u0C80-\u0CFF]")  # Unicode block for Kannada script
_KANGLISH_MARKER_RE = re.compile(
    r"\b(yaava|yava|yenu|enu|hege|hegidira|madbeku|maadbeku|maadabeku|madodu|maadodu|"
    r"maadi|madi|madsi|maadsi|agirutte|aagirutte|aagiruttade|agutte|aagutte|aagtide|"
    r"agtide|aagilla|aagillandre|iddre|idre|andre|aadre|aadmele|hesaru|bhoomi|bhumi|"
    r"vaarasudarara|vaarasudaarara|varasudarike|kandaya|nimma|nanna|nange|nanage|nimge|"
    r"avara|kelabahudu|kelabeku|kelbeku|beku|beda|illa|allava|adanna|idanna|adhu|"
    r"alli|elli|yelli|yaru|yaaru|yaake|yake|yavaga|yaavaga|hathira|olage|munde|"
    r"bagge|tappu|thappu|vivara|mahiti|prakaara|prakaar|mattu|athava|athva|kodi|"
    r"kodu|heli|helu|hogi|banni|baredu|bardu|patra|arji|kagada|gottilla|gottide|"
    r"sigutte|barutte|irbeku|irabeku|kattabeku|sari\s+mad\w*|sariyagi)\b|"
    r"\ben\s+(?:mad\w*|maad\w*|ide|idu|aag\w*)\b",
    re.IGNORECASE,
)


def detect_language(text: str, selected: str) -> tuple[str, str]:
    """Detect the actual language of each user message independently of stale dropdown choices."""
    if KANNADA_RANGE.search(text):
        return "Kannada", "script detected"
    if _KANGLISH_MARKER_RE.search(text):
        reason = "auto-detected" if selected == "Auto-detect" else "detected in input"
        return "Kanglish", reason
    if selected == "English":
        return "English", "user-selected"
    if selected == "Auto-detect":
        return "English (assumed)", "unverified - could be Kanglish"
    return "English", "input language detected"


def run_pipeline(
    query: str,
    selected_lang: str,
    timings: dict | None = None,
    retrieval_mode: str | None = None,
) -> list[dict]:
    lang, sure = detect_language(query, selected_lang)
    if retrieval_mode == "hybrid_rrf":
        mode_label = "BM25 + BGE-M3 RRF retrieval"
    elif retrieval_mode == "bm25_fallback":
        mode_label = "BM25 retrieval (fallback)"
    else:
        mode_label = "BM25 retrieval"
    retrieval_detail = f"{mode_label} over the connected Demo 1 evidence set"
    answer_detail = (
        "Language normalization may use the language service before retrieval; answer generation "
        "runs only when supporting evidence is found"
    )
    if isinstance(timings, dict):
        retrieval_seconds = timings.get("retrieval_seconds")
        if isinstance(retrieval_seconds, (int, float)):
            retrieval_detail = f"{mode_label}: {retrieval_seconds * 1000:.1f} ms"
        llm_seconds = timings.get("llm_seconds")
        if isinstance(llm_seconds, (int, float)):
            answer_detail = f"Language service elapsed time: {llm_seconds:.2f} s"
        index_seconds = timings.get("index_initial_load_seconds")
        if isinstance(index_seconds, (int, float)):
            retrieval_detail += (
                f"; initial verified index load: {index_seconds * 1000:.1f} ms "
                "(cached for later questions)"
            )
    return [
        {"step": "Language", "detail": f"{lang} ({sure})", "real": True},
        {"step": "Retrieval", "detail": retrieval_detail, "real": True},
        {
            "step": "Answer generation",
            "detail": answer_detail,
            "real": True,
        },
    ]


def answer_question(
    query: str,
    domain_key: str,
    selected_lang: str,
    *,
    conversation_history: list[dict] | None = None,
) -> dict:
    if domain_key not in DOMAIN_HANDLERS:
        return {
            "status": "unsupported_scope",
            "answer": None,
            "retrieved_evidence": [],
            "citations": [],
            "limitations": [
                f"Evidence sources for {DOMAINS.get(domain_key, ('this topic', 'Coming soon'))[0]} "
                "are not yet connected."
            ],
        }

    language, _ = detect_language(query, selected_lang)
    if language.startswith("English"):
        language = "English"
    try:
        handler = DOMAIN_HANDLERS[domain_key]
        if (
            conversation_history
            and "conversation_history" in inspect.signature(handler).parameters
        ):
            return handler(query, language, conversation_history=conversation_history)
        return handler(query, language)
    except Exception as exc:
        # Keep unexpected retrieval/pipeline failures from crashing the Streamlit run.
        # Log only the exception type; never log the API key, prompt, or legal evidence.
        _LOGGER.error("Question pipeline failed: exception_type=%s", type(exc).__name__)
        message = "Civic Sethu could not complete this request. Please try again later."
        return {
            "status": "answer_unavailable",
            "answer": None,
            "retrieved_evidence": [],
            "citations": [],
            "limitations": [message],
            "error": message,
            "timings": {},
        }


@st.cache_resource(max_entries=1)
def _load_demo1_retriever() -> tuple[DemoRetriever, float]:
    """Load and time the shared, read-only Demo 1 index once per process."""
    started = perf_counter()
    retriever = DemoRetriever.from_demo1()
    return retriever, perf_counter() - started


def _answer_property_land(
    query: str,
    language: str,
    *,
    conversation_history: list[dict] | None = None,
) -> dict:
    retriever, initial_load_seconds = _load_demo1_retriever()
    kwargs: dict[str, object] = {"retriever": retriever}
    if (
        conversation_history
        and "conversation_history" in inspect.signature(answer_demo1_question).parameters
    ):
        kwargs["conversation_history"] = conversation_history
    result = answer_demo1_question(
        query,
        language,
        **kwargs,
    )
    timings = result.get("timings")
    if isinstance(timings, dict):
        timings["index_initial_load_seconds"] = initial_load_seconds
    return result


DOMAIN_HANDLERS = {
    "property_land": _answer_property_land,
}


def _reset_visible_checklist(procedure: dict) -> None:
    reset_checklist(st.session_state, procedure)


def render_checklist(procedure: dict) -> None:
    procedure_id = str(procedure["id"])
    state = get_checklist_state(st.session_state, procedure)
    steps = procedure.get("steps", [])
    for step in steps:
        step_id = str(step["id"])
        widget_key = checklist_widget_key(procedure_id, step_id)
        if widget_key not in st.session_state:
            st.session_state[widget_key] = state.get(step_id, False)
        state[step_id] = st.checkbox(step["text"], key=widget_key)

    st.session_state[checklist_state_key(procedure_id)] = state
    st.markdown(f"{checked_count(state)} of {len(steps)} steps completed")
    st.button(
        "Reset checklist",
        key=f"reset_{procedure_id}",
        on_click=_reset_visible_checklist,
        args=(procedure,),
    )


def render_procedures(procedures: list[dict]) -> None:
    available = verified_procedures(procedures)
    if not available:
        st.info("Verified procedures are not available yet.")
        return
    for procedure in available:
        st.markdown(f"#### {html.escape(procedure['name'])}")
        render_checklist(procedure)


def render_contacts(contacts: list[dict]) -> None:
    available = verified_contacts(contacts)
    if not available:
        st.info("Verified contacts are not available yet.")
        return
    for contact in available:
        st.markdown(
            f"**{html.escape(contact['office'])}** — "
            f"{html.escape(contact['contact'])} "
            f"({html.escape(contact['jurisdiction'])})"
        )


def _is_verification_limitation(limitation: str) -> bool:
    lowered = limitation.casefold()
    return any(
        marker in lowered
        for marker in (
            "source verification status",
            "current legal status",
            "currentness has not been verified",
            "not been confirmed against current amendments",
        )
    )


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending" not in st.session_state:
    st.session_state.pending = None

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Civic Sethu")
    st.caption("Property & Land Revenue demonstration")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
dev_mode = False

# --------------------------------------------------------------------------
# Hero + disclaimer
# --------------------------------------------------------------------------
st.markdown(
    f'<div class="hero"><img class="logo" src="{_LOGO_DATA_URI}" '
    'alt="Civic Sethu bridge logo">'
    "<h1>Civic Sethu</h1>"
    '<div class="tag">A bridge to understanding Karnataka civic rules</div></div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="disclaimer"><b>Information only, not legal advice.</b> '
    "Civic Sethu uses a limited evidence set. Extracted legal sources have not all been verified against current "
    "amendments, so an answer must not be treated as confirmation of current law. This tool cannot access "
    "personal land records, perform government transactions, or settle disputes. For legal decisions, "
    "please consult a qualified advocate or the concerned office.</div>",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Language + domain selectors
# --------------------------------------------------------------------------
c1, c2 = st.columns(2)
with c1:
    selected_lang = st.selectbox("Your language", LANGUAGES)
with c2:
    domain_key = st.selectbox(
        "Topic",
        list(DOMAINS.keys()),
        format_func=lambda key: f"{DOMAINS[key][0]} — {DOMAINS[key][1]}",
    )
domain_available = domain_key in DOMAIN_HANDLERS
if not domain_available:
    domain_title = DOMAINS[domain_key][0]
    st.markdown(
        f'<div class="domain-notice"><b>{html.escape(domain_title)} — Coming soon.</b> '
        "Evidence sources for this topic are not yet connected. Questions are disabled "
        "until a verified evidence package is available.</div>",
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------
# Sample questions (collapsed once a chat has started)
# --------------------------------------------------------------------------
def render_samples(current_domain: str, current_lang: str):
    questions = sample_questions_for(current_domain, current_lang)
    if not questions:
        return
    st.markdown('<div class="label">Try asking</div>', unsafe_allow_html=True)
    lang_slug = re.sub(r"[^a-z0-9]+", "_", current_lang.casefold()).strip("_") or "default"
    for i, q in enumerate(questions):
        if st.button(q, key=f"sample_{current_domain}_{lang_slug}_{i}"):
            st.session_state.pending = q
            st.rerun()


if st.session_state.messages:
    with st.expander("Sample questions"):
        render_samples(domain_key, selected_lang)
else:
    render_samples(domain_key, selected_lang)

def _display_act_title(raw_title: str) -> str:
    cleaned = raw_title.strip()
    if not cleaned:
        return "Source"
    if cleaned.isupper():
        without_leading_the = re.sub(r"^THE\s+", "", cleaned)
        words = without_leading_the.lower().split()
        small_words = {"of", "and", "in", "for", "to", "the", "on"}
        formatted = [
            word if (idx > 0 and word in small_words) else word.capitalize()
            for idx, word in enumerate(words)
        ]
        return " ".join(formatted)
    return cleaned


def _format_card_html(text: str) -> str:
    """Escape text safely for HTML cards while preserving headings and line breaks."""
    escaped = html.escape(text.strip())
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    return escaped.replace("\n", "<br>")


# --------------------------------------------------------------------------
# Rendering one assistant answer
# --------------------------------------------------------------------------
def render_answer(
    msg: dict,
    *,
    msg_index: int = 0,
    show_diagnostics: bool = False,
):
    data = msg["data"]

    if show_diagnostics:
        with st.expander("How your question was processed", key=f"trace-{msg_index}"):
            for t in msg.get("trace", []):
                st.markdown(
                    f'<div class="trace"><b>{html.escape(t["step"])}</b>: '
                    f'{html.escape(t["detail"])}</div>',
                    unsafe_allow_html=True,
                )

    if data["status"] == "unsupported_scope":
        st.info("Evidence for this topic is not connected. No answer was generated.")
        return

    if data["status"] == "answer_unavailable":
        st.error(
            data.get(
                "error",
                "The answer service is temporarily unavailable. Please try again later.",
            )
        )
        return

    answer = data.get("answer")
    if data["status"] == "insufficient_evidence":
        direct_msg = answer.get("direct_answer", "").strip() if isinstance(answer, dict) else ""
        if not direct_msg:
            limitations = data.get("limitations", [])
            direct_msg = next(
                (
                    item.strip()
                    for item in limitations
                    if isinstance(item, str)
                    and item.strip()
                    and not _is_verification_limitation(item)
                ),
                "I could not find enough information in the connected sources to answer this reliably.",
            )
        st.markdown(
            f'<div class="card"><div class="simple">{_format_card_html(direct_msg)}</div></div>',
            unsafe_allow_html=True,
        )
        return

    combined_answer = ""
    if isinstance(answer, dict):
        direct_answer = str(answer.get("direct_answer") or "").strip()
        explanation = str(answer.get("simple_explanation") or "").strip()
        body_text = direct_answer or explanation
        combined_answer = "\n".join(part for part in (direct_answer, explanation) if part)
        if body_text:
            st.markdown(
                f'<div class="card"><div class="simple">{_format_card_html(body_text)}</div></div>',
                unsafe_allow_html=True,
            )

        checklist_items = answer.get("checklist_items")
        if isinstance(checklist_items, list):
            clean_steps = [
                step.strip()
                for step in checklist_items
                if isinstance(step, str) and step.strip()
            ]
            if clean_steps:
                st.markdown("**Action checklist**")
                done_items = 0
                for step_idx, step_text in enumerate(clean_steps):
                    if st.checkbox(
                        step_text,
                        key=f"chat-check-{msg_index}-{step_idx}",
                    ):
                        done_items += 1
                st.caption(f"{done_items} of {len(clean_steps)} steps completed")

        letter_draft = answer.get("letter_draft")
        if isinstance(letter_draft, str) and letter_draft.strip():
            clean_draft = letter_draft.strip()
            st.markdown("**Formal Letter Preview**")
            st.markdown(
                f'<div class="letter-doc">{html.escape(clean_draft)}</div>',
                unsafe_allow_html=True,
            )
            dl_col, copy_col = st.columns([1, 2])
            with dl_col:
                st.download_button(
                    "Download (.txt)",
                    data=clean_draft,
                    file_name="civic_sethu_draft.txt",
                    mime="text/plain",
                    key=f"dl-letter-{msg_index}",
                )
            with copy_col:
                copy_exp = st.expander(
                    "Copy clean text",
                    on_change="rerun",
                    key=f"copy-letter-{msg_index}",
                )
                if copy_exp.open:
                    with copy_exp:
                        st.code(clean_draft, language=None)
    else:
        for limitation in data.get("limitations", []):
            if isinstance(limitation, str) and limitation.strip() and not _is_verification_limitation(limitation):
                st.info(limitation)
        return

    retrieval_query = data.get("retrieval_query")
    if not isinstance(retrieval_query, str) or not retrieval_query.strip():
        retrieval_query = msg.get("text", "")
    citations = data.get("citations", [])
    primary_citations = select_primary_citations(
        citations,
        retrieval_query,
        combined_answer,
        max_citations=2,
    )
    for citation_index, citation in enumerate(primary_citations):
        metadata = citation.get("source_metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        raw_title = (
            citation.get("title")
            or metadata.get("document_title")
            or metadata.get("source_file")
            or "Source"
        )
        act_title = _display_act_title(str(raw_title))
        section = citation.get("section") or metadata.get("section_number") or metadata.get("section")
        passage = citation.get("passage")
        passage = passage if isinstance(passage, str) else ""
        excerpt, reliable_excerpt = citation_excerpt(
            passage,
            retrieval_query,
            answer=combined_answer,
            preferred_section=str(section) if section is not None else None,
        )
        section = section_for_excerpt(
            passage,
            excerpt,
            str(section) if section is not None else None,
        )
        section_str = str(section).strip() if isinstance(section, str) and section.strip() else ""
        sec_title = section_title_for_passage(passage, section_str or None)
        if section_str and sec_title:
            expander_label = f"Section {section_str} — {sec_title} | {act_title}"
        elif section_str:
            expander_label = f"Section {section_str} | {act_title}"
        elif sec_title:
            expander_label = f"{sec_title} | {act_title}"
        else:
            expander_label = act_title

        raw_pages = metadata.get("source_pdf_pages")
        pages = [
            page
            for page in raw_pages
            if isinstance(page, int) and not isinstance(page, bool) and page > 0
        ] if isinstance(raw_pages, list) else []
        if pages:
            page_label = (
                "PDF page " + str(pages[0])
                if len(pages) == 1
                else "PDF pages " + ", ".join(str(page) for page in pages)
            )
        elif isinstance(citation.get("physical_page"), int):
            page_label = f"PDF page {citation['physical_page']}"
        else:
            page_label = "PDF page not supplied"

        source_file = citation.get("source_file") or metadata.get("source_file") or "not supplied"
        section_expander = st.expander(
            expander_label,
            on_change="rerun",
            key=f"citation-{msg_index}-{citation_index}",
        )
        if section_expander.open:
            with section_expander:
                display_passage = scoped_section_passage(passage, section_str or None)
                st.caption(f"{page_label} · Source file: {source_file}")
                if reliable_excerpt and excerpt and excerpt.strip() != display_passage.strip():
                    st.markdown(
                        '<div class="provision-meta">Applicable wording</div>'
                        f'<div class="passage">{html.escape(excerpt)}</div>',
                        unsafe_allow_html=True,
                    )
                if len(display_passage) > 650:
                    st.markdown(
                        '<div class="provision-meta">Full statutory provision (scroll to read)</div>',
                        unsafe_allow_html=True,
                    )
                    with st.container(height=240):
                        st.text(display_passage)
                else:
                    st.text(display_passage)
                source_url = citation.get("source_url")
                if isinstance(source_url, str) and source_url:
                    st.markdown(
                        f'<div class="src"><a href="{html.escape(source_url)}" '
                        f'target="_blank" rel="noopener">Open verified source</a></div>',
                        unsafe_allow_html=True,
                    )

    if show_diagnostics:
        displayed_limitations: set[str] = set()
        for limitation in data.get("limitations", []):
            if not isinstance(limitation, str) or not limitation.strip():
                continue
            if limitation not in displayed_limitations:
                displayed_limitations.add(limitation)
                st.caption(limitation)


# --------------------------------------------------------------------------
# Chat history first, then load & answer new turns at the bottom
# --------------------------------------------------------------------------
typed = st.chat_input(
    "Ask your question in English, ಕನ್ನಡ or Kanglish..."
    if domain_available
    else "Questions unavailable until evidence is connected",
    disabled=not domain_available,
)
prompt = typed or st.session_state.pending
st.session_state.pending = None

for idx, m in enumerate(st.session_state.messages):
    if m["role"] == "user":
        with st.chat_message("user"):
            st.write(m["text"])
    else:
        with st.chat_message("assistant"):
            render_answer(m, msg_index=idx, show_diagnostics=dev_mode)

if domain_available and prompt and prompt.strip():
    clean_prompt = prompt.strip()
    prior_history = list(st.session_state.messages)
    user_msg = {"role": "user", "text": clean_prompt}
    with st.chat_message("user"):
        st.write(clean_prompt)
    with st.chat_message("assistant"):
        with st.spinner(
            "Searching connected legal sources and preparing your answer..."
        ):
            data = answer_question(
                clean_prompt,
                domain_key,
                selected_lang,
                conversation_history=prior_history,
            )
            timings = data.get("timings") if isinstance(data, dict) else None
            retrieval_mode = data.get("retrieval_mode") if isinstance(data, dict) else None
            trace = run_pipeline(
                clean_prompt,
                selected_lang,
                timings if isinstance(timings, dict) else None,
                retrieval_mode if isinstance(retrieval_mode, str) else None,
            )
        assistant_msg = {
            "role": "assistant",
            "text": clean_prompt,
            "trace": trace,
            "data": data,
        }
        st.session_state.messages.extend([user_msg, assistant_msg])
        render_answer(
            assistant_msg,
            msg_index=len(st.session_state.messages) - 1,
            show_diagnostics=dev_mode,
        )
