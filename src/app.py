"""
Streamlit UI for the manuscript conversational system.

Run:
    streamlit run src/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from src.rag import HybridRAG
from src.tts import generate_response_audio

st.set_page_config(
    page_title="Manuscript Q&A",
    page_icon="📜",
    layout="wide",
)

LANG_OPTIONS = ["English", "Hindi", "Marathi", "Sanskrit"]


# ------------------------------------------------------------------ helpers

@st.cache_resource(show_spinner="Loading search index ...")
def load_rag() -> HybridRAG:
    rag = HybridRAG()
    index_path = Path("output/vector_store/index.pkl")
    if not index_path.exists():
        st.info("Building index for the first time ...")
        rag.build()
    else:
        rag.load()
    return rag


def _display_sources(sources: list[str]) -> None:
    with st.expander("Sources", expanded=False):
        for s in sources:
            st.markdown(f"- `{s}`")


# ------------------------------------------------------------------ layout

st.title("Manuscript Conversational System")
st.caption("Sanskrit Ayurvedic manuscript · Hybrid RAG (TF-IDF + BM25)")

with st.sidebar:
    st.header("Settings")
    lang = st.selectbox("Response language", LANG_OPTIONS, index=0).lower()
    top_k = st.slider("Retrieved chunks", min_value=1, max_value=10, value=5)
    tts_enabled = st.checkbox("Generate audio response", value=False)

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.rag_response_count = 0
        load_rag().reset()
        st.rerun()

    st.divider()
    st.markdown("**About**")
    st.markdown("Extracts answers from OCR-processed Devanagari manuscript pages using a hybrid retrieval pipeline.")

# init session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_response_count" not in st.session_state:
    st.session_state.rag_response_count = 0

rag = load_rag()

# replay history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            _display_sources(msg["sources"])
        if msg.get("audio_path") and Path(msg["audio_path"]).exists():
            st.audio(msg["audio_path"])

# input
if prompt := st.chat_input("Ask about the manuscript ..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating ..."):
            result = rag.query(prompt, lang=lang, top_k=top_k)

        st.markdown(result["answer"])
        _display_sources(result["sources"])

        audio_path = None
        if tts_enabled:
            try:
                st.session_state.rag_response_count += 1
                audio_path = generate_response_audio(
                    result["answer"],
                    response_index=st.session_state.rag_response_count,
                    lang=lang,
                )
                st.audio(audio_path)
            except Exception as exc:
                st.warning(f"TTS failed: {exc}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "audio_path": audio_path,
    })
