"""
PDF RAG Assistant (Streamlit)

Upload one or more PDFs, then ask questions. Answers come only from the
uploaded documents, and every answer shows the pages it was drawn from.

Design notes (why this version works when deployed):
- The vector store is IN MEMORY (no persist_directory). Nothing is written to
  disk, so there is no database to store, upload or clean up.
- The index is built ONCE per set of uploaded files and kept in
  st.session_state. Asking a question no longer re-reads and re-embeds the PDF.
- The embedding model and LLM client are loaded once with st.cache_resource.
- API key comes from the environment / .env locally, or from Streamlit
  secrets when deployed. It is never hard-coded.

Run locally:  streamlit run app.py
"""

import os

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from rag.pipeline import (
    EMBED_MODEL,
    LLM_MODEL,
    MAX_TOTAL_MB,
    NOT_FOUND_MESSAGE,
    answer_question,
    ensure_index,
    format_sources,
)

load_dotenv()


def ensure_api_key() -> bool:
    """Make sure GROQ_API_KEY is set (env/.env locally, secrets when deployed)."""
    if os.getenv("GROQ_API_KEY"):
        return True
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:  # no secrets file configured
        key = None
    if key:
        os.environ["GROQ_API_KEY"] = key
        return True
    return False


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


@st.cache_resource(show_spinner=False)
def load_llm():
    return ChatGroq(model=LLM_MODEL, temperature=0)


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s['label']}**")
            st.caption(s["snippet"] + "…")


def main():
    st.set_page_config(page_title="PDF RAG Assistant", page_icon="📚", layout="wide")
    st.title("📚 PDF RAG Assistant")
    st.write("Upload PDFs, then ask questions. Answers are grounded in your documents only.")

    if not ensure_api_key():
        st.error(
            "GROQ_API_KEY is not set. Add it to a local `.env` file, or to "
            "Streamlit secrets when deployed."
        )
        st.stop()

    st.session_state.setdefault("index", None)
    st.session_state.setdefault("messages", [])

    with st.sidebar:
        st.header("📄 Documents")
        uploaded = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)
        st.caption("Documents are processed in memory and are not stored on the server.")
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if uploaded:
        files = [(f.name, f.getvalue()) for f in uploaded]
        total_mb = sum(len(data) for _, data in files) / (1024 * 1024)
        if total_mb > MAX_TOTAL_MB:
            st.error(f"Uploads total {total_mb:.1f} MB; the limit is {MAX_TOTAL_MB} MB.")
            st.stop()
        try:
            with st.spinner("Reading, chunking and embedding documents..."):
                index = ensure_index(files, st.session_state, load_embeddings())
        except ValueError as e:
            st.error(str(e))
            st.stop()
        except Exception as e:
            st.error(f"Could not process the documents: {e}")
            st.stop()

        with st.sidebar:
            st.success(f"Ready · {len(files)} file(s)")
            st.write(f"**Pages:** {index['pages']}  |  **Chunks:** {index['chunks']}")
    else:
        st.info("👈 Upload one or more PDFs from the sidebar to start.")

    # Conversation history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            render_sources(msg.get("sources"))

    index = st.session_state.get("index") if uploaded else None
    question = st.chat_input("Ask something about your PDFs...", disabled=index is None)

    if question and index is not None:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching and generating answer..."):
                    reply, docs = answer_question(question, index["vectorstore"], load_llm())
                sources = [] if NOT_FOUND_MESSAGE in reply else format_sources(docs)
                st.write(reply)
                render_sources(sources)
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "sources": sources}
                )
            except Exception as e:
                st.error(f"The model call failed: {e}")


if __name__ == "__main__":
    main()
