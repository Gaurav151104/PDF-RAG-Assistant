"""
Core RAG logic: load PDFs, split, embed, retrieve and answer.

There are no Streamlit calls in this module, so it can be tested or reused
without the web app.
"""

import hashlib
import os
import tempfile
import uuid

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Small embedding model (~90 MB) so the app fits free-tier memory limits.
# Swap for "sentence-transformers/all-mpnet-base-v2" if you host somewhere
# with more RAM and want slightly better retrieval.
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
FETCH_K = 12
MAX_TOTAL_MB = 30  # guard against uploads that would exhaust free-tier RAM

NOT_FOUND_MESSAGE = "I could not find the answer in the document."

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful AI assistant.\n"
            "Use ONLY the provided context to answer the question.\n"
            f'If the answer is not present in the context, say: "{NOT_FOUND_MESSAGE}"',
        ),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ]
)


def load_and_split(files):
    """files: list of (filename, bytes). Returns (chunks, total_pages)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks, total_pages = [], 0

    for name, data in files:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(data)
            path = tmp.name
        try:
            pages = PyPDFLoader(path).load()
        finally:
            os.remove(path)

        for page in pages:
            page.metadata["source"] = name  # show the real filename, not a temp path
            page.metadata["page"] = int(page.metadata.get("page", 0)) + 1  # 1-based
        total_pages += len(pages)
        chunks.extend(splitter.split_documents(pages))

    chunks = [c for c in chunks if c.page_content.strip()]
    return chunks, total_pages


def build_index(files, embeddings):
    """Build an in-memory Chroma index. Nothing is written to disk."""
    chunks, total_pages = load_and_split(files)
    if not chunks:
        raise ValueError(
            "No extractable text found. The PDF may be a scanned image "
            "(this app does not do OCR)."
        )
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=f"rag_{uuid.uuid4().hex}",  # unique per session, no collisions
    )
    return {"vectorstore": vectorstore, "pages": total_pages, "chunks": len(chunks)}


def files_signature(files) -> str:
    digest = hashlib.sha256()
    for name, data in files:
        digest.update(name.encode())
        digest.update(data)
    return digest.hexdigest()


def ensure_index(files, state, embeddings):
    """Build the index only when the uploaded files actually changed."""
    signature = files_signature(files)
    current = state.get("index")
    if current is not None and current["signature"] == signature:
        return current

    if current is not None:  # free the old in-memory collection
        try:
            current["vectorstore"].delete_collection()
        except Exception:
            pass

    index = build_index(files, embeddings)
    index["signature"] = signature
    state["index"] = index
    state["messages"] = []  # new documents -> fresh conversation
    return index


def answer_question(question, vectorstore, llm):
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": TOP_K, "fetch_k": FETCH_K, "lambda_mult": 0.5},
    )
    docs = retriever.invoke(question)
    context = "\n\n".join(
        f"[{d.metadata.get('source', '?')} p.{d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in docs
    )
    response = llm.invoke(PROMPT.invoke({"context": context, "question": question}))
    return response.content, docs


def format_sources(docs):
    return [
        {
            "label": f"{d.metadata.get('source', '?')} · page {d.metadata.get('page', '?')}",
            "snippet": d.page_content.strip().replace("\n", " ")[:300],
        }
        for d in docs
    ]
