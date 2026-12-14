"""
app.py
======
Project 3 — RAG-Powered Document Q&A Chatbot
Streamlit UI. All heavy RAG logic is in rag_pipeline.py.

HOW TO RUN:
  1. Get a free Gemini API key: https://aistudio.google.com/app/apikey
  2. Set it via env var (`GOOGLE_API_KEY` or `GEMINI_API_KEY`), a `.env` file,
     OR enter it in the sidebar when the app is running.
  3. streamlit run app.py
"""

import html
import os

import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import (
    DEFAULT_MODEL,
    SUPPORTED_MODELS,
    ask_question,
    build_qa_chain,
    create_vector_store,
    load_pdf,
    split_documents,
)

# Load .env file if present (supports GOOGLE_API_KEY or GEMINI_API_KEY)
load_dotenv()

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="🤖",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
.source-card {
    background: #fafafa;
    border-left: 3px solid #4CAF50;
    padding: 8px 12px;
    margin: 4px 0;
    font-size: 13px;
    border-radius: 0 6px 6px 0;
    color: #1f2937;
}
</style>
""",
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# Session State Initialisation
# ══════════════════════════════════════════════════════════════════════════════
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "chain_config" not in st.session_state:
    st.session_state.chain_config = None  # (api_key, k_chunks, model_name)
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": "user"/"assistant", "content": ..., "sources": ...}
if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = None  # (filename, pages, chunks)
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


def _ensure_active_chain(api_key: str, k_chunks: int, model_name: str) -> None:
    """
    Rebuild the lightweight QA chain automatically if the user changes
    API key, k_chunks, or model — without re-embedding the PDF.
    """
    if st.session_state.vector_store is None or not api_key:
        return
    desired_config = (api_key, k_chunks, model_name)
    if st.session_state.chain_config != desired_config:
        st.session_state.qa_chain = build_qa_chain(
            st.session_state.vector_store,
            api_key=api_key,
            k=k_chunks,
            model_name=model_name,
        )
        st.session_state.chain_config = desired_config


def _handle_question(question_text: str) -> None:
    """Append user question, run RAG chain, and store assistant reply."""
    cleaned = question_text.strip()
    if not cleaned or not st.session_state.qa_chain:
        return

    st.session_state.chat_history.append({"role": "user", "content": cleaned})
    with st.spinner("Thinking..."):
        try:
            answer, sources = ask_question(st.session_state.qa_chain, cleaned)
            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                }
            )
        except Exception as exc:
            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": f"Sorry, an error occurred: {exc}",
                    "sources": [],
                }
            )


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar — API Key + PDF Upload + Settings
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🤖 RAG Chatbot")
    st.markdown("Ask questions about any PDF document.")
    st.divider()

    # ── API Key ────────────────────────────────────────────────────────────────
    st.subheader("🔑 Gemini API Key")
    env_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
    api_key_input = st.text_input(
        label="Enter your key (free at aistudio.google.com)",
        type="password",
        value=env_api_key,
        placeholder="AIza...",
    )
    api_key = api_key_input.strip() or env_api_key.strip()

    if not api_key:
        st.warning(
            "⚠️ API key required. Get one at "
            "[aistudio.google.com](https://aistudio.google.com/app/apikey)"
        )

    st.divider()

    # ── PDF Upload ─────────────────────────────────────────────────────────────
    st.subheader("📄 Upload Document")
    uploaded_file = st.file_uploader(
        label="Upload a PDF",
        type=["pdf"],
        help="Max 200MB. Text-based PDFs work best.",
    )

    # Chunking & model settings
    with st.expander("⚙️ Advanced settings"):
        model_name = st.selectbox(
            "Gemini model",
            options=SUPPORTED_MODELS,
            index=SUPPORTED_MODELS.index(DEFAULT_MODEL),
            help="Select the Gemini model used to generate answers.",
        )
        chunk_size = st.slider(
            "Chunk size (characters)",
            min_value=200,
            max_value=1000,
            value=500,
            step=100,
            help="Smaller chunks = more precise retrieval but less context per chunk.",
        )
        max_overlap = min(200, chunk_size - 50)
        chunk_overlap = st.slider(
            "Chunk overlap",
            min_value=0,
            max_value=max_overlap,
            value=min(50, max_overlap),
            step=10,
            help="Overlap prevents important sentences from being cut in half.",
        )
        k_chunks = st.slider(
            "Chunks to retrieve (k)",
            min_value=1,
            max_value=8,
            value=4,
            help="How many chunks to send to the LLM as context.",
        )

    # ── Process button ──────────────────────────────────────────────────────────
    process_btn = st.button(
        "🚀 Process Document",
        type="primary",
        use_container_width=True,
        disabled=(not uploaded_file or not api_key),
    )

    if process_btn and uploaded_file and api_key:
        status_box = st.empty()
        try:
            # Use getvalue() so re-clicking Process never reads 0 bytes from EOF
            pdf_bytes = uploaded_file.getvalue()

            # Step 1: extract text
            status_box.info("📖 Step 1/3 — Extracting text from PDF...")
            documents = load_pdf(pdf_bytes, uploaded_file.name)
            chunks_list = split_documents(documents, chunk_size, chunk_overlap)
            pages = len(documents)
            n_chunks = len(chunks_list)

            # Step 2: local embedding — no API call, no timeout
            status_box.info(
                f"🔢 Step 2/3 — Embedding {n_chunks} chunks locally "
                f"(sentence-transformers, no API call)..."
            )
            vector_store = create_vector_store(chunks_list)

            # Step 3: build QA chain (Gemini only for answering)
            status_box.info(f"🔗 Step 3/3 — Building QA chain with {model_name}...")
            qa_chain = build_qa_chain(
                vector_store, api_key=api_key, k=k_chunks, model_name=model_name
            )

            st.session_state.vector_store = vector_store
            st.session_state.qa_chain = qa_chain
            st.session_state.chain_config = (api_key, k_chunks, model_name)
            st.session_state.chat_history = []
            st.session_state.doc_stats = (uploaded_file.name, pages, n_chunks)
            status_box.empty()
            st.success(f"✅ Ready! {pages} page(s) with text → {n_chunks} chunks indexed.")

        except Exception as exc:
            status_box.empty()
            err = str(exc)
            st.error(f"❌ Error:\n\n{err}")
            if "api" in err.lower() or "credential" in err.lower() or "key" in err.lower():
                st.warning("🔑 Check your Gemini API key — it should start with `AIza`.")

    # Sync chain if user updated API key, k_chunks, or model after indexing
    if st.session_state.vector_store is not None and api_key:
        try:
            _ensure_active_chain(api_key, k_chunks, model_name)
        except Exception as exc:
            st.error(f"❌ Could not update QA chain: {exc}")

    # ── Document stats ──────────────────────────────────────────────────────────
    if st.session_state.doc_stats:
        fname, pages, chunks = st.session_state.doc_stats
        st.divider()
        st.markdown(f"**Active document:** `{fname}`")
        col1, col2 = st.columns(2)
        col1.metric("Pages", pages)
        col2.metric("Chunks", chunks)

    # ── Clear button ────────────────────────────────────────────────────────────
    if st.session_state.qa_chain:
        if st.button("🗑️ Clear & Start Over", use_container_width=True):
            st.session_state.vector_store = None
            st.session_state.qa_chain = None
            st.session_state.chain_config = None
            st.session_state.chat_history = []
            st.session_state.doc_stats = None
            st.session_state.pending_question = None
            st.rerun()

    st.divider()
    # ── Interview Q&A in sidebar ────────────────────────────────────────────────
    st.subheader("🎯 Interview Q&A")

    with st.expander("What is RAG?"):
        st.write(
            "Retrieval-Augmented Generation. Instead of asking the LLM to answer "
            "from its training data, we first RETRIEVE relevant pieces of text "
            "from our document, then AUGMENT the LLM's prompt with those pieces. "
            "The LLM GENERATES an answer grounded in the actual document. "
            "This reduces hallucinations and keeps answers factual."
        )

    with st.expander("What are embeddings?"):
        st.write(
            "Embeddings are dense numerical vectors encoding semantic meaning. "
            "Similar meanings map to vectors close together in vector space. "
            "This app uses sentence-transformers 'all-MiniLM-L6-v2' running LOCALLY "
            "on CPU — no API call and no rate limits. It outputs 384-dimensional "
            "normalized vectors. Gemini API is called only once per question to "
            "generate the final answer."
        )

    with st.expander("What is FAISS?"):
        st.write(
            "FAISS = Facebook AI Similarity Search. An open-source library for "
            "fast nearest-neighbour search in vector space. We store all chunk "
            "embeddings in a FAISS index. When a query arrives, FAISS finds the "
            "top-k most similar vectors in milliseconds."
        )

    with st.expander("Why chunk documents?"):
        st.write(
            "1. Embedding models have input token limits (all-MiniLM-L6-v2 has a "
            "default max sequence length of 256 tokens). Long documents must be "
            "split to fit without truncation. "
            "2. Retrieving an entire document for every question wastes LLM context "
            "and degrades precision. Chunks let us retrieve only the top-k relevant "
            "passages. "
            "3. chunk_overlap prevents sentences at chunk boundaries from being cut in half."
        )

    with st.expander("What is LangChain?"):
        st.write(
            "LangChain is a framework that provides modular components for LLM "
            "applications: document loaders, text splitters, vector stores, "
            "prompt templates, and LCEL (LangChain Expression Language) chains "
            "that compose cleanly using the `|` pipe operator."
        )

    with st.expander("Why local embeddings + Gemini Flash?"):
        st.write(
            "Running all-MiniLM-L6-v2 locally eliminates embedding API latency, "
            "timeouts, and rate limits during PDF ingestion. Pairing it with a "
            "fast Gemini Flash model (such as gemini-3.5-flash-lite) means only "
            "one lightweight API call is made per question."
        )

    st.caption("Project 3 of 3 | TCS NQT Prime AI/ML Portfolio")


# ══════════════════════════════════════════════════════════════════════════════
# Main Chat Interface
# ══════════════════════════════════════════════════════════════════════════════
st.title("🤖 RAG-Powered Document Q&A")

if not st.session_state.qa_chain:
    # ── Landing state ───────────────────────────────────────────────────────────
    st.markdown(
        """
### How it works
1. **Upload** any PDF in the sidebar
2. **Click** "Process Document" — this creates local embeddings and indexes them in FAISS
3. **Ask** any question about the document

The chatbot answers **strictly from your document** — grounded in retrieved source chunks.
"""
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("📄 Research papers\n\nAsk about methodology, results, citations")
    with col2:
        st.info("📋 Legal documents\n\nAsk about clauses, terms, definitions")
    with col3:
        st.info("📚 Textbooks\n\nAsk about concepts, formulas, examples")

    if not api_key:
        st.error("⚠️ Enter your Gemini API key in the sidebar to get started.")
    elif not uploaded_file:
        st.info("👈 Upload a PDF in the sidebar to start chatting.")

else:
    # ── Chat interface ──────────────────────────────────────────────────────────
    fname = st.session_state.doc_stats[0] if st.session_state.doc_stats else "document"
    active_model = st.session_state.qa_chain.get("model", DEFAULT_MODEL)
    st.success(f"✅ Chatting about: **{fname}** (Model: `{active_model}`)")

    # Example questions — clicking runs the question immediately
    st.markdown("**Try asking:**")
    example_cols = st.columns(3)
    examples = [
        "What is the main topic of this document?",
        "Summarise the key points in 3 sentences.",
        "What conclusions are drawn?",
    ]
    for col, example in zip(example_cols, examples):
        if col.button(example, use_container_width=True):
            st.session_state.pending_question = example
            st.rerun()

    st.divider()

    # Execute any example question triggered on the previous rerun
    if st.session_state.pending_question:
        queued_q = st.session_state.pending_question
        st.session_state.pending_question = None
        _handle_question(queued_q)

    # ── Display chat history (safe native Markdown rendering, zero XSS) ────────
    for msg in st.session_state.chat_history:
        role = "user" if msg["role"] == "user" else "assistant"
        with st.chat_message(role):
            st.markdown(msg["content"])
            sources = msg.get("sources") or []
            if role == "assistant" and sources:
                with st.expander(f"📎 {len(sources)} source chunk(s) used"):
                    for i, src in enumerate(sources, 1):
                        page = html.escape(str(src.metadata.get("page", "?")))
                        raw_text = src.page_content[:300] + (
                            "..." if len(src.page_content) > 300 else ""
                        )
                        safe_text = html.escape(raw_text).replace("\n", "<br>")
                        st.markdown(
                            f'<div class="source-card">'
                            f"<strong>Chunk {i}</strong> | Page {page}<br>"
                            f"<em>{safe_text}</em></div>",
                            unsafe_allow_html=True,
                        )

    # ── Question input ──────────────────────────────────────────────────────────
    user_question = st.chat_input("Ask a question about the document...")
    if user_question and user_question.strip():
        _handle_question(user_question)
        st.rerun()
