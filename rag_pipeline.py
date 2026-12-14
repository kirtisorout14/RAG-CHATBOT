"""
rag_pipeline.py
===============
Project 3 — RAG-Powered Document Q&A Chatbot
All RAG logic lives here — app.py just calls these functions.

ARCHITECTURE:
  Embeddings  →  sentence-transformers all-MiniLM-L6-v2 (runs LOCALLY, 384-d vectors)
  Vector DB   →  FAISS (in-memory cosine similarity search on normalized vectors)
  LLM answer  →  Google Gemini API via LangChain LCEL (API call only once per question)

INTERVIEW ONE-LINER:
"Feed PDF → extract text → split into chunks → embed locally with
 sentence-transformers → store 384-d vectors in FAISS → on each question,
 embed query locally → find similar chunks via cosine similarity →
 pass chunks + question to Gemini LLM → get grounded answer."
"""

import os
import tempfile
from typing import Any, Dict, List, Tuple

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Model configuration ────────────────────────────────────────────────────────
DEFAULT_MODEL = "gemini-3.5-flash-lite"
SUPPORTED_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-flash-lite",
]

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL EMBEDDING MODEL (loaded once, reused for every document + query)
# ══════════════════════════════════════════════════════════════════════════════
# "all-MiniLM-L6-v2" runs locally on CPU via sentence-transformers:
#   - Downloads once from HuggingFace Hub (~90 MB), then cached locally
#   - Output: 384-dimensional float vector per chunk
#   - Default max sequence length: 256 tokens
#   - Normalized embeddings allow L2 distance in FAISS to match cosine similarity

_EMBEDDING_MODEL: HuggingFaceEmbeddings | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Return the shared local embedding model.
    Downloads ~90 MB on first call, then cached in memory.
    """
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        _EMBEDDING_MODEL = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _EMBEDDING_MODEL


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load PDF and Extract Text
# ══════════════════════════════════════════════════════════════════════════════

def load_pdf(pdf_bytes: bytes, filename: str) -> List[Document]:
    """
    Load a PDF from raw bytes (Streamlit file_uploader returns bytes).
    Writes to a temp file (PyMuPDF needs a file path), extracts text, and deletes it.
    Returns: list of Document objects (one per page, with 1-indexed page numbers).
    """
    if not pdf_bytes:
        raise ValueError("The uploaded PDF file is empty.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    try:
        loader = PyMuPDFLoader(tmp_path)
        documents = loader.load()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    if not documents:
        raise ValueError("No pages could be read from the uploaded PDF.")

    non_empty_docs: List[Document] = []
    for idx, doc in enumerate(documents):
        raw_page = doc.metadata.get("page", idx)
        page_num = raw_page + 1 if isinstance(raw_page, int) else idx + 1
        doc.metadata["source"] = filename
        doc.metadata["page"] = page_num
        if doc.page_content and doc.page_content.strip():
            non_empty_docs.append(doc)

    if not non_empty_docs:
        raise ValueError(
            "No extractable text was found in this PDF. "
            "It may be empty or a scanned (image-only) document that requires OCR."
        )

    return non_empty_docs


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Split Documents into Chunks
# ══════════════════════════════════════════════════════════════════════════════

def split_documents(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Document]:
    """
    Split Document objects into smaller overlapping chunks.
    Returns: list of smaller Document objects.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = [c for c in splitter.split_documents(documents) if c.page_content.strip()]
    if not chunks:
        raise ValueError("Document splitting produced no text chunks.")
    return chunks


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Embed Chunks Locally and Store in FAISS
# ══════════════════════════════════════════════════════════════════════════════

def create_vector_store(chunks: List[Document]) -> FAISS:
    """
    Embed all chunks locally and build an in-memory FAISS index.
    No API calls — runs 100% on CPU.
    """
    if not chunks:
        raise ValueError("Cannot build a FAISS index from an empty list of chunks.")
    embeddings = get_embeddings()
    return FAISS.from_documents(chunks, embeddings)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Build the LCEL RAG Chain (Gemini for LLM only)
# ══════════════════════════════════════════════════════════════════════════════

PROMPT_TEMPLATE = """You are a helpful assistant answering questions based strictly on the provided document context.

IMPORTANT RULES:
1. Answer ONLY from the context below. Do not use outside knowledge.
2. If the answer is not in the context, say: "I couldn't find that information in the uploaded document."
3. Be concise and cite the relevant page number(s) from the context when possible.
4. Do not make up information.

Context from document:
{context}

Question: {question}

Answer:"""


def build_qa_chain(
    vector_store: FAISS,
    api_key: str,
    k: int = 4,
    model_name: str = DEFAULT_MODEL,
) -> Dict[str, Any]:
    """
    Build a version-proof LCEL RAG pipeline (no deprecated RetrievalQA).
    Embeddings: local (HuggingFace) — no API call.
    LLM answer: Google Gemini API — one API call per question.
    """
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        raise ValueError("A valid Gemini API key is required.")
    if k < 1:
        raise ValueError("k (number of chunks to retrieve) must be at least 1.")

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        api_key=cleaned_key,
        max_output_tokens=1024,
    )

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )

    return {
        "retriever": retriever,
        "chain": prompt | llm,
        "model": model_name,
        "k": k,
    }


def _extract_response_text(response: Any) -> str:
    """
    Safely extract plain text from a LangChain AIMessage across Gemini versions.
    Gemini 3+ models may return a list of typed content blocks in `.content`.
    """
    if isinstance(response, str):
        return response.strip()

    # Prefer `.text` property when available on modern LangChain AIMessage
    text_attr = getattr(response, "text", None)
    if isinstance(text_attr, str) and text_attr.strip():
        return text_attr.strip()

    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts).strip()

    return str(content).strip()


def _format_context(sources: List[Document]) -> str:
    """Format retrieved chunks with 1-indexed page labels for grounded citations."""
    formatted = []
    for i, doc in enumerate(sources, 1):
        page = doc.metadata.get("page", "?")
        formatted.append(f"[Chunk {i} | Page {page}]\n{doc.page_content.strip()}")
    return "\n\n".join(formatted)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Ask a Question
# ══════════════════════════════════════════════════════════════════════════════

def ask_question(
    qa_chain: Dict[str, Any],
    question: str,
) -> Tuple[str, List[Document]]:
    """Run a question through the RAG pipeline. Returns (answer, source_docs)."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    sources: List[Document] = qa_chain["retriever"].invoke(cleaned_question)
    if not sources:
        return "I couldn't find that information in the uploaded document.", []

    context = _format_context(sources)
    response = qa_chain["chain"].invoke(
        {"context": context, "question": cleaned_question}
    )
    answer = _extract_response_text(response)
    return answer, sources


# ══════════════════════════════════════════════════════════════════════════════
# CONVENIENCE — Full Ingestion in One Call
# ══════════════════════════════════════════════════════════════════════════════

def process_pdf(
    pdf_bytes: bytes,
    filename: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> Tuple[FAISS, int, int]:
    """
    Full ingestion pipeline: PDF bytes → FAISS vector store.
    Returns: (vector_store, num_pages_with_text, num_chunks)
    """
    documents = load_pdf(pdf_bytes, filename)
    chunks = split_documents(documents, chunk_size, chunk_overlap)
    store = create_vector_store(chunks)
    return store, len(documents), len(chunks)
