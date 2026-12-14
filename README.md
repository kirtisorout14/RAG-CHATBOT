# 🤖 Project 3 — RAG-Powered Document Q&A Chatbot

**Stack:** Python · LangChain (LCEL) · Sentence-Transformers · Gemini API · FAISS · Streamlit  
**Technique:** Retrieval-Augmented Generation (RAG)  
**Deployment:** HuggingFace Spaces (free)

---

## 🧠 One-Line Explanation (say this in interviews)
> "Feed a PDF → extract text with PyMuPDF → split into overlapping chunks → convert each chunk locally into a 384-d embedding vector with `all-MiniLM-L6-v2` → store in a FAISS vector index → when a user asks a question, embed the query locally → retrieve the top-k most similar chunks via cosine similarity → pass those chunks as context to Google Gemini → return a grounded answer with page citations."

---

## 📁 Project Structure

```
RAG Q&A Chatbot/
├── app.py              ← Streamlit UI and chat logic
├── rag_pipeline.py     ← All RAG components (load, chunk, embed, retrieve, LCEL chain)
├── requirements.txt    ← Python dependencies
├── .gitignore          ← Excludes __pycache__, .env, and virtual environments
└── README.md
```

---

## ⚙️ Setup (Step by Step)

### Step 1 — Get a Gemini API key
1. Go to https://aistudio.google.com/app/apikey
2. Sign in with Google → click "Create API Key"
3. Copy the key (starts with `AIza...`)

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Set your API key (optional — can also enter in the UI)
You can either create a `.env` file in the project root:
```env
GOOGLE_API_KEY=AIza...
```
Or export it as an environment variable (`GOOGLE_API_KEY` or `GEMINI_API_KEY`):
```bash
# Linux / Mac
export GOOGLE_API_KEY="AIza..."

# Windows (Command Prompt)
set GOOGLE_API_KEY=AIza...

# Windows (PowerShell)
$env:GOOGLE_API_KEY="AIza..."
```

### Step 4 — Run the app
```bash
streamlit run app.py
```

### Step 5 — Use it
1. Enter your API key in the sidebar (if not set via `.env` or environment variable)
2. Upload any text-based PDF
3. Click **"Process Document"** (first run downloads `all-MiniLM-L6-v2`, ~90 MB, then runs locally in seconds)
4. Ask questions in the chat input — or click one of the starter prompts

---

## 🚀 Deploy to HuggingFace Spaces

1. Create an account at https://huggingface.co
2. New Space → SDK: **Streamlit** → name it `rag-doc-chatbot`
3. Upload: `app.py`, `rag_pipeline.py`, `requirements.txt`
4. Add your API key as a **Secret** (never commit keys to a repo):
   - Space Settings → Secrets → Add `GOOGLE_API_KEY` = your key
5. The app auto-deploys. Share the URL!

---

## 🎯 Full Interview Preparation

### The RAG Architecture (draw this on a whiteboard)

```
Phase 1: Ingestion (one-time per PDF, 100% local on CPU)
┌─────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐
│  PDF upload │ →  │ Extract text │ →  │ Split chunks │ →  │ Embed locally &  │
│  (PyMuPDF)  │    │  per page    │    │  500 chars   │    │ index in FAISS   │
│             │    │  (1-indexed) │    │  50 overlap  │    │ (384-d vectors)  │
└─────────────┘    └──────────────┘    └──────────────┘    └──────────────────┘

Phase 2: Query (per question — 1 Gemini API call)
┌─────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐
│ User query  │ →  │ Embed query  │ →  │ Top-k chunks │ →  │   Gemini LLM     │ → Answer +
│             │    │   locally    │    │  from FAISS  │    │ (LCEL pipeline)  │   Sources
│             │    │ (MiniLM-L6)  │    │ (cosine sim) │    │                  │
└─────────────┘    └──────────────┘    └──────────────┘    └──────────────────┘
```

### Key Concepts Table

| Concept | What it is | One-line answer |
|---|---|---|
| **RAG** | Retrieval-Augmented Generation | Retrieve relevant doc chunks → augment LLM prompt → generate grounded answer |
| **Embedding** | Dense 384-d float vector | Converts text to numbers encoding semantic meaning (`all-MiniLM-L6-v2`) |
| **FAISS** | Facebook AI Similarity Search | Fast nearest-neighbour vector search library |
| **Cosine similarity** | Vector similarity metric | Measures angle between normalized vectors (1 = identical, 0 = unrelated) |
| **Chunking** | Split doc into pieces | Respects embedding token limits (256 tokens for MiniLM) and improves retrieval precision |
| **chunk_overlap** | Shared text at boundaries | Prevents sentences from being cut in half across chunks |
| **LangChain & LCEL** | LLM framework & pipe syntax | Modular loaders, splitters, vector stores, and `prompt \| llm` runnable chains |
| **Hallucination** | LLM making things up | RAG reduces this by grounding answers strictly in retrieved document context |

### Why RAG over Fine-tuning?

| | RAG | Fine-tuning |
|---|---|---|
| **Updates** | Just re-index new docs | Retrain the model |
| **Cost** | Local embeddings + lightweight LLM calls | GPU training ($100s–$1000s) |
| **Source attribution** | Shows exact chunks and page numbers | Black box |
| **Use case** | Private/changing docs | Domain-specific style or task specialization |

### Common Follow-up Questions

**Q: What if the answer isn't in the document?**  
A: The prompt instructs Gemini to respond with *"I couldn't find that information in the uploaded document."* This keeps responses grounded in the retrieved passages.

**Q: Why use local embeddings instead of an embedding API?**  
A: Local `all-MiniLM-L6-v2` embeddings avoid API rate limits, network latency, and timeouts during PDF ingestion, while keeping the entire indexing step free and offline-capable.

**Q: What's the difference between k=2 and k=8 chunks?**  
A: `k=2` is faster and uses fewer input tokens, but may miss relevant context. `k=8` gives broader coverage at the cost of more prompt tokens and potential noise.

**Q: What happens if someone uploads a scanned (image-only) PDF?**  
A: `load_pdf()` detects that no extractable text was found and raises a clear error explaining that OCR (e.g., Tesseract or Vision LLM extraction) would be needed.

---

## 📊 Tech Stack Summary (for resume)

```
Built a RAG-powered document Q&A chatbot using Python, LangChain (LCEL),
Sentence-Transformers (all-MiniLM-L6-v2), FAISS, and Google Gemini API.
Implemented an end-to-end ingestion and retrieval pipeline: PDF text extraction
(PyMuPDF) → recursive chunking → local 384-d vectorization → FAISS similarity
search → grounded answer generation with page-level source attribution.
Deployed on HuggingFace Spaces with a Streamlit chat UI.
```

---

*Project 3 of 3 | TCS NQT Prime AI/ML Portfolio*
