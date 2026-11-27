# KnowledgeAI – Intelligent Document Assistant

An AI-powered Knowledge Base and Document Chatbot built with **Retrieval-Augmented Generation (RAG)** using **FastAPI**, **LangChain**, **ChromaDB**, **HuggingFace Sentence Transformers**, and **Streamlit**.

Upload one or more PDF documents, index them into a persistent local ChromaDB vector store, and ask questions in natural language—receiving grounded answers with verifiable page-level source citations.

---

## Key Features

- **Multi-PDF Upload & Validation**: Upload single or multiple PDFs with file-type, empty-file, corrupted-PDF, and duplicate-content checks.
- **Document Processing**: Extracts text page-by-page using `PyPDFLoader` and splits it into configurable overlapping chunks (`CHUNK_SIZE`, `CHUNK_OVERLAP`), preserving filename and 1-indexed page numbers in metadata.
- **Persistent Vector Storage**: Generates local dense embeddings via `sentence-transformers/all-MiniLM-L6-v2` and stores them in a persistent **ChromaDB** database (`chroma_db/`).
- **Grounded RAG Pipeline**: Uses modern LangChain LCEL (`ChatPromptTemplate`, `MessagesPlaceholder`, `StrOutputParser`) with history-aware follow-up question contextualization.
- **Strict Hallucination Guard**: If the answer is not present in your uploaded documents, the assistant responds:
  > *"I could not find sufficient information about this question in your uploaded documents."*
- **Source Citations**: Every answer includes expandable citation cards displaying the source PDF filename, page number, relevance score, and exact text snippet.
- **Document Management**: View all indexed PDFs (pages & chunk counts) and delete individual documents (removing both the file and its ChromaDB vectors).

---

## Project Structure

```text
knowledge-ai/
├── app.py                        # Unified launcher (starts FastAPI + Streamlit UI)
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template
├── .gitignore
├── README.md
├── backend/
│   ├── __init__.py
│   ├── api.py                    # FastAPI REST endpoints (/upload, /documents, /chat)
│   ├── config.py                 # Pydantic settings & .env loader
│   ├── document_processor.py     # PDF validation, PyPDFLoader & chunking
│   ├── embeddings.py             # HuggingFace Sentence Transformer loader
│   ├── vector_store.py           # Persistent ChromaDB & document registry
│   └── rag_pipeline.py           # LangChain LCEL RAG & citation builder
├── frontend/
│   └── ui.py                     # Modern Streamlit SaaS dashboard
├── data/
│   ├── uploads/                  # Stored uploaded PDFs
│   └── samples/                  # Sample PDFs for testing
├── chroma_db/                    # Persistent ChromaDB storage
└── tests/
    └── test_rag.py               # Automated pytest suite
```

---

## Quick Start (Beginner-Friendly)

### 1. Navigate to the project folder
```bash
cd knowledge-ai
```

### 2. Create and activate a virtual environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure your API key
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Open `.env` in any text editor and add either your **OpenAI** or **Google Gemini** API key:
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...your-key-here...
```
*(Or set `LLM_PROVIDER=gemini` and fill in `GOOGLE_API_KEY=...`.)*

> **Note:** Never commit `.env` or hardcode API keys in source files. You can also temporarily enter an API key in the **AI Model Settings** panel in the sidebar.

### 5. Run the application
Start both the FastAPI backend and Streamlit dashboard with a single command:
```bash
streamlit run app.py
```
The app will open in your browser at `http://localhost:8501`.

*(Optional)* To run the FastAPI backend and Streamlit frontend in two separate terminals:
```bash
# Terminal 1 (Backend API)
uvicorn backend.api:app --reload --port 8505

# Terminal 2 (Frontend UI)
streamlit run frontend/ui.py
```

---

## How to Demonstrate & Test

1. **Upload Sample PDFs**: Sample PDFs are provided in `data/samples/` (`company_handbook.pdf` and `product_architecture.pdf`). Upload them from the sidebar and click **Process & Index PDFs**.
2. **Ask Document Questions**:
   - *"How many days of Paid Time Off do employees get?"*
   - *"What is the Learning & Development budget?"*
   - *"What are the API rate limits for NovaSearch?"*
3. **Verify Citations**: Expand **Source Citations** under the answer to inspect the PDF filename, page number, relevance score, and retrieved text snippet.
4. **Test Unrelated Questions**: Ask *"What is the capital of Mars?"* — the bot will respond with *"I could not find sufficient information about this question in your uploaded documents."*
5. **Test Persistence**: Stop and restart `streamlit run app.py` — your uploaded documents remain indexed in `chroma_db/`.

### Run Automated Tests
```bash
pytest tests/test_rag.py -v
```
