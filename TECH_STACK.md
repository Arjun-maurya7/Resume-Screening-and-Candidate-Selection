# Technology Stack (`TECH_STACK.md`): AutoHire AI

> **Document Status:** Planned Expansion Blueprint (Phase 0 Documentation)  
> **Guiding Principle:** Maximize reuse of verified dependencies in `requirements.txt` and existing modules in `demo/`; introduce only essential libraries (`langgraph` + Python standard library) and necessary minor compatibility upgrades.

---

## 1. Existing Technologies (Verified in `requirements.txt` & `Dockerfile`)

| Technology | Current Pinned Version | Current Role in `Resume-Screening` | Reuse / Evolution Plan |
| :--- | :--- | :--- | :--- |
| **Python** | `3.11` (`Dockerfile`: `python:3.11-slim`) | Runtime environment | **Keep `3.11+`**. |
| **Streamlit** | `1.34.0` | Single-page chat UI (`demo/interface.py`) | **Reuse & Upgrade (`>=1.34.0`)** to power the 5-section Recruitment SaaS UI (`app.py`). |
| **streamlit-modal** | `0.1.2` | CSV error modal in `demo/interface.py` | Optional in `demo/`; AutoHire AI prefers native `st.dialog` / inline alerts (`st.error`, `st.warning`). |
| **LangChain** | `langchain==0.1.17`, `langchain-community==0.0.36`, `langchain-core==0.1.50`, `langchain-openai==0.1.6` | `ChatOpenAI`, `DataFrameLoader`, `RecursiveCharacterTextSplitter`, `FAISS`, `HuggingFaceEmbeddings`, legacy OpenAI function router | **Upgrade cleanly (`0.2.x` / `0.3.x` compatible range)** to unlock `langgraph` and `.with_structured_output()` while keeping existing `ingest()` and `ChatBot` compatible. |
| **OpenAI Python SDK** | `openai==1.25.2` | API key check, model listing, underlying client | **Upgrade (`>=1.40.0`)** as required by newer `langchain-openai` / structured outputs. |
| **Pydantic** | `pydantic==1.10.13` | `ApplicantID`, `JobDescription` tool schemas in `demo/retriever.py` | **Upgrade to Pydantic v2 (`>=2.7.0,<3.0`)** — required by `langgraph` and modern LangChain structured output schemas (`JDRubric`, `CandidateEvidenceAssessment`, `EmailDraftSchema`). |
| **FAISS (CPU)** | `faiss_cpu==1.7.4` | Local cosine similarity vector index (`vectorstore/`, `vectorstore-pdf/`, `vectorstore-synthetic/`) | **Keep as-is** (`DistanceStrategy.COSINE`). |
| **Sentence Transformers & HuggingFace Hub** | `sentence-transformers==2.2.2`, `huggingface-hub==0.25.0` | Local CPU embedding generation via `sentence-transformers/all-MiniLM-L6-v2` | **Keep** (verify compatibility with upgraded `langchain-community` / `langchain-huggingface` if needed). |
| **PyPDF** | `pypdf==5.0.0` | Offline PDF text extraction (`demo/interactive/convert_pdf.py`) | **Reuse directly** inside in-app bulk PDF ingestion (`autohire/ingestion/pdf_ingestor.py`). |
| **Pandas & NumPy** | `pandas==2.2.2`, `numpy==1.24.4` | Tabular resume loading, DataFrame operations, verbosity stats | **Keep** for CSV parsing, Google Sheets CSV parsing, Leaderboard data prep, and Audit CSV export. |
| **HTTPX** | `httpx==0.27.0` | Present in `requirements.txt` and imported in `demo/llm_agent.py` | **Reuse directly** to fetch public Google Sheets CSV export URLs without adding `requests`. |
| **python-dotenv** | `python-dotenv==1.0.1` | Loads `DATA_PATH`, `FAISS_PATH`, `EMBEDDING_MODEL` from `.env` | **Keep & Extend** to load `OPENAI_API_KEY`, `OPENAI_MODEL`, `EMAIL_MODE`, `SMTP_*`, and `SQLITE_DB_PATH`. |

---

## 2. Proposed New Technologies & Standard Library Additions

AutoHire AI intentionally avoids heavy infrastructure (no external PostgreSQL server, no Redis, no separate React frontend) so an individual developer can build and run the prototype cleanly.

| Technology | Source / Package | Purpose in AutoHire AI | Why Essential |
| :--- | :--- | :--- | :--- |
| **LangGraph** | `langgraph` (`>=0.2.20,<0.3.0`) | Stateful orchestration of the 3 LLM agents, deterministic tools, conditional `ON_HOLD` routing, and HITL checkpoints | Explicitly required for stateful multi-agent coordination with human checkpoints; lightweight and native to LangChain. |
| **SQLite (`sqlite3`)** | Python 3.11 Standard Library | Persistent relational database (`autohire.db`) storing candidates, JDs, rubrics, scorecards, HR decisions, email drafts, dispatch logs, and workflow runs | Zero-config, file-based ACID database supporting foreign keys, partial unique indexes, and JSON columns out of the box. |
| **SMTP (`smtplib` + `email.message`)** | Python 3.11 Standard Library | Optional live Gmail SMTP TLS email delivery (`smtp.gmail.com:587`) | Zero external dependencies; clean, auditable error handling. |
| **`hashlib`, `re`, `csv`, `urllib.parse`** | Python 3.11 Standard Library | Resume SHA-256 deduplication, fallback email/name parsing, Google Sheets URL rewriting, RFC-4180 CSV export | Built into Python; eliminates third-party bloat. |
| **Pytest** *(Dev/Test only)* | `pytest>=8.0.0` | Unit & integration tests for deterministic scoring, ingestion, SQLite constraints, `ON_HOLD` suppression, and dispatcher guards | Ensures verifiable Acceptance Criteria compliance. |

---

## 3. Existing Components to Reuse vs. Upgrade

### Reuse Directly (Unchanged Core Logic)
- **Chunking & Embeddings:** `RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=500)` + `HuggingFaceEmbeddings("sentence-transformers/all-MiniLM-L6-v2")` + `DistanceStrategy.COSINE` in `demo/ingest_data.py`.
- **Reciprocal Rank Fusion (RRF):** `RAGRetriever.__reciprocal_rank_fusion__(document_rank_list, k=50)` in `demo/retriever.py`.
- **Small-to-Big Retrieval:** Mapping retrieved chunk `ID`s back to full-text resumes (`retrieve_documents_with_id` pattern in `demo/retriever.py`).
- **RAG Fusion Query Decomposition:** `ChatBot.generate_subquestions()` prompt & one-shot example in `demo/llm_agent.py`.
- **Prebuilt Data & Benchmarks:** `data/supplementary-data/pdf-resumes.csv` (228 resumes), `data/main-data/synthetic-resumes.csv` (1,000 resumes), `data/supplementary-data/job_title_des.csv` (2,277 JDs), and `vectorstore-pdf/` / `vectorstore-synthetic/`.

### Upgrade / Refactor Cleanly in `autohire/`
- **Pydantic v1 → v2 Compatibility:** `demo/retriever.py` currently imports `from pydantic import BaseModel, Field` using `pydantic==1.10.13`. Upgrading to `pydantic>=2.7,<3.0` and `langchain>=0.2.16` requires confirming `demo/retriever.py` either uses `pydantic.v1` compatibility or works natively with `langchain_core>=0.2` (standard `BaseModel` works with `langchain_core>=0.2.38`).
- **Structured Outputs:** Replace free-text markdown generation for screening/rubrics with `llm.with_structured_output(Schema)` so Agent 1, Agent 2, and Agent 3 emit strict validated objects.

---

## 4. Dependency Summary (`requirements.txt` Target Delta for Implementation Stage 1)

> **Note:** `requirements.txt` is **NOT** modified during Phase 0 documentation. Below is the planned upgrade plan for Stage 1 of `TASKS.md`.

| Package | Current Pin | Planned Stage 1 Target | Reason |
| :--- | :--- | :--- | :--- |
| `langchain` | `==0.1.17` | `>=0.2.16,<0.4.0` | Compatibility with `langgraph` |
| `langchain-core` | `==0.1.50` | `>=0.2.38,<0.4.0` | Native Pydantic v2 & `with_structured_output` |
| `langchain-community` | `==0.0.36` | `>=0.2.16,<0.4.0` | `FAISS`, `DataFrameLoader`, `HuggingFaceEmbeddings` compatibility |
| `langchain-openai` | `==0.1.6` | `>=0.1.23,<0.3.0` | Structured output & OpenAI SDK compatibility |
| `langgraph` | *(not installed)* | `>=0.2.20,<0.3.0` | Orchestration & HITL workflow state |
| `openai` | `==1.25.2` | `>=1.40.0` | Structured outputs API support |
| `pydantic` | `==1.10.13` | `>=2.7.0,<3.0.0` | Required by LangGraph & v2 validation |
| `pytest` *(dev)* | *(not installed)* | `>=8.0.0` | Automated verification suite |

---

## 5. Technology Choices & Rejected Alternatives

| Decision | Chosen Technology | Rejected Alternative | Rationale |
| :--- | :--- | :--- | :--- |
| **Workflow Engine** | `LangGraph` | CrewAI / AutoGen / raw `if-else` scripts | LangGraph provides explicit state typing, conditional edges (`ON_HOLD` skip), and HITL checkpoints directly on top of the existing LangChain stack without introducing a second agent framework. |
| **Relational Storage** | `SQLite` (`sqlite3`) | PostgreSQL / JSON flat files | Local single-file ACID database with foreign keys and partial unique indexes; zero setup for a solo developer prototype while enforcing strict data integrity. |
| **Vector Store** | Existing `FAISS` (`faiss-cpu`) | Pinecone / Chroma / Qdrant | Already built, benchmarked (RAGAS evaluation in `evaluation/`), and bundled with pre-indexed `vectorstore-pdf` and `vectorstore-synthetic`. |
| **Embeddings** | Local `all-MiniLM-L6-v2` | OpenAI `text-embedding-3-small` | Zero per-token embedding cost during bulk PDF/CSV indexing, runs cleanly on CPU, and maintains parity with existing vectorstores. |
| **Frontend** | `Streamlit` | React + FastAPI | Matches existing `demo/interface.py` and `Dockerfile`, enabling rapid 5-section SaaS delivery within the 2–3 hour prototype budget while keeping a clean `autohire/services/` layer ready for future FastAPI exposure. |
| **Email Transport** | Python `smtplib` + `DRY_RUN` simulator | SendGrid / Mailgun SDK | Matches Gmail SMTP requirement using `.env` credentials (`SMTP_HOST`, `SMTP_PORT`, `SMTP_EMAIL`, `SMTP_PASSWORD`) with zero extra vendor lock-in. |
