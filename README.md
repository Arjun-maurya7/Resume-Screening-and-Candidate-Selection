---
title: TalentLens AI
emoji: 🎯
colorFrom: slate
colorTo: teal
sdk: gradio
sdk_version: 6.9.0
app_file: hf_app.py
pinned: false
---

# AutoHire AI (Expanding Resume Screening RAG Pipeline)

> **Project Status:**  
> - **Implemented Baseline (`demo/`):** Working RAG / RAG Fusion Resume Screening Chatbot (`streamlit run demo/interface.py`) backed by FAISS, HuggingFace `all-MiniLM-L6-v2` embeddings, and OpenAI function-calling retrieval.  
> - **Implemented Prototype (`app.py` + `autohire/`):** Full **AutoHire AI** Recruitment Automation Platform (Stages 1–7 implemented and verified with offline mocks, real FAISS + SQLite + Python scoring, 5-section Streamlit SaaS UI, and `DRY_RUN`-only simulated email dispatch). Live OpenAI API calls require user-supplied `OPENAI_API_KEY`; live Gmail SMTP is intentionally deferred.

---

## Introduction

**AutoHire AI** expands the existing **Resume Screening RAG Pipeline** into an end-to-end, human-in-the-loop (HITL) recruitment screening and candidate communication platform.

The original baseline project was built as an LLM-powered chatbot assisting hiring managers in searching and comparing resumes using hybrid retrieval methods:

- **Adaptive Retrieval:** Similarity-based retrieval (Generic RAG & RAG Fusion) when given a job description, and exact ID retrieval (`SelfQueryRetriever`) when applicant IDs are supplied.
- **Small-to-Big Retrieval:** Indexing `1024`-character resume chunks (`500`-character overlap) in FAISS for search accuracy, then retrieving full-text resumes by `ID` so the LLM reasons over complete applicant profiles.
- **RAG Fusion:** Splitting complex job descriptions into 3–4 focused sub-queries (`ChatBot.generate_subquestions`) and combining per-query matches using Reciprocal Rank Fusion (RRF).

AutoHire AI preserves and reuses this proven RAG/FAISS core while adding multi-channel ingestion, three LangGraph-coordinated AI agents, deterministic Python scoring, SQLite persistence, a 5-section Recruitment SaaS UI, and auditable bulk communication.

---

## Features: Implemented Status

| Feature | Status | Description |
| :--- | :--- | :--- |
| **RAG & RAG Fusion Chatbot** (`demo/interface.py`) | **Implemented (Baseline)** | Conversational screening over `pdf-resumes.csv` (228 PDFs) or `synthetic-resumes.csv` (1,000 resumes), plus custom `[ID, Resume]` CSV upload |
| **FAISS + HuggingFace Indexer** (`demo/ingest_data.py`) | **Implemented** | Cosine similarity vectorstore (`sentence-transformers/all-MiniLM-L6-v2`) with prebuilt `vectorstore-pdf/` and `vectorstore-synthetic/` |
| **RAGAS Evaluation Suite** (`evaluation/`) | **Implemented** | Benchmarked GPT-4 + RAG Fusion (`0.945` faithfulness, `0.843` context recall, `0.793` context precision) |
| **Stage 2: Multi-Channel Ingestion** | **Implemented** | Google Form CSV + legacy CSV compatibility, in-app Bulk PDF extraction (`pypdf`), and optional public Google Sheets CSV URL |
| **Stage 3: Agent 1 — JD Rubric Extractor** | **Implemented** | Pydantic-validated structured rubric extraction (`must_have_skills`, `nice_to_have_skills`, `min_years_experience`) with HR approval gate |
| **Stage 4: Agent 2 — RAG Screener + Deterministic Scorer** | **Implemented** | Full-pool RAG Fusion evidence extraction + deterministic Python scoring (`50%` skills, `25%` experience, `15%` projects, `10%` education) |
| **Stage 4: Candidate Leaderboard & HITL Decisions** | **Implemented** | Interactive ranked leaderboard, verbatim-quote scorecards, and auditable HR statuses (`ACCEPTED`, `REJECTED`, `ON_HOLD`) in SQLite |
| **Stage 5: Agent 3 — Personalized Communication & Dispatch** | **Implemented (`DRY_RUN`)** | Drafts for `ACCEPTED` / `REJECTED` (strictly skipping `ON_HOLD`), inline HR editing/approval, `DRY_RUN` simulated dispatch, and CSV audit export (`SMTP` intentionally deferred) |
| **Stage 6 & 7: 5-Section Streamlit SaaS UI & Demo Package** | **Implemented** | Full recruitment SaaS dashboard (`app.py`), Offline Demo Mode (deterministic mocks) + Live OpenAI Mode, synthetic 6-candidate dataset, `DEMO_GUIDE.md`, `INTERVIEW_NOTES.md`, and 6-slide presentation |

---

## Architecture Overview

```mermaid
flowchart LR
    Ing["1. Application Ingestion (CSV / Bulk PDF / Sheets)"] --> RAG["FAISS + SQLite Storage"]
    JD["Job Description"] --> A1["Agent 1: JD Rubric Extractor"]
    A1 --> G1{"HR Approves Rubric"}
    G1 --> A2["Agent 2: RAG Screener (RAGRetriever + RAG Fusion)"]
    RAG --> A2
    A2 --> PyScore["Deterministic Python Scorer (50/25/15/10)"]
    PyScore --> LB["3. Candidate Leaderboard"]
    LB --> G2{"HR Decision: ACCEPTED / REJECTED / ON_HOLD"}
    G2 -->|"ACCEPTED / REJECTED"| A3["Agent 3: Personalized Communicator"]
    G2 -->|"ON_HOLD"| Hold["Suppressed (No Email)"]
    A3 --> G3{"HR Approves Drafts"}
    G3 --> Disp["Email Dispatcher (DRY_RUN Default / Optional SMTP)"]
    Disp --> Audit["5. Delivery Audit & CSV Export"]
```

For full architectural, LangGraph, and database details, see [ARCHITECTURE.md](ARCHITECTURE.md) and [DATABASE_SCHEMA.md](DATABASE_SCHEMA.md).

---

## Technology Stack

- **Existing Core:** Python `3.11`, Streamlit, LangChain, OpenAI API, FAISS (`faiss-cpu`), HuggingFace `sentence-transformers/all-MiniLM-L6-v2`, `pypdf`, Pandas, NumPy, `httpx`, `python-dotenv`.
- **Planned Additions:** `langgraph` (multi-agent orchestration & HITL checkpoints), Pydantic v2 (structured outputs), Python stdlib `sqlite3` (9-table persistence), Python stdlib `smtplib` (optional Gmail TLS), `pytest` (verification).

See [TECH_STACK.md](TECH_STACK.md) for version constraints and architectural rationale.

---

## Installation & Environment Setup

```bash
# 1. Clone the repository
git clone https://github.com/Arjun-maurya7/Resume-Screening.git
cd Resume-Screening

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY (keep EMAIL_MODE=DRY_RUN for safe testing)
```

---

## Execution Commands

### Run Existing Baseline Application (Available Now)
```bash
streamlit run demo/interface.py
```
- Default dataset in `.env`: `./data/supplementary-data/pdf-resumes.csv` paired with `./vectorstore-pdf` (`228` resumes).
- Alternative dataset: `./data/main-data/synthetic-resumes.csv` ([GitHub](https://github.com/Arjun-maurya7/Resume-Screening/blob/main/data/main-data/synthetic-resumes.csv)) paired with `./vectorstore-synthetic` (`1,000` resumes).

### Run AutoHire AI Application (5-Section SaaS Dashboard)
```bash
streamlit run app.py
```

### Run Offline Backend Demo (LangGraph Stages 2–5, Zero API Keys Required)
```bash
python -m autohire.graph --demo
```

See [DEMO_GUIDE.md](DEMO_GUIDE.md) for the complete 5–7 minute interview walkthrough, [INTERVIEW_NOTES.md](INTERVIEW_NOTES.md) for technical Q&A, [ARCHITECTURE_DIAGRAM.md](ARCHITECTURE_DIAGRAM.md) for Mermaid diagrams, and [AutoHire_AI_Presentation.md](AutoHire_AI_Presentation.md) for the 6-slide presentation.

---

## Folder Structure

```text
Resume-Screening/
├── demo/                         # EXISTING: Working RAG chatbot & offline PDF scripts
│   ├── interface.py              # Existing Streamlit chat UI
│   ├── retriever.py              # Existing RAGRetriever (RRF) & SelfQueryRetriever
│   ├── llm_agent.py              # Existing ChatBot & RAG Fusion sub-query generator
│   ├── ingest_data.py            # Existing chunker & FAISS cosine indexer
│   ├── chatbot_verbosity.py      # Existing retrieval diagnostics UI
│   └── interactive/              # Offline PDF extraction & FAISS build scripts
├── data/                         # EXISTING: Synthetic resumes, 228 PDFs, 2,277 JDs, RAGAS logs
├── evaluation/                   # EXISTING: RAGAS evaluation & benchmark notebooks
├── preprocessing/                # EXISTING: Data cleaning & indexing notebooks
├── vectorstore*/                 # EXISTING: Prebuilt FAISS indices (default, pdf, synthetic)
├── autohire/                     # PLANNED: Modular AutoHire AI backend package
│   ├── config.py, db.py, schemas.py, scoring.py, email_dispatcher.py, graph.py
│   ├── ingestion/                # CSV, Bulk PDF, and Public Google Sheets ingestors
│   ├── rag/                      # Adapters reusing demo.ingest_data & demo.retriever
│   ├── agents/                   # Agent 1 (Rubric), Agent 2 (Screener), Agent 3 (Communicator)
│   ├── services/                 # Typed service layer consumed by UI
│   └── ui/                       # 5 Streamlit SaaS sections
├── app.py                        # PLANNED: AutoHire AI Streamlit entry point
├── .env.example                  # Environment variable template (no secrets)
├── PRD.md                        # Product Requirements Document
├── DESIGN.md                     # UI/UX Guidelines
├── TECH_STACK.md                 # Technology Stack & Compatibility Plan
├── TASKS.md                      # Sequential Implementation Roadmap (Source of Truth)
├── ARCHITECTURE.md               # System & Agentic Architecture
├── DATABASE_SCHEMA.md            # SQLite 9-Table Schema & DDL
├── API_DOCUMENTATION.md          # Logical Service Interfaces
├── USER_FLOWS.md                 # End-to-End Recruiter Journeys
└── ACCEPTANCE_CRITERIA.md        # Testable Definition of Done (Source of Truth)
```

---

## Development Roadmap

Implementation follows [TASKS.md](TASKS.md) sequentially across 7 stages (~2.5–3 hours total for the initial prototype):
1. **Stage 1:** Dependencies, Config, Pydantic v2 Schemas & SQLite DB Layer
2. **Stage 2:** Multi-Channel Application Ingestion & FAISS Index Adapter
3. **Stage 3:** Agent 1 (JD Rubric Extractor) & Enhanced `AutoHireRAGRetriever`
4. **Stage 4:** Agent 2 (RAG Screener) & Deterministic `50/25/15/10` Python Scorer
5. **Stage 5:** Agent 3 (Communicator), Email Dispatcher (`DRY_RUN` / `SMTP`) & LangGraph
6. **Stage 6:** 5-Section Streamlit Recruitment SaaS UI (`app.py`)
7. **Stage 7:** Automated Verification & Acceptance Sign-Off ([ACCEPTANCE_CRITERIA.md](ACCEPTANCE_CRITERIA.md))

---

## Known Limitations

- **Existing `demo/interface.py`:** File uploader only indexes `[ID, Resume]` CSVs in ephemeral memory (`st.session_state`), conversational history is passed as `[]`, and retrieval is capped at top-5 resumes.
- **PDF Extraction:** Uses `pypdf` text extraction; scanned image-only PDFs without embedded text require OCR (out of scope for initial prototype) and are flagged as unreadable.
- **Email Metadata:** Legacy datasets (`synthetic-resumes.csv`, `pdf-resumes.csv`) lack dedicated `Email` columns; candidates without extractable emails cannot be dispatched until emails are supplied.
- **Data Privacy:** Resumes and JDs are sent to OpenAI API during LLM evaluation; review organizational data policies before uploading real PII.

---

## Contributions & Author

Built by [Arjun Maurya](https://github.com/Arjun-maurya7).  
Feedback, issues, and contributions are welcome via [GitHub Issues](https://github.com/Arjun-maurya7/Resume-Screening/issues).
