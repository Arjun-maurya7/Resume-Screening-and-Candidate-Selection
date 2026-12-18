# Development Roadmap (`TASKS.md`): AutoHire AI

> **Single Source of Truth for Implementation Order.**  
> **Target Time Budget:** ~2.5–3 hours (175 minutes) for a solo developer building the working end-to-end AutoHire AI prototype.  
> **Prioritization Rule:** Core end-to-end flow (CSV + Bulk PDF → Rubric Approval → RAG Screening + Deterministic Scoring → Leaderboard + HITL Decisions → Agent 3 Drafts → `DRY_RUN` Dispatch & CSV Audit) is prioritized first. Optional integrations (Public Google Sheets URL and Live Gmail `SMTP`) sit cleanly behind modular interfaces without blocking core delivery.

---

## Stage Overview

| Stage | Focus | Est. Time | Priority | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1** | Dependencies, Config, Schemas & SQLite DB Layer | 20 min | Core P0 | **[x] Completed** |
| **Stage 2** | Application Ingestion (CSV, Bulk PDF, Optional Sheets) & FAISS Indexer | 25 min | Core P0 (Sheets P1) | **[x] Completed** |
| **Stage 3** | Agent 1 (JD Rubric Extractor) & Enhanced `AutoHireRAGRetriever` | 25 min | Core P0 | **[x] Completed** |
| **Stage 4** | Agent 2 (RAG Screener) & Deterministic Python Scoring Engine | 30 min | Core P0 | **[x] Completed** |
| **Stage 5** | Agent 3 (Communicator), Email Dispatcher (`DRY_RUN` / `SMTP`*) & LangGraph | 25 min | Core P0 (`DRY_RUN` complete; live `SMTP` deferred) | **[x] Completed (`DRY_RUN`)** |
| **Stage 6** | 5-Section Streamlit SaaS UI & End-to-End Integration (`app.py`) | 35 min | Core P0 | **[x] Completed** |
| **Stage 7** | Demo Readiness, Presentation Package & Automated Verification | 15 min | Core P0 | **[x] Completed** |
| **Total** | | **175 min (~2h 55m)** | | |

---

## [x] Stage 1: Dependencies, Config, Pydantic Schemas & SQLite DB Layer (20 min — Completed)

- **Objective:** Establish the `autohire/` package skeleton, upgrade LangChain/Pydantic/LangGraph dependencies cleanly, configure `.env` loading, define Pydantic v2 contracts, and initialize the 9-table SQLite database.
- **Dependencies:** None (starting stage).
- **Required Implementation:**
  1. Update `requirements.txt` to add `langgraph>=0.2.20,<0.3.0`, `pytest>=8.0.0`, and align `pydantic>=2.7,<3.0`, `langchain>=0.2.16,<0.4`, `langchain-core>=0.2.38,<0.4`, `langchain-community>=0.2.16,<0.4`, `langchain-openai>=0.1.23,<0.3`, `openai>=1.40.0`. Verify `demo/interface.py` still imports cleanly.
  2. Add `.gitignore` (excluding `.env`, `*.db`, `__pycache__/`, `vectorstore-autohire/`).
  3. Implement `autohire/config.py` reading `.env` defaults (`OPENAI_API_KEY`, `OPENAI_MODEL`, `EMAIL_MODE=DRY_RUN`, `SQLITE_DB_PATH`, `SMTP_*`).
  4. Implement `autohire/schemas.py` with Pydantic v2 models (`ApplicantRecord`, `JDRubric`, `SkillEvidence`, `CandidateEvidenceAssessment`, `CandidateScorecard`, `EmailDraftSchema`, `DispatchResult`).
  5. Implement `autohire/db.py` executing the exact 9-table DDL from `DATABASE_SCHEMA.md` with `PRAGMA foreign_keys = ON` and repository CRUD/transaction helpers.
- **Files Expected to Change / Create:**
  - Create: `.gitignore`, `autohire/__init__.py`, `autohire/config.py`, `autohire/schemas.py`, `autohire/db.py`, `tests/test_db.py`
  - Modify: `requirements.txt`
  - Untouched: `demo/*`
- **Testing Requirements:** `pytest tests/test_db.py` verifying all 9 tables, foreign key cascades, `idx_active_decision` uniqueness, and `idx_prevent_duplicate_smtp` partial unique index.
- **Completion Criteria:** Database initializes cleanly on empty path; Pydantic schemas validate sample JSON payloads; satisfies `AC-NFR-01` and `AC-NFR-02`.
- **Status:** **[x] Completed** (also added `autohire/compat.py` legacy LangChain alias bridge; verified 6/6 tests in `tests/test_db.py`).

---

## [x] Stage 2: Application Ingestion & FAISS Indexing Adapter (25 min — Completed)

- **Objective:** Build unified CSV (Google Form + legacy `[ID, Resume]`), Bulk PDF, and optional Public Google Sheets ingestion into SQLite + FAISS while reusing `demo/ingest_data.py`.
- **Dependencies:** Stage 1 (`autohire/schemas.py`, `autohire/db.py`).
- **Required Implementation:**
  1. `autohire/ingestion/pdf_ingestor.py`: Extract text from multiple `.pdf` byte streams using `pypdf.PdfReader`, catch corrupt/encrypted/empty PDFs per file without aborting batch, and extract fallback Name/Email via regex.
  2. `autohire/ingestion/csv_ingestor.py`: Parse Google Form CSVs (`Applicant ID`, `Name`, `Email`, `Role`, `Resume`) and legacy `demo` CSVs (`ID`, `Resume`) with deterministic fallback IDs.
  3. `autohire/ingestion/sheets_ingestor.py` *(Modular P1)*: Convert public Google Sheets URLs into `/export?format=csv` URLs and fetch via `httpx` (10s timeout), rejecting HTML auth walls cleanly.
  4. `autohire/ingestion/pipeline.py`: Persist normalized `candidates` + `applications` in SQLite (no duplicate candidate rows).
  5. `autohire/rag/indexer.py`: Reuse `demo.ingest_data.ingest(df, "Resume", embedding_model)` and persist/update FAISS index at `AUTOHIRE_FAISS_PATH`.
- **Files Expected to Change / Create:**
  - Create: `autohire/ingestion/__init__.py`, `autohire/ingestion/pdf_ingestor.py`, `autohire/ingestion/csv_ingestor.py`, `autohire/ingestion/sheets_ingestor.py`, `autohire/ingestion/pipeline.py`, `autohire/rag/__init__.py`, `autohire/rag/indexer.py`, `tests/test_ingestion.py`
- **Testing Requirements:** `pytest tests/test_ingestion.py` testing: (a) `data/main-data/synthetic-resumes.csv` subset, (b) Google Form CSV, (c) multi-PDF batch including a mocked/empty corrupt PDF, (d) Google Sheets URL rewriting + mocked HTTP 403/200, and (e) FAISS index chunk `ID` association.
- **Completion Criteria:** Satisfies `AC-ING-01` through `AC-ING-07`.
- **Status:** **[x] Completed** (7/7 tests passing in `tests/test_ingestion.py`).

---

## [x] Stage 3: Agent 1 (JD Rubric Extractor) & Enhanced RAG Retriever Adapter (25 min — Completed)

- **Objective:** Implement Agent 1 with Pydantic structured output + HR approval persistence, and wrap `demo/retriever.py` to support pool-wide RAG / RAG Fusion evidence retrieval.
- **Dependencies:** Stage 1, Stage 2.
- **Required Implementation:**
  1. `autohire/agents/jd_extractor.py`: LLM Agent 1 using `ChatOpenAI(...).with_structured_output(JDRubric)` to extract `job_title`, `must_have_skills`, `nice_to_have_skills`, `min_years_experience`, `required_qualifications`, `evaluation_criteria`.
  2. Rubric approval repository methods in `autohire/db.py` / `autohire/services/rubric_service.py` enforcing `DRAFT -> APPROVED` transition.
  3. `autohire/rag/retriever_adapter.py`: Subclass `demo.retriever.RAGRetriever`, reuse `demo.llm_agent.ChatBot.generate_subquestions` (fixing single/double newline parsing), fix chunk-score overwrite bug, and retrieve top chunks + Small-to-Big full resume text per candidate across the entire pool.
- **Files Expected to Change / Create:**
  - Create: `autohire/agents/__init__.py`, `autohire/agents/jd_extractor.py`, `autohire/rag/retriever_adapter.py`, `autohire/services/__init__.py`, `autohire/services/rubric_service.py`, `tests/test_rubric_and_retriever.py`
- **Testing Requirements:** Unit test mocking `ChatOpenAI` for `JDRubric` validation + approval state gate; unit test verifying `AutoHireRAGRetriever` RRF ranking preserves multi-chunk candidate scores without dropping candidates past `k=5`.
- **Completion Criteria:** Satisfies `AC-RUB-01` through `AC-RUB-04` and `AC-SCR-01`.
- **Status:** **[x] Completed** (6/6 tests passing in `tests/test_rubric_and_retriever.py`; end-to-end Stage 2 → Stage 3 integration verified in `tests/test_stage2_stage3_integration.py`).

---

## [x] Stage 4: Agent 2 (RAG Candidate Screener) & Deterministic Scoring Engine (30 min — Completed)

- **Objective:** Implement evidence-grounded RAG screening (Agent 2) and the pure Python 50/25/15/10 deterministic scoring engine.
- **Dependencies:** Stage 2, Stage 3.
- **Required Implementation:**
  1. `autohire/scoring.py`: Implement exact weighted scoring (`50%` technical skills, `25%` relevant experience, `15%` project relevance, `10%` education/qualifications), verifying non-empty verbatim quotes before awarding skill/project points and labeling unmatched skills `"Unverified in Resume"`.
  2. `autohire/agents/candidate_screener.py`: Agent 2 evaluating each applicant against approved `JDRubric` using retrieved chunks + full resume text and emitting `CandidateEvidenceAssessment` (never computing final 0–100 numbers in the LLM).
  3. `autohire/services/screening_service.py` & `autohire/services/decision_service.py`: Batch screening runner with per-candidate error isolation, SQLite persistence in `screening_results`, Leaderboard query builder, and auditable HR decision persistence (`ACCEPTED`, `REJECTED`, `ON_HOLD`).
- **Files Expected to Change / Create:**
  - Create: `autohire/scoring.py`, `autohire/agents/candidate_screener.py`, `autohire/services/screening_service.py`, `autohire/services/decision_service.py`, `tests/test_scoring.py`, `tests/test_decisions.py`
- **Testing Requirements:** `pytest` verifying exact arithmetic across edge cases (empty nice-to-have skills, unquoted skill claims rejected, zero experience, 100% repeatability), plus decision persistence & immutable history log tests.
- **Completion Criteria:** Satisfies `AC-SCR-02` through `AC-SCR-07` and `AC-HITL-01` through `AC-HITL-06`.
- **Status:** **[x] Completed** (verified in `tests/test_scoring.py` and `tests/test_decisions.py`).

---

## [x] Stage 5: Agent 3, Email Dispatcher (`DRY_RUN` + `SMTP`) & LangGraph Workflow (25 min — Completed for `DRY_RUN`)

- **Objective:** Build personalized outreach drafting (Agent 3), safe `DRY_RUN` / optional Gmail `SMTP` dispatch with duplicate guard, CSV audit export, and LangGraph `StateGraph` orchestration.
- **Dependencies:** Stage 4.
- **Required Implementation:**
  1. `autohire/agents/communicator.py`: Agent 3 generating `OFFER_NEXT_STEPS` (`ACCEPTED`) and constructive `REJECTION_FEEDBACK` (`REJECTED`), strictly skipping `ON_HOLD` and `PENDING_REVIEW`.
  2. `autohire/email_dispatcher.py`: Enforces `DRY_RUN` default, requires `approval_status == 'APPROVED'`, re-verifies candidate is not `ON_HOLD`, blocks duplicate SMTP `SENT` records, handles Gmail TLS SMTP errors gracefully, and writes `email_dispatch_logs`.
  3. `autohire/services/communication_service.py` & `autohire/services/audit_service.py`: Draft editing/approval and UTF-8 Delivery Audit CSV serialization.
  4. `autohire/graph.py`: LangGraph `StateGraph` tying ingestion → Agent 1 → HITL checkpoint → Agent 2 + scorer → HITL leaderboard → conditional `ON_HOLD` skip → Agent 3 → HITL draft approval → dispatcher → audit, persisted in `workflow_executions`.
- **Files Expected to Change / Create:**
  - Create: `autohire/agents/communicator.py`, `autohire/email_dispatcher.py`, `autohire/services/communication_service.py`, `autohire/services/audit_service.py`, `autohire/graph.py`, `tests/test_communication_and_dispatch.py`, `tests/test_graph.py`
- **Testing Requirements:** `pytest` proving: (a) `ON_HOLD` receives 0 drafts/emails, (b) unapproved draft is blocked by dispatcher, (c) duplicate real `SMTP` send is blocked as `BLOCKED_DUPLICATE`, (d) `DRY_RUN` logs `SIMULATED_SENT` and produces valid CSV bytes, and (e) mocked `smtplib.SMTP` error logs `FAILED` gracefully.
- **Completion Criteria:** Satisfies `AC-COM-01` through `AC-COM-06`, `AC-DSP-01` through `AC-DSP-04`, `AC-DSP-06`, and `AC-AUD-01` through `AC-AUD-04`.
- **Status:** **[x] Completed (`DRY_RUN` workflow)** — Verified in `tests/test_communication_and_dispatch.py` and `tests/test_graph.py`. Optional live Gmail `SMTP` transport (`AC-DSP-05`, `AC-DSP-07`) intentionally deferred per sprint scope (`NotImplementedError` raised when `delivery_mode="SMTP"`).

---

## [x] Stage 6: 5-Section Streamlit Recruitment SaaS UI (`app.py`) (35 min — Completed)

- **Objective:** Build the clean, responsive 5-section Streamlit application reusing the dark-slate/teal styling and cached embedding pattern from `demo/interface.py`.
- **Dependencies:** Stages 1–5.
- **Required Implementation:**
  1. `app.py`: Page setup, cached `HuggingFaceEmbeddings` (`@st.cache_resource`), cached OpenAI key validation (only on key change), persistent sidebar control panel, top KPI strip, and 5-section navigation.
  2. `autohire/ui/tab_ingestion.py`: CSV / Bulk PDF / Optional Google Sheets sub-tabs, preview table, missing-email flags, FAISS build progress bar.
  3. `autohire/ui/tab_screening.py`: JD entry/sample picker, Agent 1 extract & interactive rubric editor/approval gate, Agent 2 batch screening runner with progress bar.
  4. `autohire/ui/tab_leaderboard.py`: Ranked table + filters, detailed 50/25/15/10 Scorecard with verbatim quotes, and explicit `ACCEPTED` / `REJECTED` / `ON_HOLD` HR decision form.
  5. `autohire/ui/tab_communication.py`: Eligibility summary (`ON_HOLD` skipped notice), Agent 3 draft generator, inline subject/body editor, Approve/Discard controls, `DRY_RUN` vs `SMTP` selector, confirmation checkbox, bulk dispatch progress.
  6. `autohire/ui/tab_audit.py`: Dispatch audit table, HR decision history table, and "Download Delivery Audit CSV" button.
- **Files Expected to Change / Create:**
  - Create: `app.py`, `autohire/ui/__init__.py`, `autohire/ui/tab_ingestion.py`, `autohire/ui/tab_screening.py`, `autohire/ui/tab_leaderboard.py`, `autohire/ui/tab_communication.py`, `autohire/ui/tab_audit.py`
- **Testing Requirements:** Smoke import test verifying Streamlit UI modules compile and bind cleanly without executing live API calls on import; manual UI walkthrough across all 5 sections.
- **Completion Criteria:** All 5 sections functional end-to-end; existing `streamlit run demo/interface.py` remains unbroken.
- **Status:** **[x] Completed** (`app.py` + `autohire/ui/*` implemented cleanly over existing services; `DRY_RUN`-only UI with zero SMTP exposure; 3/3 `tests/test_ui_apptest.py` passing + live `streamlit run app.py` HTTP 200 verified).

---

## [x] Stage 7: Demo Readiness, Interview Package & Verification (15 min — Completed)

- **Objective:** Validate all Acceptance Criteria end-to-end, fix edge cases, and confirm documentation/deployment readiness.
- **Dependencies:** Stage 6.
- **Required Implementation:**
  1. Run full `pytest` suite across all unit & integration tests.
  2. Execute a live end-to-end `DRY_RUN` walkthrough using sample resumes (`data/supplementary-data/pdf-resumes/` + sample CSV with emails) and verify exported Delivery Audit CSV.
  3. Verify `Dockerfile` or local `streamlit run app.py` startup command and update `README.md` status badges if needed once implementation finishes.
- **Files Expected to Change / Create:**
  - Modify as needed for bug fixes: `autohire/**`, `tests/**`, `Dockerfile` (update CMD only if switching default container entrypoint, or document both).
- **Testing Requirements:** 100% pass rate on `pytest`; every checkbox in `ACCEPTANCE_CRITERIA.md` verified.
- **Completion Criteria:** Prototype passes full Definition of Done in `ACCEPTANCE_CRITERIA.md`.
- **Status:** **[x] Completed** — Created synthetic demo assets (`autohire/demo_assets/*`), `DEMO_GUIDE.md`, `INTERVIEW_NOTES.md`, `ARCHITECTURE_DIAGRAM.md`, `AutoHire_AI_Presentation.md`, and `tests/test_demo_readiness.py` (4/4 passing). Note: `DRY_RUN` email simulation verified; live Gmail SMTP and live paid OpenAI API runs are intentionally deferred/unverified in automated offline tests.
