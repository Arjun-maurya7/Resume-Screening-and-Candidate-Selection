# Product Requirements Document (PRD): AutoHire AI

> **Document Status:** Planned Expansion Blueprint (Phase 0 Documentation)  
> **Baseline Codebase:** `Resume-Screening` (`demo/interface.py`, `demo/retriever.py`, `demo/llm_agent.py`, `demo/ingest_data.py`)  
> **Target Product:** **AutoHire AI** — Agentic AI-Powered Recruitment Screening & Communication Platform

---

## 1. Product Overview

**AutoHire AI** is an end-to-end, human-in-the-loop (HITL) recruitment screening and candidate communication platform built by expanding the existing **Resume Screening RAG Pipeline**.

### 1.1 Existing Baseline vs. AutoHire AI Expansion

To maintain architectural honesty, this PRD strictly separates **already implemented** features from **planned AutoHire AI capabilities**:

| Capability Area | Current Existing Baseline (`demo/`) | Planned AutoHire AI Expansion (`app.py` + `autohire/`) |
| :--- | :--- | :--- |
| **User Interface** | Single-page Streamlit chat assistant (`demo/interface.py`) | 5-section Recruitment SaaS Dashboard (`Application Ingestion`, `AI Screening`, `Candidate Leaderboard`, `Communication Center`, `Delivery Audit`) |
| **Ingestion** | Single CSV upload (`ID`, `Resume` columns only) + offline `pypdf` script (`demo/interactive/convert_pdf.py`) | Multi-channel ingestion: Google Form / legacy CSV, Bulk PDF upload in-app, and optional public Google Sheets CSV export URL |
| **Candidate Data** | Ephemeral `pd.DataFrame` in `st.session_state` (`ID`, `Resume`) | Normalized SQLite persistence (`autohire.db`) with `Applicant ID`, `Name`, `Email`, `Applied Role`, `Resume Text`, and `Resume Metadata` |
| **JD Understanding** | Free-text query passed directly to `SelfQueryRetriever` | **Agent 1 (`JDRubricExtractor`)**: Pydantic-validated structured rubric extraction with explicit HR approval checkpoint |
| **Screening & Scoring** | Conversational markdown comparison over top-5 retrieved resumes (`RAGRetriever` + `ChatBot`) | **Agent 2 (`RAGCandidateScreener`)** + deterministic Python scoring (`50%` skills, `25%` experience, `15%` projects, `10%` education) with verbatim evidence quotes |
| **Decision Workflow** | None (chat text only; no persistence) | Interactive Candidate Leaderboard with auditable HR status decisions (`ACCEPTED`, `REJECTED`, `ON_HOLD`) |
| **Communication** | None | **Agent 3 (`PersonalizedCommunicator`)** generating personalized drafts for `ACCEPTED` and `REJECTED` candidates (strictly skipping `ON_HOLD`) |
| **Email Dispatch & Audit** | None | Two-mode Email Dispatcher (`DRY_RUN` default + optional Gmail `SMTP`), HR draft approval gate, duplicate protection, and CSV audit export |
| **Orchestration** | Linear LangChain LCEL chain (`SelfQueryRetriever`) | Stateful LangGraph `StateGraph` coordinating 3 LLM agents, deterministic tools, and HITL checkpoints |

---

## 2. Problem Statement

Modern HR teams and technical recruiters face three compounding bottlenecks during high-volume hiring:

1. **Brittle Keyword ATS Filtering:** Legacy applicant tracking systems reject qualified candidates who use alternative phrasing while surfacing keyword-stuffed resumes.
2. **Unstructured AI Chat Limitations:** Our existing `demo/interface.py` RAG chatbot solves semantic matching, but it only returns top-5 conversational summaries in ephemeral memory. Recruiters cannot:
   - Score an entire candidate pool systematically against an approved Job Description (JD) rubric.
   - Audit *why* a candidate scored higher using grounded resume citations and deterministic math.
   - Persist candidate decisions or automate personalized, feedback-rich candidate communication safely.
3. **Manual Communication & Compliance Risk:** Writing individualized acceptance next-steps or constructive rejection emails for dozens of applicants is slow, leading to generic templates, missed replies, or human error—yet fully autonomous AI hiring or unreviewed email blasting creates unacceptable legal and brand risks.

---

## 3. Product Vision

> **Vision Statement:** Empower HR teams to move from raw job applications to auditable, evidence-backed hiring decisions and personalized candidate outreach in minutes—combining RAG Fusion intelligence with deterministic scoring and mandatory human-in-the-loop control.

AutoHire AI transforms an exploratory RAG chatbot into a production-minded **Agentic AI Recruitment Automation Platform** where:
- **LLMs do semantic reasoning and drafting** (rubric extraction, evidence retrieval/verification, personalized email drafting).
- **Deterministic Python does math and enforcement** (weighted 0–100 scoring, duplicate email blocking, persistence, state transitions).
- **Humans hold final authority** (approving JD rubrics, setting `ACCEPTED`/`REJECTED`/`ON_HOLD` statuses, and approving email dispatch).

---

## 4. Target Users & User Roles

### 4.1 Target Personas

1. **Talent Acquisition Specialist / HR Generalist (Primary User)**
   - Ingests candidate applications from Google Form exports, bulk PDF resumes, or shared tracking sheets.
   - Reviews AI-generated scorecards, records hiring statuses, edits/approves personalized emails, and downloads audit logs.
2. **Hiring Manager / Technical Lead**
   - Supplies raw Job Descriptions and refines the extracted `must_have_skills`, `nice_to_have_skills`, and `min_years_experience` rubric before screening runs.
   - Inspects verbatim resume evidence and score breakdowns on the Leaderboard before confirming shortlists.
3. **Compliance / Recruitment Operations Reviewer**
   - Verifies that decisions are human-approved, no candidate was auto-rejected by AI, and email dispatch logs match approved drafts.

### 4.2 User Roles (Single-Workspace Prototype Scope)

| Role | Permissions & Responsibilities in Prototype |
| :--- | :--- |
| **Recruiter / HR Operator** (Active UI User) | Full workflow execution: upload applications, edit/approve JD rubrics, trigger screening, set `ACCEPTED` / `REJECTED` / `ON_HOLD` decisions, edit/approve email drafts, execute `DRY_RUN` or `SMTP` dispatch, export audit CSVs. |
| **System / AI Agents** (Automated Workers) | Strictly advisory and generative: extract structured JD rubrics, retrieve evidence and assess criteria, draft emails. **Prohibited** from finalizing hiring statuses or sending unapproved emails. |

---

## 5. Business Objectives & Success Metrics

### 5.1 Business Objectives
1. **Accelerate Shortlisting:** Reduce initial resume-to-shortlist screening time by >70% compared to manual PDF review while screening 100% of ingested applicants consistently.
2. **Ensure Explainability & Fairness:** Ground every skill match and experience claim in verbatim resume quotes; treat missing skills as *"Unverified in Resume"* rather than proven deficiencies.
3. **Zero Unapproved Outreach:** Guarantee 100% human sign-off prior to any external email dispatch, with `DRY_RUN` enforced as the safe default.
4. **Maximize Reuse of Proven Assets:** Preserve and reuse the existing `RAGRetriever`, Reciprocal Rank Fusion (RRF), `FAISS` cosine vectorstore, `all-MiniLM-L6-v2` embeddings, and `pypdf` extraction rather than rebuilding from scratch.

### 5.2 Key Success Metrics

| Metric | Target | Measurement Method |
| :--- | :--- | :--- |
| **Ingestion Compatibility** | 100% backward compatibility with `[ID, Resume]` CSVs and Google Form CSVs | Automated pytest ingestion suite across `synthetic-resumes.csv`, `pdf-resumes.csv`, and sample Google Form CSVs |
| **Evidence Grounding Rate** | 100% of `matched_skills` and `supporting_evidence` contain non-empty verbatim resume excerpts | Pydantic schema validation + deterministic scorer verification |
| **Scoring Determinism** | 0% score variance for identical structured evidence assessments | Unit tests asserting exact `50/25/15/10` Python arithmetic |
| **HITL Decision Integrity** | 0% autonomous AI `ACCEPTED` or `REJECTED` assignments; 100% persisted in SQLite | Workflow integration tests + DB constraint checks |
| **On-Hold Suppression** | 0 offer or rejection emails drafted or dispatched for `ON_HOLD` candidates | Agent 3 routing tests + DB join verification |
| **Duplicate Dispatch Prevention** | 0 duplicate real `SMTP` deliveries for the same `(application_id, job_id, email_type)` | SQLite partial unique index + dispatcher unit tests |

---

## 6. Core Features

### Stage 1: Application Ingestion (Planned — Built atop `demo/ingest_data.py` & `convert_pdf.py`)
- **F1.1 Google Form & Legacy CSV Upload:** Ingest CSVs with Google Form schemas (`Applicant ID`, `Name`, `Email`, `Role`, `Resume`) as well as existing `demo` CSVs (`ID`, `Resume`).
- **F1.2 Bulk PDF Resume Upload:** Upload multiple `.pdf` files in Streamlit, extract text via `pypdf.PdfReader`, safely skip/flag corrupt or empty PDFs, extract fallback metadata (`Name`, `Email`), and link each PDF to an applicant record.
- **F1.3 Public Google Sheets URL Ingestion (Optional):** Convert standard share URLs (`https://docs.google.com/spreadsheets/d/<ID>/...`) into CSV export URLs without OAuth and feed through the unified ingestion pipeline.
- **F1.4 Unified FAISS Indexing:** Reuse `RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=500)` and `HuggingFaceEmbeddings("sentence-transformers/all-MiniLM-L6-v2")` to build/update the FAISS cosine index and persist structured records in SQLite.

### Stage 2: Autonomous AI Screening & Deterministic Scoring
- **F2.1 Agent 1 — JD Rubric Extractor:** Parses raw Job Descriptions via OpenAI structured outputs (Pydantic) into `job_title`, `must_have_skills`, `nice_to_have_skills`, `min_years_experience`, `required_qualifications`, and `evaluation_criteria`, followed by an HR edit & approval checkpoint.
- **F2.2 Agent 2 — RAG Candidate Screening Agent:** Reuses `RAGRetriever`, RAG Fusion (`ChatBot.generate_subquestions` + RRF), and Small-to-Big retrieval to evaluate each candidate against the approved rubric, returning structured evidence, matched skills, unverified/missing skills, experience assessment, project relevance, education assessment, and explanation.
- **F2.3 Deterministic Python Scoring Engine:** Computes final 0–100 candidate scores in Python using fixed weights:
  - Technical Skill Match: **50%**
  - Relevant Experience: **25%**
  - Project Relevance: **15%**
  - Education & Qualifications: **10%**

### Stage 3: Candidate Leaderboard & Human-in-the-Loop Decisions
- **F3.1 Interactive Leaderboard:** Displays all screened candidates sorted by deterministic score with filtering by status, minimum score, and skill match.
- **F3.2 Evidence Scorecard:** Shows weighted sub-scores, matched skills, unverified skills, verbatim resume evidence excerpts, AI rationale, and advisory recommendation.
- **F3.3 Auditable HR Decisions:** HR explicitly sets `ACCEPTED`, `REJECTED`, or `ON_HOLD` with optional rationale. All status transitions are logged in SQLite with timestamps.

### Stage 4: Personalized Communication & Bulk Dispatch
- **F4.1 Agent 3 — Personalized Communication Agent:** Drafts congratulatory next-steps emails for `ACCEPTED` candidates (citing strengths) and respectful rejection emails with constructive skill-gap feedback for `REJECTED` candidates. Strictly skips `ON_HOLD` and `PENDING_REVIEW`.
- **F4.2 Communication Action Center:** HR previews, edits, approves, or discards each draft before bulk dispatch.
- **F4.3 Two-Mode Email Dispatcher & Audit:**
  - **Mode 1 (`DRY_RUN`, Default):** Simulates sending, generates timestamps, logs outcomes, and marks logs explicitly as simulated.
  - **Mode 2 (`SMTP`, Optional):** Uses Gmail SMTP via environment variables (`SMTP_HOST`, `SMTP_PORT`, `SMTP_EMAIL`, `SMTP_PASSWORD`) to send approved drafts only, blocking duplicate sends.
- **F4.4 Delivery Audit & CSV Export:** Displays filterable dispatch logs and exports a complete Delivery Audit CSV report.

---

## 7. Functional Requirements

### 7.1 Ingestion (`FR-ING`)
- **FR-ING-01:** System shall parse uploaded CSV files containing either `[ID, Resume]` or `[Applicant ID, Name, Email, Role, Resume]` (with flexible column header aliasing).
- **FR-ING-02:** System shall auto-generate deterministic unique `external_applicant_id` values when an uploaded CSV or PDF batch omits IDs.
- **FR-ING-03:** System shall accept multiple `.pdf` files in a single upload, extract text per page using `pypdf`, and associate filename/metadata with the applicant record.
- **FR-ING-04:** System shall isolate unreadable, encrypted, or empty PDFs, warn the user per file, and continue processing valid files without crashing.
- **FR-ING-05:** System shall convert valid public Google Sheets URLs into `/export?format=csv` URLs (preserving `gid` if present) and ingest the resulting CSV without OAuth.
- **FR-ING-06:** System shall store normalized candidate and application rows in SQLite and index resume chunks in FAISS with `ID` metadata preserved.

### 7.2 Screening & Scoring (`FR-SCR`)
- **FR-SCR-01:** Agent 1 shall extract a Pydantic-validated `JDRubric` from raw JD text using OpenAI structured outputs.
- **FR-SCR-02:** System shall block screening execution until HR explicitly approves a rubric (`approval_status = 'APPROVED'`).
- **FR-SCR-03:** Agent 2 shall retrieve candidate evidence using existing `RAGRetriever` (supporting both `Generic RAG` and `RAG Fusion` RRF modes) and Small-to-Big full-resume context.
- **FR-SCR-04:** Agent 2 shall evaluate every candidate across the entire target applicant pool (removing the legacy top-5 global cap for batch screening).
- **FR-SCR-05:** Every matched skill returned by Agent 2 shall include a verbatim quote from the candidate's resume text; claims without quotes shall not earn skill points.
- **FR-SCR-06:** Missing skills shall be recorded as unverified against the resume and never phrased as definitive proof of incompetence.
- **FR-SCR-07:** Final numerical scores (`0.00–100.00`) shall be calculated solely by Python using the `50% / 25% / 15% / 10%` weighting model.
- **FR-SCR-08:** Screening results, sub-scores, and evidence payloads shall be persisted in SQLite keyed by `(application_id, rubric_id)`.

### 7.3 Leaderboard & Human-in-the-Loop (`FR-HITL`)
- **FR-HITL-01:** Leaderboard shall rank candidates by `total_score` descending by default and support sorting/filtering by status and search text.
- **FR-HITL-02:** Recruiters shall be able to inspect complete scorecards including 4-dimension breakdown, matched/missing skills, and verbatim resume quotes.
- **FR-HITL-03:** Newly screened candidates shall default to `PENDING_REVIEW`; AI agents shall never write `ACCEPTED` or `REJECTED`.
- **FR-HITL-04:** Recruiters shall explicitly choose `ACCEPTED`, `REJECTED`, or `ON_HOLD` and persist the decision to SQLite.
- **FR-HITL-05:** Every status transition shall create an immutable audit entry recording `previous_status`, `decision_status`, `decided_by`, `decision_reason`, and `decided_at`.

### 7.4 Communication & Dispatch (`FR-COM`, `FR-AUD`)
- **FR-COM-01:** Agent 3 shall generate offer/next-steps drafts exclusively for `ACCEPTED` candidates and constructive rejection drafts exclusively for `REJECTED` candidates.
- **FR-COM-02:** `ON_HOLD` and `PENDING_REVIEW` candidates shall never have offer or rejection drafts generated or dispatched.
- **FR-COM-03:** Recruiters shall be able to preview, edit subject/body, approve, or discard each draft before dispatch.
- **FR-COM-04:** Dispatcher shall default to `DRY_RUN` mode unless explicitly switched to `SMTP` with valid credentials configured in `.env`.
- **FR-COM-05:** Unapproved or discarded drafts (`approval_status != 'APPROVED'`) shall be rejected by the dispatcher.
- **FR-COM-06:** Real `SMTP` mode shall prevent duplicate sends for the same `(application_id, job_id, email_type)` already logged as `SENT`.
- **FR-COM-07:** SMTP connection or authentication errors shall be caught per recipient, logged as `FAILED`, and surfaced in the UI without losing prior logs.
- **FR-AUD-01:** Delivery Audit view shall list all `DRY_RUN` and `SMTP` dispatch records with explicit `SIMULATED_SENT` vs `SENT` indicators.
- **FR-AUD-02:** Recruiters shall be able to export the Delivery Audit log as a UTF-8 CSV file.

---

## 8. Non-Functional Requirements

| Category | Requirement |
| :--- | :--- |
| **Determinism & Auditability** | Scoring arithmetic must be 100% deterministic in Python; all rubric approvals, HR decisions, email edits, and dispatches must carry ISO-8601 UTC timestamps. |
| **Security & Privacy** | No hardcoded API keys or SMTP credentials; `.env` excluded from Git via `.gitignore`; optional PII warning displayed before transmitting resumes to OpenAI API. |
| **Reliability & Error Isolation** | Single-file PDF failures, single-candidate LLM JSON errors, or single-recipient SMTP failures must never abort batch processing for remaining candidates. |
| **Performance** | Batch ingestion of 200 resumes should index via local `all-MiniLM-L6-v2` on CPU in <45 seconds (matching baseline `demo/interactive/ingest_data.py` behavior); UI renders cached SQLite state instantaneously without re-running OpenAI validation on every Streamlit rerun. |
| **Portability & Reuse** | Runs locally on Windows/macOS/Linux with Python 3.11 and Docker (`Dockerfile` port `7860`); preserves existing `demo/interface.py` entrypoint untouched. |
| **Maintainability** | Clean separation between UI (`autohire/ui/`), orchestration (`autohire/graph.py`), agents (`autohire/agents/`), deterministic tools (`autohire/scoring.py`, `autohire/email_dispatcher.py`), and storage (`autohire/db.py`). |

---

## 9. Scope & Out-of-Scope Features

### 9.1 In-Scope (AutoHire AI Prototype & Expansion)
- Unified multi-source ingestion (Google Form CSV, legacy `[ID, Resume]` CSV, bulk PDF upload, optional public Google Sheets URL).
- Agentic LangGraph orchestration of 3 LLM agents + deterministic Python tools.
- Weighted deterministic scoring (`50/25/15/10`) grounded in RAG/RAG Fusion retrieval.
- SQLite persistence for candidates, applications, JDs, rubrics, screening results, decision history, drafts, dispatch logs, and workflow runs.
- 5-section Streamlit Recruitment SaaS dashboard.
- Safe `DRY_RUN` bulk email simulation + optional Gmail `SMTP` dispatch with CSV audit export.

### 9.2 Out-of-Scope (Explicitly Deferred)
- OAuth 2.0 integration with Google Workspace, Workday, Greenhouse, Lever, or BambooHR.
- Autonomous hiring or auto-rejection without human review.
- Multi-tenant authentication, SSO, or enterprise role-based access control (RBAC) server.
- OCR pipeline (Tesseract/Vision) for scanned image-only PDFs (only selectable text PDFs supported via `pypdf`).
- Automated interview calendar scheduling, video screening, or candidate self-service portal.
- Separate production REST microservice deployment (logical service interfaces are documented in [API_DOCUMENTATION.md](file:///c:/Users/arjun/OneDrive/Desktop/Internship/Resume-Screening/API_DOCUMENTATION.md) for future FastAPI wrapping).

---

## 10. Product Limitations & Ethical AI Guardrails

1. **Text-Only PDF Extraction:** Scanned image PDFs without embedded text yield empty strings in `pypdf`; AutoHire AI flags them as unreadable rather than silently scoring empty profiles.
2. **Missing Metadata in Legacy Datasets:** Existing datasets (`synthetic-resumes.csv`, `pdf-resumes.csv`) contain `ID` and `Resume` columns without dedicated `Email` or `Name` columns; ingestion extracts best-effort emails/names via regex when missing and flags candidates lacking an email address before dispatch.
3. **LLM Bias & Hallucination Mitigation:**
   - LLMs are forbidden from inventing final numerical scores.
   - Verbatim evidence quotes are required for matched skills.
   - Unmatched skills are labeled *"Unverified in Resume"* to prevent false negative assertions.
4. **Data Transmission Notice:** Resume text and JD text are sent to the configured OpenAI API model during screening and drafting; organizations handling sensitive PII must ensure OpenAI enterprise/API data-handling compliance.
5. **Gmail SMTP Rate Limits:** Standard Gmail accounts enforce daily sending caps and require App Passwords when 2FA is enabled; `DRY_RUN` remains the default mode for safe demonstrations.
