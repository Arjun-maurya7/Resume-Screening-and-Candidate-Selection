# Service & API Documentation (`API_DOCUMENTATION.md`): AutoHire AI

> **Document Status:** Planned Expansion Blueprint (Phase 0 Documentation)  
> **Architecture Note:** AutoHire AI runs inside Streamlit (`app.py`) using typed Python service modules (`autohire/services/`) without a separate FastAPI HTTP server in the initial prototype. This document separates **Current Existing Functions (`demo/`)** from **Proposed AutoHire AI Logical Service Interfaces** (which can later be exposed 1:1 as FastAPI REST endpoints).

---

## 1. Current Existing Internal Interfaces (`demo/` Baseline)

These functions/classes exist today in the repository and **should be reused rather than rewritten**:

| Module & Symbol | Signature | Current Behavior | Limitations |
| :--- | :--- | :--- | :--- |
| `demo/ingest_data.py` → `ingest` | `ingest(df: pd.DataFrame, content_column: str, embedding_model) -> FAISS` | Splits text (`1024/500`) via `DataFrameLoader`, builds in-memory cosine FAISS vectorstore. | Does not persist index to disk; no SQLite storage. |
| `demo/retriever.py` → `RAGRetriever` | `retrieve_id_and_rerank(subquestion_list: list) -> dict[str, float]` | Queries `similarity_search_with_score` (`k=5` hardcoded) and merges via RRF (`k=50`). | `k=5` chunks causes candidate collisions; dict comprehension overwrites scores. |
| `demo/retriever.py` → `RAGRetriever` | `retrieve_documents_with_id(doc_id_with_score: dict, threshold=5) -> list[str]` | Small-to-Big lookup returning `"Applicant ID {id}\n{resume}"` strings. | Capped at `threshold=5`. |
| `demo/retriever.py` → `SelfQueryRetriever` | `retrieve_docs(question: str, llm, rag_mode: str) -> list[str] \| str` | OpenAI function-calling router (`retrieve_applicant_id`, `retrieve_applicant_jd`). | Returns `str` when no tool fires; bare `except: return []` in ID lookup. |
| `demo/llm_agent.py` → `ChatBot` | `generate_subquestions(question: str) -> list[str]` | One-shot prompt decomposing a JD into 3–4 sub-queries. | Splits strictly on `"\n\n"`. |
| `demo/llm_agent.py` → `ChatBot` | `generate_message_stream(question, docs, history, prompt_cls)` | Streams conversational markdown evaluation. | Unstructured prose; no Pydantic scorecards. |

---

## 2. Proposed Logical Service Interfaces (`autohire/services/`)

All proposed services accept and return Pydantic v2 models (`autohire/schemas.py`) and persist state via `autohire/db.py`.

### 2.1 Application Ingestion (`IngestionService`)

#### `ingest_csv(file_bytes: bytes, filename: str, job_id: int | None = None, column_map: dict | None = None) -> IngestionReport`
- **Purpose:** Ingest Google Form CSVs (`Applicant ID`, `Name`, `Email`, `Role`, `Resume`) or legacy baseline CSVs (`ID`, `Resume`).
- **Validation Rules:**
  - `Resume` column (or mapped alias) must exist and have non-empty text (`>= 20` chars) after stripping.
  - Missing `Applicant ID` / `ID` triggers deterministic auto-ID (`CSV-<sha8>`).
  - Duplicate `(candidate_id, resume_sha256)` rows are skipped cleanly rather than crashing.
- **Output (`IngestionReport`):** `total_rows`, `ingested_count`, `skipped_duplicates`, `missing_email_count`, `warnings: list[str]`, `records: list[ApplicantRecord]`.
- **Errors:** `CsvSchemaError` (missing Resume column), `CsvParseError` (malformed UTF-8/CSV).

#### `ingest_bulk_pdfs(files: list[tuple[str, bytes]], applied_role: str | None = None, job_id: int | None = None) -> IngestionReport`
- **Purpose:** Process multiple uploaded `.pdf` files, extract text, derive fallback metadata, and store structured `ApplicantRecord` items.
- **Errors:** Per-file `PdfExtractionError` (corrupt/encrypted/empty `<30` chars) is captured into `IngestionReport.warnings` without aborting valid PDFs.

#### `ingest_google_sheet(sheet_url: str, job_id: int | None = None) -> IngestionReport` *(Optional Stretch)*
- **Purpose:** Convert public Google Sheets URL (`https://docs.google.com/spreadsheets/d/<SHEET_ID>/...`) into `https://docs.google.com/spreadsheets/d/<SHEET_ID>/export?format=csv` (retaining `gid` if present) and stream through `ingest_csv()`.
- **Validation & Errors:** `InvalidGoogleSheetUrlError` (non-`docs.google.com` or missing `/d/<id>`), `SheetAccessError` (HTTP 401/403/404 or HTML login redirect instead of CSV), `httpx.TimeoutException` (10s timeout).

---

### 2.2 Resume Parsing & Metadata Extraction (`ResumeParser`)

#### `parse_pdf_resume(filename: str, pdf_bytes: bytes) -> ParsedResume`
- **Inputs:** `filename: str`, `pdf_bytes: bytes`.
- **Behavior:** Reads pages via `pypdf.PdfReader(io.BytesIO(pdf_bytes))`, concatenates extracted page text, counts pages, computes `resume_sha256`.
- **Output (`ParsedResume`):** `text`, `page_count`, `sha256`, `warnings`.
- **Errors:** Raises `EmptyPdfTextError` when extracted text is empty/whitespace-only (e.g., scanned image PDF).

#### `extract_applicant_metadata(resume_text: str, filename: str | None = None) -> ExtractedMetadata`
- **Behavior:** Deterministic regex extraction for email (`[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}`), phone, and best-effort name fallback from first non-empty line or PDF filename when CSV lacks `Name`/`Email`.

---

### 2.3 JD Rubric Extraction & Approval (`RubricService`)

#### `extract_jd_rubric(job_title: str | None, raw_description: str, llm_config: LLMConfig) -> JDRubricRecord`
- **Purpose:** Invokes **Agent 1 (`JDRubricExtractor`)** using OpenAI `.with_structured_output(JDRubric)`.
- **Input Validation:** `raw_description` must be non-empty (`>= 30` chars).
- **Output (`JDRubric`):**
  - `job_title: str`
  - `must_have_skills: list[str]` (non-empty)
  - `nice_to_have_skills: list[str]`
  - `min_years_experience: float >= 0`
  - `required_qualifications: list[str]`
  - `evaluation_criteria: list[str]`
- **Errors:** `ValidationError` (Pydantic schema failure), `OpenAIServiceError` (missing/invalid API key, rate limit).

#### `approve_jd_rubric(rubric_id: int, edited_rubric: JDRubric, approved_by: str = "hr_recruiter") -> JDRubricRecord`
- **Purpose:** Persists HR edits and flips `approval_status` to `'APPROVED'` (marking prior active versions `'SUPERSEDED'`).
- **Errors:** `RubricNotFoundError`.

---

### 2.4 Candidate Screening (`ScreeningService`)

#### `run_rag_screening(job_id: int, rubric_id: int, rag_mode: Literal["Generic RAG", "RAG Fusion"], application_ids: list[int] | None = None, progress_cb: Callable | None = None) -> ScreeningBatchSummary`
- **Preconditions:** `rubric.approval_status == 'APPROVED'`; at least one application indexed in FAISS.
- **Behavior:**
  1. Uses `AutoHireRAGRetriever` (subclassing `demo.retriever.RAGRetriever`) to run single-query (`Generic RAG`) or multi-subquery (`RAG Fusion` via `ChatBot.generate_subquestions` + RRF).
  2. For each candidate, supplies full resume text + top retrieved FAISS chunks to **Agent 2 (`RAGCandidateScreener`)**.
  3. Passes Agent 2's `CandidateEvidenceAssessment` to `calculate_candidate_score()`.
  4. Saves `screening_results` row in SQLite.
- **Errors:** `RubricNotApprovedError` (400-equivalent), per-candidate `CandidateScreeningError` recorded in summary without crashing batch.

---

### 2.5 Deterministic Candidate Scoring (`ScoringService`)

#### `calculate_candidate_score(rubric: JDRubric, assessment: CandidateEvidenceAssessment, resume_text: str) -> CandidateScorecard`
- **Pure Python Deterministic Logic (No LLM calls):**
  - **Technical Skill Match (`50%`, max `50.0`):**
    - Counts only matched skills whose `verbatim_quote` is non-empty (and present/substring-verified in `resume_text`).
    - Base split: `40.0` pts must-have (`40 * verified_must / total_must`) + `10.0` pts nice-to-have (`10 * verified_nice / total_nice`); reallocates `50.0` to must-have if `nice_to_have_skills` is empty.
  - **Relevant Experience (`25%`, max `25.0`):**
    - Years ratio up to `15.0` pts (`min(1.0, candidate_years / max(min_years_experience, 0.5)) * 15.0`, or `15.0` if `min_years_experience == 0` and experience evidence exists) + Relevance tier (`NONE=0, LOW=3, MODERATE=6, HIGH=9, EXCEEDS=10`).
  - **Project Relevance (`15%`, max `15.0`):**
    - Tier map (`NONE=0, LOW=5, MODERATE=10, HIGH=15`), forced to `0.0` if supporting project quote is empty.
  - **Education & Qualifications (`10%`, max `10.0`):**
    - Tier map (`UNVERIFIED=0, PARTIAL=5, MEETS=8.5, EXCEEDS=10`).
  - `total_score = round(min(100.0, max(0.0, skill + exp + proj + edu)), 2)`.

---

### 2.6 HR Decision Management (`DecisionService`)

#### `get_leaderboard(job_id: int, status_filter: list[str] | None = None, min_score: float = 0.0, search_query: str = "") -> list[LeaderboardEntry]`
- **Purpose:** Queries joined `screening_results`, `applications`, `candidates`, and active `candidate_decisions` sorted by `total_score DESC`.

#### `record_candidate_decision(application_id: int, job_id: int, decision_status: Literal["ACCEPTED", "REJECTED", "ON_HOLD"], reason: str | None = None, decided_by: str = "hr_recruiter") -> CandidateDecisionRecord`
- **Validation & Side Effects:**
  - Rejects any status not in `{"ACCEPTED", "REJECTED", "ON_HOLD"}`.
  - Runs inside SQLite transaction: marks previous active row `is_active = 0`, inserts immutable audit row with `is_active = 1`.
  - Marks any prior un-dispatched `email_drafts` for `(application_id, job_id)` as `'SUPERSEDED'` if status changed.

---

### 2.7 Personalized Email Generation (`CommunicationService`)

#### `generate_email_drafts(job_id: int, application_ids: list[int] | None = None) -> DraftGenerationSummary`
- **Purpose:** Invokes **Agent 3 (`PersonalizedCommunicator`)** for decided candidates.
- **Strict Routing Rules:**
  - `ACCEPTED` → `OFFER_NEXT_STEPS` draft referencing verified strengths.
  - `REJECTED` → `REJECTION_FEEDBACK` draft referencing constructive skill gaps.
  - `ON_HOLD` / `PENDING_REVIEW` → **Strictly skipped** and counted in `skipped_on_hold`.
  - Candidates missing a valid email are flagged in `missing_email_warnings` and not drafted.

#### `update_and_approve_draft(draft_id: int, subject: str, body_text: str, action: Literal["APPROVE", "DISCARD"], approved_by: str = "hr_recruiter") -> EmailDraftRecord`
- **Purpose:** Saves HR inline edits (`is_edited = 1` if changed) and updates `approval_status` to `'APPROVED'` or `'DISCARDED'`.

---

### 2.8 Bulk Email Dispatch (`DispatchService`)

#### `dispatch_approved_emails(job_id: int, draft_ids: list[int], delivery_mode: Literal["DRY_RUN", "SMTP"] = "DRY_RUN", hr_confirmed: bool = False, dispatched_by: str = "hr_recruiter") -> DispatchSummary`
- **Validation & Guardrails:**
  - Raises `DispatchNotConfirmedError` if `hr_confirmed` is `False`.
  - Rejects any draft where `approval_status != 'APPROVED'`.
  - Re-checks active `candidate_decisions` to ensure candidate was not moved to `ON_HOLD` after draft creation.
  - Checks `email_dispatch_logs` for existing `(application_id, job_id, email_type)` with `delivery_mode='SMTP' AND dispatch_status='SENT'`; if present, writes `'BLOCKED_DUPLICATE'` and skips sending.
  - `DRY_RUN`: Writes `'SIMULATED_SENT'` (or `'SIMULATED_FAILED'` if recipient email invalid) with UTC timestamp.
  - `SMTP`: Reads `SMTP_HOST`, `SMTP_PORT`, `SMTP_EMAIL`, `SMTP_PASSWORD` from environment; sends via `smtplib.SMTP.starttls()`, catches per-recipient errors into `'FAILED'`.

---

### 2.9 Audit Report Export (`AuditService`)

#### `get_delivery_logs(job_id: int | None = None, delivery_mode: str | None = None, dispatch_status: str | None = None) -> list[DispatchLogRow]`
- **Purpose:** Returns chronological dispatch records for the Delivery Audit UI.

#### `export_audit_csv(job_id: int | None = None) -> bytes`
- **Purpose:** Serializes `email_dispatch_logs` joined with `candidates` (`external_applicant_id`, `full_name`) and `job_descriptions` (`title`) into UTF-8 CSV bytes for `st.download_button`.

---

## 3. Future FastAPI Mapping (Post-Prototype Reference)

| Service Method | Future HTTP Route |
| :--- | :--- |
| `IngestionService.ingest_csv` / `ingest_bulk_pdfs` | `POST /api/v1/applications/ingest` |
| `RubricService.extract_jd_rubric` / `approve_jd_rubric` | `POST /api/v1/jobs/{job_id}/rubric/extract`, `POST /api/v1/rubrics/{id}/approve` |
| `ScreeningService.run_rag_screening` | `POST /api/v1/jobs/{job_id}/screen` |
| `DecisionService.get_leaderboard` / `record_candidate_decision` | `GET /api/v1/jobs/{job_id}/leaderboard`, `POST /api/v1/applications/{id}/decision` |
| `CommunicationService.generate_email_drafts` / `update_and_approve_draft` | `POST /api/v1/jobs/{job_id}/drafts/generate`, `PATCH /api/v1/drafts/{id}` |
| `DispatchService.dispatch_approved_emails` | `POST /api/v1/jobs/{job_id}/dispatch` |
| `AuditService.export_audit_csv` | `GET /api/v1/audit/dispatch.csv` |
