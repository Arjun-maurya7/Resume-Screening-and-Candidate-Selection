# Acceptance Criteria (`ACCEPTANCE_CRITERIA.md`): AutoHire AI

> **Single Source of Truth for Feature Completion (Definition of Done).**  
> Every criterion below must be demonstrably verified via automated tests (`pytest`) or reproducible UI/CLI walkthroughs before a stage in `TASKS.md` is marked complete.

---

## 1. Application Ingestion (`AC-ING`)

| ID | Criterion | Verification Test (Given / When / Then) |
| :--- | :--- | :--- |
| **AC-ING-01** | **Google Form CSV Parsing** | **Given** a CSV with columns `Applicant ID`, `Name`, `Email`, `Role`, `Resume`, **When** uploaded via CSV Ingestion, **Then** all valid rows are persisted into `candidates` + `applications` with `source_type='CSV'` and exact field mapping. |
| **AC-ING-02** | **Legacy CSV Backward Compatibility** | **Given** an existing baseline CSV with only `ID` and `Resume` (e.g., `synthetic-resumes.csv` or `pdf-resumes.csv`), **When** uploaded or loaded from default path, **Then** ingestion succeeds without requiring `Name`/`Email` columns and flags missing emails as warnings. |
| **AC-ING-03** | **Bulk PDF Upload & Extraction** | **Given** 5 valid `.pdf` resumes uploaded simultaneously, **When** ingested via Bulk PDF upload, **Then** `pypdf` extracts non-empty text for all 5 and creates 5 linked `ApplicantRecord` entries. |
| **AC-ING-04** | **Corrupt / Empty PDF Resilience** | **Given** a batch containing 2 valid PDFs and 1 empty/corrupt PDF, **When** ingested, **Then** the 2 valid PDFs succeed, 1 warning is reported for the invalid file, and the app does not crash. |
| **AC-ING-05** | **Applicant ID ↔ Resume Integrity** | **Given** N ingested applicants, **When** stored in SQLite and indexed in FAISS, **Then** every FAISS vector chunk's `metadata["ID"]` resolves back to the exact matching candidate's `resume_text` in SQLite. |
| **AC-ING-06** | **Public Google Sheets URL *(Optional)*** | **Given** a valid public `docs.google.com/spreadsheets/d/<ID>/edit` URL, **When** submitted, **Then** it converts to `/export?format=csv` (retaining `gid` if present) and ingests records without OAuth; private/403 sheets fail gracefully with an informative message. |
| **AC-ING-07** | **Duplicate Prevention on Re-ingest** | **Given** the same resume text and applicant ID uploaded twice, **When** ingested again, **Then** duplicates are skipped cleanly without duplicating rows in `candidates` or `applications`. |

---

## 2. JD Rubric Extraction & Approval (`AC-RUB`)

| ID | Criterion | Verification Test (Given / When / Then) |
| :--- | :--- | :--- |
| **AC-RUB-01** | **Pydantic-Validated Extraction** | **Given** raw JD text, **When** Agent 1 runs, **Then** output conforms strictly to `JDRubric` (`job_title`, `must_have_skills`, `nice_to_have_skills`, `min_years_experience >= 0`, `required_qualifications`, `evaluation_criteria`). |
| **AC-RUB-02** | **HR Editable Rubric Review** | **Given** an extracted `DRAFT` rubric, **When** HR edits skills or `min_years_experience` in UI, **Then** the updated fields save accurately to `jd_rubrics`. |
| **AC-RUB-03** | **Mandatory Approval Gate** | **Given** a rubric with `approval_status='DRAFT'`, **When** screening is attempted, **Then** the system blocks screening until HR explicitly clicks Approve (`approval_status='APPROVED'`). |
| **AC-RUB-04** | **Approval Audit Metadata** | **Given** HR approves a rubric, **When** persisted, **Then** `approved_by` and UTC `approved_at` are recorded in SQLite. |

---

## 3. RAG Screening & Deterministic Scoring (`AC-SCR`)

| ID | Criterion | Verification Test (Given / When / Then) |
| :--- | :--- | :--- |
| **AC-SCR-01** | **RAG & RAG Fusion Support** | **Given** an approved rubric and indexed resumes, **When** screening runs in `Generic RAG` or `RAG Fusion` mode, **Then** `AutoHireRAGRetriever` uses existing FAISS cosine similarity + RRF (`k=50`) and evaluates the full pool (not truncated at top 5). |
| **AC-SCR-02** | **Grounded Verbatim Evidence** | **Given** a screened candidate, **When** Agent 2 returns `matched_skills`, **Then** each matched skill includes a non-empty `verbatim_quote` traceable to the candidate's resume text. |
| **AC-SCR-03** | **No Unquoted Skill Credit** | **Given** a mocked Agent 2 item where `verbatim_quote` is empty or fabricated (not in resume), **When** passed to `DeterministicScorer`, **Then** that skill receives `0` skill points. |
| **AC-SCR-04** | **Missing Skills Labeled Unverified** | **Given** a rubric skill absent from a candidate's resume, **When** the scorecard renders, **Then** it appears as unverified (`"Unverified in Resume"`) and never asserts the candidate definitively lacks the skill. |
| **AC-SCR-05** | **Deterministic 50/25/15/10 Calculation** | **Given** identical `JDRubric` and `CandidateEvidenceAssessment` inputs, **When** `calculate_candidate_score()` runs multiple times, **Then** it always produces the exact same `total_score` (`50%` skill + `25%` experience + `15%` project + `10%` education) in Python. |
| **AC-SCR-06** | **Scorecard Persistence** | **Given** screening completes, **When** inspected in SQLite `screening_results`, **Then** all 4 sub-scores, `total_score`, evidence JSON, explanation, and advisory `review_recommendation` are saved. |
| **AC-SCR-07** | **Per-Candidate Fault Isolation** | **Given** 5 candidates where 1 LLM call raises a timeout/error, **When** batch screening runs, **Then** the other 4 candidates complete and persist normally while the 1 failure is logged cleanly. |

---

## 4. Candidate Leaderboard & Human-in-the-Loop (`AC-HITL`)

| ID | Criterion | Verification Test (Given / When / Then) |
| :--- | :--- | :--- |
| **AC-HITL-01** | **Ranked Leaderboard Display** | **Given** screened candidates, **When** HR opens Candidate Leaderboard, **Then** candidates appear sorted descending by deterministic `total_score` with filter controls. |
| **AC-HITL-02** | **No Auto-Hiring / Auto-Rejection** | **Given** screening completes with scores from `10` to `95`, **When** `candidate_decisions` is queried prior to HR input, **Then** zero `ACCEPTED` or `REJECTED` rows exist (all default to `PENDING_REVIEW`). |
| **AC-HITL-03** | **Explicit HR Decision Persistence** | **Given** HR selects `ACCEPTED`, `REJECTED`, or `ON_HOLD` and clicks Save, **When** the page reloads or app restarts, **Then** the saved status persists from SQLite. |
| **AC-HITL-04** | **Immutable Decision Audit Trail** | **Given** a candidate changes from `ON_HOLD` to `ACCEPTED`, **When** `candidate_decisions` is queried, **Then** both historical rows remain (`is_active=0` on old, `is_active=1` on new) with `previous_status`, `decision_status`, and `decided_at`. |
| **AC-HITL-05** | **Single Active Decision Invariant** | **Given** multiple sequential decision edits on one `(application_id, job_id)`, **When** querying active decisions (`is_active=1`), **Then** SQLite guarantees at most 1 active row. |
| **AC-HITL-06** | **Stale Draft Invalidation** | **Given** a candidate has an unsent `APPROVED` offer draft and HR changes decision to `REJECTED` or `ON_HOLD`, **When** decision saves, **Then** the prior unsent draft is marked `SUPERSEDED` and cannot be dispatched. |

---

## 5. Personalized Communication (`AC-COM`)

| ID | Criterion | Verification Test (Given / When / Then) |
| :--- | :--- | :--- |
| **AC-COM-01** | **Offer / Next-Steps Drafts for ACCEPTED** | **Given** an `ACCEPTED` candidate with a valid email, **When** Agent 3 runs, **Then** an `OFFER_NEXT_STEPS` draft is created citing verified strengths from their scorecard. |
| **AC-COM-02** | **Constructive Rejection Drafts for REJECTED** | **Given** a `REJECTED` candidate with a valid email, **When** Agent 3 runs, **Then** a respectful `REJECTION_FEEDBACK` draft is created referencing unverified/missing skill gaps. |
| **AC-COM-03** | **ON_HOLD Strict Exclusion** | **Given** candidates marked `ON_HOLD` (and `PENDING_REVIEW`), **When** Agent 3 generates drafts, **Then** zero `email_drafts` rows are created for `ON_HOLD` candidates. |
| **AC-COM-04** | **Drafts Only (Never Auto-Sent)** | **Given** Agent 3 completes draft generation, **When** `email_dispatch_logs` is inspected, **Then** zero dispatch rows exist until HR approves drafts and clicks Dispatch. |
| **AC-COM-05** | **Inline Editing & Explicit Approval** | **Given** a generated draft, **When** HR edits subject/body and clicks Approve, **Then** `is_edited=1`, `approval_status='APPROVED'`, and `approved_at` are persisted. |
| **AC-COM-06** | **Missing Email Guard** | **Given** an `ACCEPTED` candidate without a valid email address, **When** draft generation runs, **Then** a clear warning lists that candidate and no invalid email is queued for dispatch. |

---

## 6. Email Dispatch & Delivery Audit (`AC-DSP`, `AC-AUD`)

| ID | Criterion | Verification Test (Given / When / Then) |
| :--- | :--- | :--- |
| **AC-DSP-01** | **DRY_RUN Default Mode** | **Given** default `.env.example` / fresh app launch, **When** Communication Center loads, **Then** `delivery_mode` defaults to `DRY_RUN` with a clear simulated-delivery notice. |
| **AC-DSP-02** | **Unapproved Drafts Blocked** | **Given** drafts with `approval_status` in `('DRAFT', 'DISCARDED', 'SUPERSEDED')`, **When** dispatch is invoked, **Then** zero unapproved drafts are simulated or sent. |
| **AC-DSP-03** | **Human Confirmation Required** | **Given** `hr_confirmed=False`, **When** dispatch is called, **Then** dispatch is rejected without sending or logging delivery. |
| **AC-DSP-04** | **DRY_RUN Simulation Logging** | **Given** 3 `APPROVED` drafts dispatched in `DRY_RUN` mode, **When** dispatch completes, **Then** 3 `email_dispatch_logs` rows exist with `delivery_mode='DRY_RUN'`, `dispatch_status='SIMULATED_SENT'`, UTC timestamps, and zero SMTP network calls. |
| **AC-DSP-05** | **Gmail SMTP Mode *(Optional)*** | **Given** valid `SMTP_EMAIL` and `SMTP_PASSWORD` in `.env` and `SMTP` mode confirmed, **When** an approved draft dispatches, **Then** TLS SMTP sends via `smtplib` and logs `SENT`. |
| **AC-DSP-06** | **Duplicate SMTP Dispatch Prevention** | **Given** `(application_id, job_id, email_type)` already logged with `delivery_mode='SMTP'` and `dispatch_status='SENT'`, **When** a second SMTP dispatch is attempted, **Then** no second email is sent and `BLOCKED_DUPLICATE` is logged. |
| **AC-DSP-07** | **Graceful SMTP Error Isolation** | **Given** an invalid recipient or SMTP auth error on draft #1 of 3, **When** SMTP dispatch runs, **Then** draft #1 logs `FAILED` with sanitized error message and remaining drafts proceed cleanly. |
| **AC-AUD-01** | **Audit Log Completeness** | **Given** executed dispatches, **When** HR opens Delivery Audit, **Then** every simulated and live dispatch appears with clear mode/status indicators. |
| **AC-AUD-02** | **CSV Audit Export** | **Given** audit logs exist, **When** HR clicks Download Delivery Audit CSV, **Then** a valid UTF-8 CSV downloads containing timestamp, applicant ID, recipient email, email type, mode, status, and details. |

---

## 7. Non-Functional & Regression Criteria (`AC-NFR`)

| ID | Criterion | Verification Test |
| :--- | :--- | :--- |
| **AC-NFR-01** | **No Hardcoded Secrets** | Repo scan finds zero API keys or SMTP passwords in source files or `.env.example`. |
| **AC-NFR-02** | **SQLite Durability Across Reloads** | Restarting Streamlit (`app.py`) restores ingested applications, approved rubrics, scorecards, HR decisions, drafts, and dispatch logs from `autohire.db`. |
| **AC-NFR-03** | **Existing Baseline Preserved** | `streamlit run demo/interface.py` continues to launch and serve the legacy RAG chatbot without breaking existing behavior. |
| **AC-NFR-04** | **Automated Test Suite Pass** | `pytest` passes 100% across ingestion, scoring, DB constraints, `ON_HOLD` routing, dispatcher guards, and LangGraph state transitions. |
