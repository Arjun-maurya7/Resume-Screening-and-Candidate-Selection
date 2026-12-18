# AutoHire AI — Technical Interview Presentation (`AutoHire_AI_Presentation.md`)

> **Audience:** Technical Internship Interview Panel  
> **Verification & Safety Disclosure:** All synthetic candidates (`SYN-001`–`SYN-006`) are **100% fictional** (`@example.com`, zero real PII). Email dispatch operates in **`DRY_RUN` simulated delivery mode** (`SIMULATED_SENT`, zero real emails). Automated verification runs offline with deterministic mock LLMs (`offline_mocks.py`) over **real `all-MiniLM-L6-v2` FAISS, SQLite, Python `50/25/15/10` scoring, and LangGraph**; live OpenAI structured outputs (`ChatOpenAI.with_structured_output`) are implemented and require a user-supplied `OPENAI_API_KEY`.

---

## Slide 1: Problem & Motivation — From Chat-Only RAG to Auditable Recruitment Automation

- **Two Broken Industry Defaults:**
  - *Keyword ATS:* Rejects qualified engineers using different phrasing while rewarding keyword stuffing.
  - *Opaque LLM Wrappers:* Invent uncalibrated 0–100 numbers, leave zero audit trail, and risk auto-rejecting applicants or firing unapproved emails.
- **Starting Baseline (`Resume-Screening` / `demo/`):**
  - Existing Streamlit RAG / RAG Fusion chatbot (`demo/interface.py`) proved semantic matching (`0.945` faithfulness, `0.843` context recall, `0.793` context precision on GPT-4 + RAG Fusion in `evaluation/metrics_computation.ipynb`).
  - **Baseline Gaps:** Capped at top-5 resumes (`RAG_K_THRESHOLD = 5`), ephemeral `st.session_state` only, no structured JD rubric, no deterministic scoring, and no candidate communication workflow.
- **AutoHire AI Design Principle:**
  - **LLMs** do semantic reasoning & drafting (rubric extraction, grounded evidence retrieval, personalized drafts).
  - **Deterministic Python** owns arithmetic, verbatim quote verification, persistence, and anti-duplicate dispatch guards.
  - **HR Humans** own every critical decision gate.

---

## Slide 2: System Architecture & Pragmatic Reuse of `demo/`

- **5-Layer Modular Architecture** (preserving `demo/interface.py` untouched):
  1. **Presentation (`app.py` + `autohire/ui/`, `autohire.graph --demo`):** 5-section SaaS dashboard (`Dashboard & Overview`, `Application Ingestion`, `Job Description & Screening`, `Candidate Leaderboard`, `Communication Center & Audit`) + zero-key offline CLI.
  2. **Ingestion & Services (`autohire/ingestion/`, `autohire/services/`):** Google Form & legacy `[ID, Resume]` CSVs, fault-isolated `pypdf` Bulk PDFs (`PdfExtractionError` per bad file), optional public Google Sheets `/export?format=csv` via `httpx`, plus 5 typed service modules.
  3. **Orchestration (`autohire/graph.py`):** LangGraph `StateGraph(AutoHireWorkflowState)` tracking runs in `workflow_executions`.
  4. **RAG Adapter & Compatibility (`autohire/rag/`, `autohire/compat.py`):**
     - Reuses `demo/ingest_data.py::ingest()` (`1024/500` chunks, `all-MiniLM-L6-v2` CPU, cosine FAISS).
     - Bridges legacy LangChain `0.1.x` imports inside `demo/` to `langchain>=1.2.0` / `langgraph>=1.1.0` via `register_legacy_langchain_aliases()`.
     - **`AutoHireRAGRetriever(RAGRetriever)`** reuses RRF (`k=50`) and `ChatBot.generate_subquestions()` while fixing **two baseline bugs**: (a) `{ID: score}` dict comprehension overwriting stronger chunk scores with weaker chunks (`demo/retriever.py:48`), and (b) top-5 global truncation (`threshold=5`) replaced by pool-wide retrieval (`k = min(ntotal, max(50, pool_size * 4))`).
  5. **Persistence (`autohire/db.py`):** 9-table SQLite 3 database (`PRAGMA foreign_keys = ON`, `WAL` mode).

---

## Slide 3: LangGraph Orchestration & Hybrid LLM / Deterministic Scoring

- **3 Typed LLM Agents (`with_structured_output`):**
  - **Agent 1 (`JDRubricExtractor`):** Extracts `JDRubric` (`must_have_skills`, `nice_to_have_skills`, `min_years_experience`, `required_qualifications`, `evaluation_criteria`).
  - **Agent 2 (`RAGCandidateScreener`):** Evaluates full resume + top chunks into `CandidateEvidenceAssessment` (`extra="forbid"` — **cannot emit 0–100 numbers**).
  - **Agent 3 (`PersonalizedCommunicator`):** Drafts `OFFER_NEXT_STEPS` (`ACCEPTED`) or constructive `REJECTION_FEEDBACK` (`REJECTED`) only.
- **Deterministic Python `50/25/15/10` Scorer (`autohire/scoring.py`):**
  - **Technical Skills (`50%`):** `40` pts must-have + `10` pts nice-to-have (reallocates `50` if nice-to-have empty). Every matched skill requires `verify_quote_in_resume(verbatim_quote, resume_text)` — unquoted claims earn **`0` points**; unmatched skills display as `(Unverified in Resume)`.
  - **Experience (`25%`):** `15` pts years-ratio (`estimated / required`, with safe tier fallback if duration omitted) + `10` pts tier rating.
  - **Projects (`15%`) & Education (`10%`):** Tier-mapped; projects forced to `0` if quote fails verification.
- **Conditional Graph Routing (`autohire/graph.py`):**
  - `retrieve_evidence -> candidate_screening (per-candidate try/except fault isolation) -> python_scoring -> check_decisions -> [skip_communication | generate_drafts -> dispatch_dry_run] -> delivery_audit`.

---

## Slide 4: SQLite Integrity & Mandatory Human-in-the-Loop (HITL) Gates

- **Three Non-Bypassable HR Checkpoints:**
  1. **Gate 1 — Rubric Approval (`DRAFT -> APPROVED`):** `require_approved_rubric()` blocks screening (`RubricNotApprovedError`) until HR reviews and approves Agent 1's rubric.
  2. **Gate 2 — Leaderboard Hiring Status (`PENDING_REVIEW` Default):** AI never auto-hires or auto-rejects; HR explicitly records `ACCEPTED`, `ON_HOLD`, or `REJECTED` in `candidate_decisions` (immutable audit trail enforced by partial unique index `idx_active_decision`). Changing a decision automatically marks stale unsent drafts `SUPERSEDED`.
  3. **Gate 3 — Draft Approval & `DRY_RUN` Confirmation:** `ON_HOLD` and `PENDING_REVIEW` candidates are strictly excluded (`skipped_on_hold`, DB check constraint, `CommunicationEligibilityError`). Dispatch requires `approval_status == "APPROVED"` and `hr_confirmed=True` (`DispatchPermissionError`), re-verifying active status before delivery.
- **Idempotency & Anti-Duplicate Guards:**
  - `applications` enforces `UNIQUE (candidate_id, resume_sha256)` — re-uploading identical resumes creates `0` duplicate rows.
  - `email_dispatch_logs` enforces `idx_prevent_duplicate_smtp` at the SQLite layer and logs `BLOCKED_DUPLICATE` on repeated `DRY_RUN` sends for the same `(application_id, job_id, email_type)`.

---

## Slide 5: Verified Offline End-to-End Results (`SYN-001`–`SYN-006`) & Test Suite

Executed end-to-end with **zero network/API keys** (`synthetic_candidates.csv` + `python_backend_jd.txt` + `offline_mocks.py` + **real `all-MiniLM-L6-v2` FAISS + SQLite + LangGraph**):

| Rank | Candidate (Fictional) | Total (`50/25/15/10`) | Breakdown (`S / E / P / Ed`) | RRF Score | Missing / Unverified | HR Demo Decision & `DRY_RUN` Audit |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **1** | `SYN-001` Elena Vance | **98.5** | `50.0 / 25.0 / 15.0 / 8.5` | `0.078054` | None (`7/7` skills) | `ACCEPTED` -> `SIMULATED_SENT` |
| **2** | `SYN-002` Marcus Sterling | **85.83** | `43.33 / 24.0 / 10.0 / 8.5` | `0.079608` | `PostgreSQL`, `AWS` | `ACCEPTED` -> `SIMULATED_SENT` |
| **3** | `SYN-003` Priya Nair-Demo | **81.17** | `36.67 / 21.0 / 15.0 / 8.5` | `0.077692` | `REST APIs`, `Docker` | `ON_HOLD` -> **Excluded (`0` drafts)** |
| **4** | `SYN-004` Liam O'Connor-Demo | **45.5** | `20.0 / 10.5 / 10.0 / 5.0` | `0.075472` | `FastAPI`, `SQL`, `PostgreSQL`, `Docker`, `AWS` | `ON_HOLD` -> **Excluded (`0` drafts)** |
| **5** | `SYN-006` Devon Sample-Null | **24.0** | `10.0 / 9.0 / 0.0 / 5.0` | `0.073737` | `6/7` skills (`Python` only) | `REJECTED` -> `SIMULATED_SENT` |
| **6** | `SYN-005` Chloe Dubois-Demo | **10.0** | `0.0 / 0.0 / 5.0 / 5.0` | `0.073064` | `7/7` (`0` backend matches) | `REJECTED` -> `SIMULATED_SENT` |

- **Empirical Design Proof:** `SYN-002` had higher raw FAISS RRF similarity (`0.079608` vs `0.078054`), yet deterministic scoring correctly ranked `SYN-001` #1 (`98.5` vs `85.83`). On `SYN-003`, offline regex heuristic matching cited `"No FastAPI or REST API..."` for `FastAPI`, proving why verbatim quote inspection + live LLM semantics + HR review prevent false positives.
- **Idempotency & Automated Verification:** Re-ingesting `synthetic_candidates.csv` skips `6/6` duplicates; re-dispatch blocks `4/4` as `BLOCKED_DUPLICATE`; **30/30 pytest tests** pass across DB constraints, ingestion, RAG retrieval, deterministic scoring, decisions, LangGraph, and demo readiness.

---

## Slide 6: Trade-Offs, Honest Boundaries & Future Scope

| Engineering Trade-Off | Rationale in Current Prototype | Production Evolution Path |
| :--- | :--- | :--- |
| **SQLite + Local `all-MiniLM-L6-v2` vs. Hosted Postgres/Pinecone** | Zero cloud setup, ACID partial unique indexes, zero per-token embedding cost, parity with prebuilt `vectorstore-*`. | Migrate `AutoHireDatabase` & `FAISS` behind `autohire/services/` to Postgres/pgvector if multi-recruiter concurrency scales. |
| **Offline Deterministic Mocks vs. Live `OPENAI_API_KEY` Tests** | CI & live demos run reproducibly at zero cost; live `ChatOpenAI.with_structured_output` path is implemented and requires a user-supplied `OPENAI_API_KEY` (not executed against live billing in offline tests). | Add optional gated live-API integration evaluation extending `evaluation/ragas_evaluation.ipynb`. |
| **`DRY_RUN`-Only Active Dispatch (`SMTP` Deferred)** | `dispatch_approved_emails` blocks non-`DRY_RUN` (`NotImplementedError`) so demonstrations never leak external emails. | Enable Gmail TLS `smtplib` transport (`AC-DSP-05`/`07`) guarded by existing `idx_prevent_duplicate_smtp`. |
| **`pypdf` Text Extraction vs. OCR** | Keeps dependencies lightweight; corrupt/image-only PDFs isolate cleanly with warnings (`<20` chars). | Add optional OCR fallback (`pytesseract` / vision parser) for scanned resumes. |
| **Typed Service Layer Inside Streamlit vs. Separate Backend** | Fast single-command launch (`streamlit run app.py`) with clean 1:1 service boundaries documented in `API_DOCUMENTATION.md`. | Expose `autohire/services/` directly as FastAPI REST endpoints + ATS webhooks. |
