# AutoHire AI — Technical Interview Deep-Dive (`INTERVIEW_NOTES.md`)

> **Purpose:** Concise, architecture-grounded technical Q&A reference for internship panel interviews. Every file path, class/function name, database index, and test/metric figure cited below has been directly verified against the codebase.

---

## Q1. How does AutoHire AI build on the existing `Resume-Screening` baseline (`demo/*`) instead of rewriting from scratch?

- **Baseline Preserved Intact:** All original files in `demo/` (`interface.py`, `retriever.py`, `llm_agent.py`, `ingest_data.py`, `chatbot_verbosity.py`, `interactive/convert_pdf.py`) remain untouched so `streamlit run demo/interface.py` still serves the legacy RAG / RAG Fusion chatbot.
- **Direct Code & Index Reuse:**
  - `autohire/rag/indexer.py` calls `demo.ingest_data.ingest(df, "Resume", embedding_model)` directly — preserving `RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=500)`, `HuggingFaceEmbeddings("sentence-transformers/all-MiniLM-L6-v2")` on CPU, and `FAISS(..., distance_strategy=DistanceStrategy.COSINE)`.
  - `autohire/rag/retriever_adapter.py` subclasses `demo.retriever.RAGRetriever` (`AutoHireRAGRetriever(RAGRetriever)`) and inherits `__reciprocal_rank_fusion__(document_rank_list, k=50)`.
  - `_generate_fusion_subquestions()` in `autohire/rag/retriever_adapter.py` reuses `demo.llm_agent.ChatBot.generate_subquestions()` (and its one-shot decomposition prompt), adding `parse_subquestions()` to normalize both single-newline and `\n\n` output formatting.
  - `autohire/compat.py` (`register_legacy_langchain_aliases()`) injects idempotent `sys.modules` shims (`langchain.schema`, `langchain.schema.agent`, `langchain.text_splitter`, `langchain.prompts`, `langchain.agents.output_parsers`, `langchain.tools.render`) so legacy LangChain `0.1.x` imports inside `demo/` execute cleanly under modern `langchain>=1.2.0` + `langgraph>=1.1.0` + `pydantic>=2.14.0`.

---

## Q2. Walk through the end-to-end system architecture and data flow.

AutoHire AI enforces a strict **5-layer separation**:

1. **Presentation Layer:**
   - 5-section Streamlit SaaS dashboard (`app.py` + `autohire/ui/`): `Dashboard & Overview` (`tab_overview.py`), `Application Ingestion` (`tab_ingestion.py`), `Job Description & Screening` (`tab_screening.py`), `Candidate Leaderboard` (`tab_leaderboard.py`), and `Communication Center & Audit` (`tab_communication.py`).
   - Zero-key offline CLI runner: `python -m autohire.graph --demo`.
2. **Ingestion & Service Layer (`autohire/ingestion/`, `autohire/services/`):**
   - Multi-channel normalization into Pydantic `ApplicantRecord`: `csv_ingestor.py` (Google Form + legacy `[ID, Resume]` CSVs), `pdf_ingestor.py` (`pypdf` bulk extraction with per-file `PdfExtractionError` isolation + regex email/phone/name fallback), `sheets_ingestor.py` (public Google Sheets `/export?format=csv` via `httpx`, 10s timeout), and `pipeline.py` (`persist_applications`, `applications_to_dataframe`).
   - Five typed service modules: `rubric_service.py`, `screening_service.py`, `decision_service.py`, `communication_service.py`, `audit_service.py`.
3. **LangGraph Orchestrator (`autohire/graph.py`):**
   - `build_autohire_graph()` compiles `StateGraph(AutoHireWorkflowState)` connecting retrieval, screening, deterministic scoring, conditional decision routing, drafting, `DRY_RUN` dispatch, and audit CSV generation.
4. **RAG & Compatibility Layer (`autohire/rag/`, `autohire/compat.py`, `demo/`):**
   - `build_faiss_index()`, `load_faiss_index()`, and `retrieve_candidate_evidence()` / `AutoHireRAGRetriever`.
5. **Storage & External Backends (`autohire/db.py`, `autohire/config.py`, `autohire/demo_assets/`):**
   - `AutoHireDatabase`: 9-table SQLite 3 database with `PRAGMA foreign_keys = ON` and `WAL` mode.
   - FAISS cosine index (`vectorstore-autohire/` or in-memory).
   - **Verified Offline Demo Mode** (`autohire/demo_assets/offline_mocks.py`) vs. **Live OpenAI API** (`ChatOpenAI.with_structured_output` requiring user-supplied `OPENAI_API_KEY`).

---

## Q3. What are the 3 specialized LLM agents vs. deterministic Python tools?

AutoHire AI never wraps plain Python scripts as "agents." Only cognitive, semantic tasks backed by Pydantic structured outputs are LLM agents; math, persistence, validation, and delivery guards are deterministic Python:

| Component | Type | Input Contract | Output Contract | Responsibility & Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **`JDRubricExtractor`** (`autohire/agents/jd_extractor.py`) | **LLM Agent 1** (`with_structured_output(JDRubric)`) | Raw JD text (`>=20` chars) + optional title hint | `JDRubric` | Extracts `job_title`, `must_have_skills`, `nice_to_have_skills`, `min_years_experience`, `required_qualifications`, `evaluation_criteria`. Persists as `DRAFT`; cannot screen without HR approval. |
| **`RAGCandidateScreener`** (`autohire/agents/candidate_screener.py`) | **LLM Agent 2** (`with_structured_output(CandidateEvidenceAssessment)`) | Approved `JDRubric` + `CandidateEvidenceBundle` (full resume + top chunks) | `CandidateEvidenceAssessment` (`extra="forbid"`) | Identifies matched skills with mandatory `verbatim_quote`s, unverified skills, ratings (`experience_rating`, `project_rating`, `education_rating`), and advisory `review_recommendation`. **Forbidden from computing 0–100 numerical scores.** |
| **`PersonalizedCommunicator`** (`autohire/agents/communicator.py`) | **LLM Agent 3** (`with_structured_output(EmailDraftSchema)`) | Approved `JDRubric` + candidate scorecard + HR decision (`ACCEPTED` or `REJECTED`) | `EmailDraftSchema` | Drafts `OFFER_NEXT_STEPS` (citing strengths, no invented salary/start dates) or constructive `REJECTION_FEEDBACK` (citing skill gaps). Raises `CommunicationEligibilityError` if called for `ON_HOLD` or `PENDING_REVIEW`. |
| **`calculate_candidate_score`** (`autohire/scoring.py`) | **Deterministic Python Tool** | `JDRubric`, `CandidateEvidenceAssessment`, `resume_text` | `ScoringResult` (`CandidateScorecard`) | Verifies every quote via `verify_quote_in_resume()`, computes exact `50/25/15/10` arithmetic, labels missing skills `(Unverified in Resume)`. |
| **`dispatch_approved_emails`** (`autohire/email_dispatcher.py`) | **Deterministic Python Tool** | `job_id`, `draft_ids`, `delivery_mode`, `hr_confirmed` | `DispatchBatchSummary` | Requires `hr_confirmed=True` (`DispatchPermissionError`), enforces `approval_status == "APPROVED"`, re-verifies active decision isn't `ON_HOLD`, blocks duplicate sends (`BLOCKED_DUPLICATE`), logs `SIMULATED_SENT` in `DRY_RUN`. |

---

## Q4. Explain RAG Fusion, FAISS cosine distance, `all-MiniLM-L6-v2`, Small-to-Big retrieval, and the bugs fixed in `AutoHireRAGRetriever`.

- **Embeddings & Cosine Distance:**
  - Resumes are split with `RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=500)` and embedded locally on CPU using `sentence-transformers/all-MiniLM-L6-v2` (zero embedding API cost, 100% compatible with prebuilt `vectorstore-pdf/` and `vectorstore-synthetic/`).
  - LangChain's FAISS `DistanceStrategy.COSINE` returns squared L2 distances over unit-normalized vectors in `[0, 2]`. `AutoHireRAGRetriever.cosine_distance_to_similarity()` converts this to `[0, 1]` via `max(0.0, 1.0 - distance_score / 2.0)`.
- **RAG Fusion & Small-to-Big Retrieval:**
  - In `RAG Fusion` mode, the approved `JDRubric` is formatted via `rubric_to_search_query()`, decomposed into 3–4 complementary sub-queries (`ChatBot.generate_subquestions` + `parse_subquestions`), and searched across FAISS. Rankings across sub-queries are fused using Reciprocal Rank Fusion (`1 / (rank + 50)`).
  - **Small-to-Big:** Matching happens at the focused `1024`-char chunk level for semantic precision, then `metadata["ID"]` maps back to the full resume text (`full_resume_text`) plus the top `chunks_per_candidate=3` chunks so Agent 2 sees complete applicant context without losing evidence outside a single chunk.
- **Two Critical Legacy Bugs Fixed in `AutoHireRAGRetriever` (`autohire/rag/retriever_adapter.py`):**
  1. **Chunk-Score Overwrite Bug (`demo/retriever.py:48`):** Legacy `__retrieve_docs_id__` wrote `{str(doc.metadata["ID"]): score for doc, score in docs_score}`. If an applicant had a strong chunk at rank 1 (`distance=0.0`) and a weak trailing chunk at rank 4 (`distance=1.6`), the dict comprehension **overwrote** the strong score with `1.6`! `AutoHireRAGRetriever._collect_subquery_hits()` sorts hits ascending by distance and sets `if app_id not in rank_dict: rank_dict[app_id] = distance`, preserving only the strongest chunk per `(subquery, applicant)`.
  2. **Top-5 Global Cap (`RAG_K_THRESHOLD = 5`, `threshold = 5`):** Legacy retrieval fetched only 5 chunks total per sub-query and sliced final output at 5 candidates (`retrieve_documents_with_id(..., threshold=5)`), making batch screening over `N > 5` candidates impossible. `AutoHireRAGRetriever` sets `effective_k = min(ntotal, max(50, pool_size * 4))`, appends any unmatched pool candidates at the tail (`rrf_score=0.0`), and leaves `top_k_candidates=None` untruncated by default.

---

## Q5. Why do LLMs evaluate qualitative evidence & verbatim quotes while Python calculates numerical scores?

1. **Zero Hallucinated Arithmetic & 100% Repeatability:** LLMs are non-deterministic with weighted floating-point math and susceptible to anchoring bias. `CandidateEvidenceAssessment` explicitly forbids numeric score fields (`ConfigDict(extra="forbid")`), while `calculate_candidate_score()` in `autohire/scoring.py` enforces exact `50/25/15/10` arithmetic (`skill_score` `40 must + 10 nice`, `experience_score` `15 years-ratio + 10 tier`, `project_score` `15`, `education_score` `10`). Identical inputs always yield identical `total_score`.
2. **Anti-Hallucination Verbatim Quote Gate:** `screen_candidate_evidence()` and `calculate_candidate_score()` both run `verify_quote_in_resume(quote, full_resume_text)` (whitespace-normalized substring check, `len >= 4`). Any skill or project claim with an empty or fabricated quote is stripped and receives **`0` points**.
3. **Fair Missing-Data Handling:**
   - Unmatched skills are labeled `"<Skill> (Unverified in Resume)"` rather than asserting incompetence.
   - If a resume omits explicit years (`estimated_relevant_years=None`), `_EXPERIENCE_FALLBACK_RATIOS` (`LOW=0.4, MODERATE=0.7, HIGH=0.9, EXCEEDS=1.0`) avoids penalizing to zero (e.g., `SYN-006` scores `9.0/25` rather than `0`).
   - If a JD mandates no `required_qualifications`, `education_score` defaults to full `10.0` rather than penalizing candidates.
4. **Why Scoring Beats Raw Vector Similarity Alone:** On the synthetic dataset, `SYN-002` achieved a slightly higher FAISS RRF score (`0.079608`) than `SYN-001` (`0.078054`), yet deterministic scoring correctly ranked `SYN-001` #1 at `98.5` vs `SYN-002` at `85.83` (`4.5` yrs + all 3 nice-to-have skills vs `3.0` yrs + `1/3` nice-to-have).

---

## Q6. How does LangGraph (`StateGraph`) coordinate nodes, conditional routing, and state?

- `build_autohire_graph()` in `autohire/graph.py` constructs a `StateGraph(AutoHireWorkflowState)` with 8 nodes:
  1. `retrieve_evidence` -> requires `APPROVED` rubric (`require_approved_rubric`), builds/uses FAISS, runs `retrieve_candidate_evidence`.
  2. `candidate_screening` -> loops per candidate with `try/except` **fault isolation** into `screening_errors` so one LLM timeout never aborts the batch.
  3. `python_scoring` -> runs `calculate_candidate_score`, upserts `screening_results`, sorts descending by `(-total_score, application_id)`, sets `workflow_executions` to `AWAITING_HUMAN`.
  4. `check_decisions` -> reads active HR statuses from `db.get_leaderboard()` into `accepted_ids`, `rejected_ids`, `on_hold_ids`, `pending_ids`.
  5. **Conditional Edge 1 (`_route_after_decisions`):**
     - If `accepted_ids` or `rejected_ids` exist -> routes to `generate_drafts` (Agent 3; `ON_HOLD` and `PENDING_REVIEW` strictly skipped).
     - Otherwise -> routes to `skip_communication` (zero drafts created).
  6. **Conditional Edge 2 (`_route_after_drafts`):**
     - If `hr_confirmed` is `True` and `approved_draft_ids` is non-empty -> routes to `dispatch_dry_run` (`dispatch_approved_emails`).
     - Otherwise -> routes directly to `delivery_audit` (preserving `AWAITING_HUMAN` gate).
  7. `delivery_audit` -> queries `email_dispatch_logs`, generates UTF-8 CSV bytes (`audit_csv_bytes`), marks `workflow_executions` `COMPLETED`.
- **Two-Pass HITL Execution Pattern:** Pass 1 runs `retrieve_evidence -> candidate_screening -> python_scoring -> check_decisions -> skip_communication -> delivery_audit` and stops with all candidates in `PENDING_REVIEW`. After HR records decisions on the Leaderboard and confirms dispatch, Pass 2 routes through `generate_drafts -> dispatch_dry_run -> delivery_audit`.

---

## Q7. Why are mandatory HR approval gates enforced at rubric, hiring status, and email dispatch checkpoints?

1. **Gate 1 — Rubric Approval (`DRAFT -> APPROVED`):** Prevents LLM extraction drift (e.g., mistaking a nice-to-have skill for a must-have or misreading `min_years_experience`) from silently mis-scoring an entire candidate batch. Enforced in Python by `require_approved_rubric()` raising `RubricNotApprovedError`.
2. **Gate 2 — Explicit Hiring Decisions (`PENDING_REVIEW` -> `ACCEPTED` / `REJECTED` / `ON_HOLD`):** Automated hiring/rejection without human review introduces legal, ethical, and hallucination liability (demonstrated vividly by `SYN-003` where a naive heuristic matches `"No FastAPI..."`). `screening_results` only stores advisory `review_recommendation`; `candidate_decisions` rejects any status outside `("ACCEPTED", "REJECTED", "ON_HOLD")` and defaults new candidates to `PENDING_REVIEW`.
3. **Gate 3 — Draft Approval & Explicit Confirmation (`approval_status == "APPROVED"` + `hr_confirmed=True`):** Prevents unreviewed AI emails from reaching real applicants and prevents stale drafts from shipping after a status change (updating a decision automatically flips active drafts to `SUPERSEDED`, and `dispatch_approved_emails()` re-verifies the active decision matches the draft's `email_type` right before dispatch).

---

## Q8. Explain the 9-table SQLite persistence layer and key integrity constraints.

`autohire/db.py` initializes 9 normalized tables with `PRAGMA foreign_keys = ON` and `WAL` journal mode:

1. `candidates` (`external_applicant_id UNIQUE` — single source of candidate PII)
2. `job_descriptions` (`title`, `raw_description`, `status`)
3. `jd_rubrics` (`UNIQUE(job_id, version)`, `approval_status IN ('DRAFT','APPROVED','SUPERSEDED')`, `approved_by`, `approved_at`)
4. `applications` (`UNIQUE(candidate_id, resume_sha256)` — deduplicates identical resume re-uploads cleanly without duplicating candidate PII)
5. `screening_results` (`UNIQUE(application_id, rubric_id)`, `CHECK` bounds on `total_score 0..100`, `skill_score 0..50`, `experience_score 0..25`, `project_score 0..15`, `education_score 0..10`)
6. `candidate_decisions` (append-only audit log with `previous_status`, `decision_status`, `is_active`)
   - **Partial Unique Index `idx_active_decision`:** `ON candidate_decisions(application_id, job_id) WHERE is_active = 1` — guarantees at most one active decision per applicant/job while retaining full history.
7. `email_drafts` (`email_type IN ('OFFER_NEXT_STEPS','REJECTION_FEEDBACK')`, `is_edited`, `approval_status`, plus DB check rejecting `ON_HOLD` draft insertion)
8. `email_dispatch_logs` (`delivery_mode IN ('DRY_RUN','SMTP')`, `dispatch_status IN ('SIMULATED_SENT','SIMULATED_FAILED','SENT','FAILED','BLOCKED_DUPLICATE')`)
   - **Partial Unique Index `idx_prevent_duplicate_smtp`:** `ON email_dispatch_logs(application_id, job_id, email_type) WHERE delivery_mode = 'SMTP' AND dispatch_status = 'SENT'` — enforces database-level duplicate email protection alongside application-level `DRY_RUN` duplicate blocking.
9. `workflow_executions` (`thread_id UNIQUE`, `current_stage`, `workflow_status`, `checkpoint_state_json`).

---

## Q9. What are the current limitations and planned future scope?

### Current Honest Limitations
- **Offline Mock Verification vs. Live OpenAI Billing:** All automated `pytest` verification uses deterministic mock LLMs (`offline_mocks.py` and test mocks) + real FAISS/SQLite/Python scoring/LangGraph. Live OpenAI structured output (`ChatOpenAI.with_structured_output`) is implemented in Agents 1–3, requires a user-supplied `OPENAI_API_KEY`, and has not been billed/executed in automated offline CI.
- **Live `SMTP` Intentionally Deferred:** `dispatch_approved_emails()` enforces `delivery_mode="DRY_RUN"` (`NotImplementedError` on `"SMTP"`). Live Gmail TLS transport (`smtplib`) is designed in `ARCHITECTURE.md` / `DATABASE_SCHEMA.md` and deferred out of the current demo scope.
- **Text-Only PDF Extraction (`pypdf`):** Scanned image-only PDFs without embedded selectable text yield `<20` chars and are gracefully skipped with warnings rather than OCR-processed.
- **Heuristic Offline Mock Nuances:**
  - `OfflineMockScreenerLLM` checks regex word boundaries without negation detection (explaining why `SYN-003`'s `"No FastAPI or REST API..."` sentence triggers a `FastAPI` match in offline mode — surfaced cleanly via the verbatim quote scorecard).
  - `OfflineMockCommunicatorLLM.__call__(ctx)` expects a `Mapping` and calls `ctx.get(...)` (raising `AttributeError` rather than `TypeError` if passed raw message lists directly to `autohire/agents/communicator.py` without a small mapping wrapper).
- **Single-User Local Prototype:** SQLite + Streamlit session model targets single-workspace local execution without multi-tenant RBAC/SSO.

### Concrete Future Scope
1. Activate optional Gmail TLS `SMTP` transport (`AC-DSP-05`, `AC-DSP-07`) behind the existing `idx_prevent_duplicate_smtp` partial unique index.
2. Wrap `autohire/services/*` in FastAPI REST endpoints (mapped 1:1 in `API_DOCUMENTATION.md`) for ATS webhook integration (Greenhouse / Lever).
3. Add OCR fallback (`pytesseract` / vision parser) for scanned PDFs and LangGraph `SqliteSaver` native `interrupt_before` checkpoints.
4. Run live OpenAI structured-output evaluation benchmarks extending `evaluation/ragas_evaluation.ipynb` (`0.945` faithfulness, `0.843` context recall, `0.793` context precision on the baseline).
