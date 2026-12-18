# AutoHire AI — Live Interview Demo Guide (`DEMO_GUIDE.md`)

> **Target Duration:** 5–7 Minutes  
> **Privacy & Safety Guarantee:** All demo candidates (`SYN-001` through `SYN-006`) in [autohire/demo_assets/synthetic_candidates.csv](file:///c:/Users/arjun/OneDrive/Desktop/Internship/Resume-Screening/autohire/demo_assets/synthetic_candidates.csv) are **100% fictional** (`@example.com` addresses, zero real PII). Email dispatch runs in **`DRY_RUN` simulated delivery mode** (`SIMULATED_SENT`) — **no real external emails are ever sent**.

---

## 1. Execution Modes & Launch Commands

Be transparent with your audience about what is verified offline versus what runs when a live OpenAI key is supplied:

| Mode | Command | LLM Backend | Vector / DB / Scoring | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Verified Offline End-to-End CLI Demo** | `python -m autohire.graph --demo` | Deterministic inline mocks (`_DemoRubricLLM`, `_DemoFusionLLM`, `_demo_screener_llm`, `_demo_communicator_llm` in `autohire/graph.py`) | **Real** `all-MiniLM-L6-v2` + FAISS cosine + SQLite `:memory:` + Python `50/25/15/10` scorer + LangGraph | Zero-cost, zero-API-key reproducible CLI run (`APP-101..APP-103`) |
| **AutoHire AI 5-Section Streamlit UI** | `streamlit run app.py` | **Offline Demo Mode** (`autohire/demo_assets/offline_mocks.py`, zero API key) **or Live OpenAI** (`ChatOpenAI.with_structured_output`, requires user-supplied `OPENAI_API_KEY`) | **Real** `all-MiniLM-L6-v2` + FAISS cosine + SQLite (`./data/autohire.db`) + Python `50/25/15/10` scorer + LangGraph | Full interactive 5–7 min visual demo (`SYN-001..SYN-006` or custom CSV/PDFs) |
| **Preserved Baseline RAG Chatbot** | `streamlit run demo/interface.py` | Live `OPENAI_API_KEY` | Prebuilt `vectorstore-pdf/` (`228` resumes) or `vectorstore-synthetic/` (`1,000` resumes) | Before/after comparison showing the original chat-only baseline |

### Quick Pre-Demo Setup (PowerShell)

```powershell
cd c:\Users\arjun\OneDrive\Desktop\Internship\Resume-Screening
.venv\Scripts\Activate.ps1

# Option A: Instant zero-key CLI verification (~15-30s on first embedding load)
python -m autohire.graph --demo

# Option B: Launch the 5-section AutoHire AI SaaS dashboard
streamlit run app.py
```

> **Verification Boundary Note:** All automated tests and synthetic benchmark runs (`SYN-001`–`SYN-006`) verify **deterministic offline execution** (mocked LLMs + real `all-MiniLM-L6-v2` FAISS embeddings + real SQLite + real Python `50/25/15/10` scoring + real LangGraph `StateGraph`). Live OpenAI integration is implemented via `ChatOpenAI.with_structured_output(...)` across Agents 1–3 and requires a user-supplied `OPENAI_API_KEY` (not billed or executed during automated offline tests).

---

## 2. 5–7 Minute Live Walkthrough (10 Exact Steps)

### Step 1 — Introduce the Recruitment Problem (~30s)
- **What to say:**
  - *Legacy Keyword ATS* rejects qualified engineers who phrase skills differently while letting keyword-stuffed resumes slip through.
  - Our *existing RAG Chatbot baseline* ([demo/interface.py](file:///c:/Users/arjun/OneDrive/Desktop/Internship/Resume-Screening/demo/interface.py)) solved semantic matching, but only answered ad-hoc chat prompts over the **top 5** resumes in ephemeral `st.session_state` — no scoring rubric, no full-pool screening, no database, and no outreach workflow.
  - **AutoHire AI** keeps that proven FAISS + RAG Fusion core and wraps it in a stateful LangGraph pipeline with **3 structured LLM agents**, **deterministic Python math**, **9-table SQLite persistence**, and **3 mandatory Human-in-the-Loop (HITL) gates**.

### Step 2 — Upload / Load the Synthetic Applications (~40s)
- **Action:** In the sidebar, confirm **Execution Mode** is set to `Offline Demo Mode (Mocked LLMs)` (zero API key needed). Open **Application Ingestion** (`autohire/ui/tab_ingestion.py`), click **`Load Synthetic Demo Dataset (6 Candidates)`**, and then click **`Build / Update FAISS Index`**.
- **What to highlight:**
  - Explicitly state that all 6 profiles (`SYN-001`–`SYN-006`) are **fictional synthetic candidates** with `@example.com` emails and **no real PII**.
  - Explain the **supported ingestion channels** in [autohire/ingestion/](file:///c:/Users/arjun/OneDrive/Desktop/Internship/Resume-Screening/autohire/ingestion):
    1. **Google Form & Legacy CSV (`csv_ingestor.py` — UI tab `CSV Upload (Google Form / Legacy)`):** Flexible header aliasing supports both rich Google Form exports (`Applicant ID, Name, Email, Role, Resume`) and legacy 2-column baseline CSVs (`ID, Resume`), auto-generating `CSV-<sha8>` IDs when absent.
    2. **Bulk PDF Upload (`pdf_ingestor.py` — UI tab `Bulk PDF Resume Upload`):** Multi-file `pypdf.PdfReader` extraction with per-file error isolation (corrupt, encrypted, or `<20`-char image-only PDFs warn cleanly without crashing valid files) plus regex fallback extraction for email, phone, and name.
    3. **Public Google Sheets URL (`sheets_ingestor.py` backend module):** Rewrites `docs.google.com/spreadsheets/d/<ID>/...` to `/export?format=csv` via `httpx` (10s timeout) with no OAuth setup required.
  - Save to SQLite (`candidates` + `applications`) and build the **local CPU FAISS cosine index** (`sentence-transformers/all-MiniLM-L6-v2`, `chunk_size=1024`, `chunk_overlap=500` via `demo/ingest_data.py::ingest`).

### Step 3 — Enter the Python Backend Developer Job Description (~20s)
- **Action:** Navigate to **Job Description & Screening** (`autohire/ui/tab_screening.py`) and click **`Load Synthetic Python Backend JD`** (or paste [autohire/demo_assets/python_backend_jd.txt](file:///c:/Users/arjun/OneDrive/Desktop/Internship/Resume-Screening/autohire/demo_assets/python_backend_jd.txt)).
- **JD Summary:** *Python Backend Developer* requiring `2+` years Python backend engineering, FastAPI, REST APIs, SQL; nice-to-have Docker, PostgreSQL, AWS; B.S. in CS/Software Engineering.

### Step 4 — Generate and HR-Approve the Structured JD Rubric (~35s)
- **Action:** Click **`Generate JD Rubric`** (`JDRubricExtractor` / `OfflineMockRubricLLM` in offline mode), inspect the Pydantic `JDRubric` (`DRAFT`), optionally tweak a skill or experience threshold, and click **`Approve Rubric`** (**HITL Gate 1**).
- **Extracted Rubric Values (Verified Offline Output):**
  - `job_title`: `Python Backend Developer`
  - `must_have_skills`: `["Python", "FastAPI", "SQL", "REST APIs"]`
  - `nice_to_have_skills`: `["PostgreSQL", "Docker", "AWS"]`
  - `min_years_experience`: `2.0`
  - `required_qualifications`: `["B.S. in Computer Science, Software Engineering, or equivalent"]`
- **Key talking point:** Screening is **hard-blocked** (`RubricNotApprovedError` in [autohire/services/rubric_service.py](file:///c:/Users/arjun/OneDrive/Desktop/Internship/Resume-Screening/autohire/services/rubric_service.py) and disabled button in UI) while status is `DRAFT`. Only HR approval (`DRAFT -> APPROVED`) unlocks screening.

### Step 5 — Run RAG-Based Candidate Screening (`RAG Fusion`) (~35s)
- **Action:** Ensure `RAG Mode` is set to `RAG Fusion` and click **`Start Candidate Screening`**.
- **What happens under the hood:**
  - `AutoHireRAGRetriever` ([autohire/rag/retriever_adapter.py](file:///c:/Users/arjun/OneDrive/Desktop/Internship/Resume-Screening/autohire/rag/retriever_adapter.py)) subclasses `demo/retriever.py::RAGRetriever` and uses `ChatBot.generate_subquestions` (or `OfflineMockFusionLLM`) to decompose the approved rubric into focused sub-queries, runs FAISS cosine search across **all 6 candidates** (`k = max(50, pool_size * 4)`, removing the legacy `RAG_K_THRESHOLD = 5` bottleneck and fixing the `{ID: score}` chunk overwrite bug), merges rankings via Reciprocal Rank Fusion (`k=50`), and retrieves Small-to-Big full resumes + top chunks.
  - **Agent 2 (`RAGCandidateScreener`)** inspects each candidate bundle and extracts qualitative ratings + verbatim quotes — **forbidden from computing numerical 0–100 scores**.

### Step 6 — Explain the Deterministic Python `50/25/15/10` Scoring Engine (~45s)
- **What to show & explain** ([autohire/scoring.py](file:///c:/Users/arjun/OneDrive/Desktop/Internship/Resume-Screening/autohire/scoring.py)):
  - **Technical Skill Match (`50.0` pts max):** `40.0` pts for verified `must_have_skills` + `10.0` pts for verified `nice_to_have_skills` (or `50.0` on must-have if nice-to-have is empty). **Every skill must pass `verify_quote_in_resume(verbatim_quote, resume_text)`** — fabricated or empty quotes earn **`0` points**. Unmatched skills are labeled `"<Skill> (Unverified in Resume)"`, never "lacks ability."
  - **Relevant Experience (`25.0` pts max):** Up to `15.0` pts for `min(1.0, estimated_years / min_years_experience) * 15.0` (with conservative tier fallback ratios when years are omitted, e.g., `SYN-006`) + `10.0` pts max from experience rating (`NONE=0, LOW=3, MODERATE=6, HIGH=9, EXCEEDS=10`).
  - **Project Relevance (`15.0` pts max):** Tier map (`NONE=0, LOW=5, MODERATE=10, HIGH=15`), **forced to `0.0`** if `project_evidence_quote` fails verbatim resume verification.
  - **Education & Qualifications (`10.0` pts max):** Tier map (`UNVERIFIED=0, PARTIAL=5, MEETS=8.5, EXCEEDS=10`); awards full `10.0` if JD specifies no mandatory qualifications.

### Step 7 — Review Verbatim Evidence Quotes & Candidate Leaderboard (~45s)
- **Action:** Open **Candidate Leaderboard** (`autohire/ui/tab_leaderboard.py`) and click through `SYN-001`, `SYN-003`, and `SYN-005` / `SYN-006`.
- **Key talking points:**
  - Notice `SYN-001` (`98.50`) ranks #1 above `SYN-002` (`85.83`), even though `SYN-002` had a slightly higher raw FAISS RRF vector score (`0.079608` vs `0.078054`) — proving why structured evidence + deterministic `50/25/15/10` scoring beats raw cosine similarity alone.
  - Notice `SYN-003` (`81.17`): inspect its verbatim quotes in the scorecard! In offline heuristic mock mode, `OfflineMockScreenerLLM` checks word-boundary presence without negation parsing, so it cites `"No FastAPI or REST API backend services are listed in this profile."` under `FastAPI`. Point out how the **verbatim quote audit trail makes heuristic or LLM false positives immediately visible to HR**, and why live OpenAI semantic screening + human review work together!
  - Notice `SYN-006` (`24.00`) gets `9.0` experience points via fallback rather than an arbitrary `0`, and `SYN-005` (`10.00`, Brand Designer) has **`0` matched backend skills**.

### Step 8 — Make Explicit HR Decisions (`ACCEPTED`, `ON_HOLD`, `REJECTED`) (~30s)
- **Action:** Record explicit HR decisions on the **Candidate Leaderboard** (**HITL Gate 2**):
  - `SYN-001` (Elena Vance) -> **`ACCEPTED`** (*"Top Python/FastAPI/SQL/AWS fit"*)
  - `SYN-002` (Marcus Sterling) -> **`ACCEPTED`** (*"Strong Python/FastAPI/SQL backend fit"*)
  - `SYN-003` (Priya Nair-Demo) -> **`ON_HOLD`** (*"Strong Python/SQL/AWS data skills; hold for data platform role"*)
  - `SYN-004` (Liam O'Connor-Demo) -> **`ON_HOLD`** (*"Junior profile; keep on hold"*)
  - `SYN-005` (Chloe Dubois-Demo) -> **`REJECTED`** (*"Non-backend design profile"*)
  - `SYN-006` (Devon Sample-Null) -> **`REJECTED`** (*"Insufficient verifiable backend experience"*)
- **Key talking point:** All candidates default to `PENDING_REVIEW` until HR decides; every change appends an immutable row to `candidate_decisions` (enforced by partial unique index `idx_active_decision`) and marks any stale unsent drafts `SUPERSEDED`.

### Step 9 — Generate, Review, and Approve Personalized Email Drafts (~40s)
- **Action:** Open **Communication Center & Audit** (`autohire/ui/tab_communication.py`) and click **`Generate Communication Drafts`**.
- **What happens:**
  - LangGraph conditional routing (`_route_after_decisions`) and `generate_drafts_for_decided_candidates` pass **only** `ACCEPTED` (`SYN-001`, `SYN-002`) and `REJECTED` (`SYN-005`, `SYN-006`) to **Agent 3 (`PersonalizedCommunicator`)**, producing **4 drafts**:
    - `SYN-001` & `SYN-002`: `OFFER_NEXT_STEPS` citing verified strengths (`Python, FastAPI, SQL, REST APIs`), explicitly avoiding fabricated salary/start dates.
    - `SYN-005` & `SYN-006`: `REJECTION_FEEDBACK` respectfully citing unverified skill gaps.
  - **`SYN-003` and `SYN-004` (`ON_HOLD`) are strictly excluded** (`skipped_on_hold = 2`, zero drafts created).
- **Action:** Review, optionally edit, and approve the 4 drafts (**HITL Gate 3** — unapproved or `DISCARDED` drafts are rejected by `EmailDispatcher`).

### Step 10 — Execute `DRY_RUN` Dispatch & Export Delivery Audit CSV (~35s)
- **Action:** Confirm the sidebar badge shows **`DRY_RUN ONLY (Simulated Dispatch — No Real Emails Sent)`**, check the explicit HR confirmation checkbox (`hr_confirmed=True`), click **`Simulate DRY_RUN Dispatch`**, then inspect Step 4 (**Delivery Audit Log & CSV Export**) right below and click **`Download Delivery Audit CSV`**.
- **What to highlight:**
  - All 4 approved drafts log **`SIMULATED_SENT`** with `delivery_mode="DRY_RUN"`, UTC ISO-8601 timestamps, and `[DRY_RUN] Simulated dispatch — no external email sent.` (**zero real emails transmitted**).
  - Live `SMTP` transport is intentionally deferred in this build (`NotImplementedError` if `delivery_mode="SMTP"` is requested), keeping the demonstration 100% safe.
  - Download the UTF-8 Delivery Audit CSV showing `log_id`, `dispatched_at`, `external_applicant_id`, `email_type`, `delivery_mode`, `dispatch_status`, and `dispatched_by`.

---

## 3. Verified Expected Outputs (`SYN-001` through `SYN-006`)

Recorded from executing `autohire/demo_assets/synthetic_candidates.csv` + `python_backend_jd.txt` + `offline_mocks.py` against **real `sentence-transformers/all-MiniLM-L6-v2` FAISS**, **in-memory SQLite (`AutoHireDatabase(":memory:")`)**, **Python `calculate_candidate_score`**, and **LangGraph `StateGraph`**:

| Rank | Applicant ID | Candidate (Fictional) | Total Score | Skills (`/50`) | Exp (`/25`) | Proj (`/15`) | Edu (`/10`) | RRF Score | AI Advisory | Verified Matched Skills | Unverified in Resume | Demo HR Decision & `DRY_RUN` Audit |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- | :--- |
| **1** | `SYN-001` | Elena Vance (`elena.vance.demo@example.com`) | **98.5** | `50.0` | `25.0` | `15.0` | `8.5` | `0.078054` | `STRONG_FIT` | `Python`, `FastAPI`, `SQL`, `REST APIs`, `PostgreSQL`, `Docker`, `AWS` (`4/4` must, `3/3` nice) | *(None)* | `ACCEPTED` -> `OFFER_NEXT_STEPS` -> `SIMULATED_SENT` |
| **2** | `SYN-002` | Marcus Sterling (`marcus.sterling.demo@example.com`) | **85.83** | `43.33` | `24.0` | `10.0` | `8.5` | `0.079608` | `STRONG_FIT` | `Python`, `FastAPI`, `SQL`, `REST APIs`, `Docker` (`4/4` must, `1/3` nice) | `PostgreSQL`, `AWS` | `ACCEPTED` -> `OFFER_NEXT_STEPS` -> `SIMULATED_SENT` |
| **3** | `SYN-003` | Priya Nair-Demo (`priya.nair.demo@example.com`) | **81.17** | `36.67` | `21.0` | `15.0` | `8.5` | `0.077692` | `MODERATE_FIT` | `Python`, `FastAPI`*, `SQL`, `PostgreSQL`, `AWS` (`3/4` must, `2/3` nice) | `REST APIs`, `Docker` | `ON_HOLD` -> **Excluded** (`0` drafts, `0` logs) |
| **4** | `SYN-004` | Liam O'Connor-Demo (`liam.oconnor.demo@example.com`) | **45.5** | `20.0` | `10.5` | `10.0` | `5.0` | `0.075472` | `MODERATE_FIT` | `Python`, `REST APIs` (`2/4` must, `0/3` nice) | `FastAPI`, `SQL`, `PostgreSQL`, `Docker`, `AWS` | `ON_HOLD` -> **Excluded** (`0` drafts, `0` logs) |
| **5** | `SYN-006` | Devon Sample-Null (`devon.sample.demo@example.com`) | **24.0** | `10.0` | `9.0` | `0.0` | `5.0` | `0.073737` | `POTENTIAL_FIT` | `Python` (`1/4` must, `0/3` nice) | `FastAPI`, `SQL`, `REST APIs`, `PostgreSQL`, `Docker`, `AWS` | `REJECTED` -> `REJECTION_FEEDBACK` -> `SIMULATED_SENT` |
| **6** | `SYN-005` | Chloe Dubois-Demo (`chloe.dubois.demo@example.com`) | **10.0** | `0.0` | `0.0` | `5.0` | `5.0` | `0.073064` | `LOW_EVIDENCE_FIT` | *(None — `0` backend matches)* | `Python`, `FastAPI`, `SQL`, `REST APIs`, `PostgreSQL`, `Docker`, `AWS` | `REJECTED` -> `REJECTION_FEEDBACK` -> `SIMULATED_SENT` |

*\*Note on `SYN-003` (`FastAPI`):* Under deterministic offline heuristic mocking (`OfflineMockScreenerLLM`), word-boundary regex matching matches `"FastAPI"` inside the negated sentence `"No FastAPI or REST API backend services are listed in this profile."`, demonstrating directly in the UI why verbatim quote inspection and live semantic LLM evaluation matter.

### Sample CLI Output (`python -m autohire.graph --demo`)
Running `python -m autohire.graph --demo` runs a 3-candidate self-contained in-memory demo (`APP-101`, `APP-102` on hold, `APP-103` rejected) and prints:
1. Top scorecard JSON (`APP-101`: `total_score: 98.5`, `skill_score: 50.0`, `experience_score: 25.0`, `project_score: 15.0`, `education_score: 8.5`).
2. Only 2 generated drafts (`APP-101` `OFFER_NEXT_STEPS`, `APP-103` `REJECTION_FEEDBACK` — `APP-102` `ON_HOLD` excluded).
3. `DRY_RUN` Delivery Audit CSV with `dispatch_status=SIMULATED_SENT`.

---

## 4. Repeating the Demo Cleanly (Deduplication & DB Reset)

AutoHire AI enforces idempotency at every persistence boundary:

1. **Re-ingesting `synthetic_candidates.csv`:**
   - `applications` enforces `UNIQUE (candidate_id, resume_sha256)`.
   - Re-uploading the same 6-row CSV produces **`ingested_count=0`, `skipped_duplicates=6`**, creating zero duplicate rows in `candidates` or `applications`.
2. **Re-running `DRY_RUN` Dispatch:**
   - `dispatch_approved_emails()` checks existing `(application_id, job_id, email_type)` rows in `email_dispatch_logs` with `dispatch_status in ("SIMULATED_SENT", "SENT")`.
   - Attempting to dispatch the same 4 approved drafts a second time records **`sent_count=0`, `blocked_duplicate_count=4`** with **`BLOCKED_DUPLICATE`** rows in `email_dispatch_logs` (zero extra `SIMULATED_SENT` entries).
3. **How to Reset for a Clean Re-Demo:**
   - **CLI (`python -m autohire.graph --demo`):** Uses SQLite `:memory:` and an ephemeral FAISS index — always starts 100% clean on every invocation.
   - **Streamlit UI (`app.py`):** If using disk-backed persistence, stop Streamlit (`Ctrl+C`) and remove the local SQLite and AutoHire FAISS files before restarting:
     ```powershell
     Remove-Item -Force -ErrorAction SilentlyContinue .\data\autohire.db, .\data\autohire.db-wal, .\data\autohire.db-shm
     Remove-Item -Recurse -Force -ErrorAction SilentlyContinue .\vectorstore-autohire
     streamlit run app.py
     ```

---

## 5. Troubleshooting Tips

| Symptom | Root Cause | Fix |
| :--- | :--- | :--- |
| First run pauses 15–30s at `BertModel LOAD REPORT` / HF Hub warning | `HuggingFaceEmbeddings("sentence-transformers/all-MiniLM-L6-v2")` initializes weights on CPU and checks HuggingFace Hub | Normal on first load; Streamlit caches embeddings via `@st.cache_resource`. Set `$env:HF_HUB_OFFLINE="1"` once cached for instant offline starts. |
| `OpenAI API key is required...` when using live agents | `.env` has blank `OPENAI_API_KEY` and Live OpenAI mode was chosen | Switch to **Offline Demo Mode** (`offline_mocks.py`) for zero-key demos, or paste a valid `OPENAI_API_KEY` in `.env` / sidebar for live LLM mode. |
| `0 new candidates ingested` on re-upload | SHA-256 resume deduplication worked as designed (`skipped_duplicates == 6`) | Expected idempotent behavior; reset `./data/autohire.db` if you want a fresh run from zero. |
| `BLOCKED_DUPLICATE` during `DRY_RUN` dispatch | Same `(application_id, job_id, email_type)` was already dispatched as `SIMULATED_SENT` | Expected anti-spam guard; create a new job/decision or reset `./data/autohire.db`. |
| Scanned PDF shows warning during Bulk PDF upload | `pypdf` extracts embedded text only (no OCR) and skips `<20` non-whitespace chars | Expected graceful isolation (`PdfExtractionError`); convert scanned images with OCR externally or test with selectable-text PDFs from `data/supplementary-data/pdf-resumes/`. |
| `NotImplementedError` on `delivery_mode="SMTP"` | Live Gmail `SMTP` transport is intentionally deferred in this sprint | Keep `EMAIL_MODE=DRY_RUN` (the safe default). |
