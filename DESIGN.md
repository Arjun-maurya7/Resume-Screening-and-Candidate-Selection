# UI/UX Design Guidelines (`DESIGN.md`): AutoHire AI

> **Document Status:** Planned Expansion Blueprint (Phase 0 Documentation)  
> **UI Framework:** Streamlit (`app.py`, evolving the visual foundation in `demo/interface.py`)

---

## 1. Design Philosophy

AutoHire AI transitions from a single-column conversational chatbot (`demo/interface.py`) into a **clean, evidence-first Recruitment SaaS Dashboard**.

1. **Clarity Over Decoration:** Every screen serves a clear stage of the recruitment pipeline. Avoid heavy custom JS animations or cluttered charts that slow Streamlit reruns.
2. **Visual Continuity with Existing Repo:** Preserve the refined **Dark Slate & Teal** banner and `.status-card` KPI aesthetic already introduced in `demo/interface.py` (`#0f172a` → `#1e293b` → `#0f766e`), adapting it cleanly for multi-section recruitment workflows.
3. **Evidence-First Transparency:** Scores are never black-box numbers. Every candidate score sits alongside its 4-part weighted breakdown (`50% / 25% / 15% / 10%`), skill chips, and verbatim resume quotes.
4. **Guardrails Through Visual Hierarchy:** Critical human checkpoints (Rubric Approval, Hiring Status Selection, Draft Approval, and Live `SMTP` vs `DRY_RUN` Dispatch) use unmistakable badges, explicit confirmation buttons, and warning callouts.

---

## 2. Dashboard Structure & Global Layout

### 2.1 Page Configuration
- `page_title="AutoHire AI — Recruitment Automation"`
- `page_icon="🎯"`
- `layout="wide"`
- `initial_sidebar_state="expanded"`
- Container max-width expanded slightly from `1100px` (`demo/interface.py`) to `1280px` to accommodate leaderboard tables and side-by-side scorecard/email previews.

### 2.2 Persistent Global Chrome

```text
+-----------------------------------------------------------------------------------+
| SIDEBAR (Control Panel)      | HERO BANNER: AutoHire AI + Active Role Pill        |
|                              +----------------------------------------------------+
| 🔑 OpenAI API Status         | KPI STRIP: [Applicants] [Screened] [Accepted] [Mode]
| 🧠 Model & RAG Mode          +----------------------------------------------------+
|    (Generic RAG / RAG Fusion)| HORIZONTAL STEPPER / NAV TABS:                     |
| 📋 Active Job Description    | [1. Ingestion] [2. AI Screening] [3. Leaderboard]  |
|    (Selector / Create New)   | [4. Communication Center] [5. Delivery Audit]      |
| 📬 Delivery Mode Badge       +----------------------------------------------------+
|    (DRY_RUN / LIVE SMTP)     |                                                    |
| ℹ️ Existing Demo Link / Info |           ACTIVE SECTION WORKSPACE                 |
+------------------------------+----------------------------------------------------+
```

### 2.3 Navigation Model
- **Primary Navigation:** Top-level horizontal radio/tab bar (`st.tabs` or stateful `st.segmented_control` / `st.radio(..., horizontal=True)` backed by `st.session_state.active_section`) across the **5 Major Sections**:
  1. `1. Application Ingestion`
  2. `2. AI Screening`
  3. `3. Candidate Leaderboard`
  4. `4. Communication Center`
  5. `5. Delivery Audit`
- **Why stateful navigation over passive `st.tabs`:** Using stateful navigation (or synced `st.session_state.active_section`) prevents accidental loss of screen context when clicking "Approve & Proceed to Screening" or "Send Accepted/Rejected to Communication Center".
- **Top Workflow Stepper & KPI Strip:** 4 `.status-card` metrics mirroring `demo/interface.py`:
  1. **Applicants Loaded:** e.g., `228` (plus source badge: CSV / PDF / Sheets)
  2. **Active Rubric:** Job title + `Approved` / `Draft` / `Not Set`
  3. **Decisions Logged:** `Accepted / Rejected / On Hold` counts
  4. **Email Dispatch Mode:** `DRY_RUN (Safe)` or `LIVE SMTP (Active)`

---

## 3. Five Application Sections — Detailed UI Specifications

### Section 1: Application Ingestion

**Goal:** Load candidates cleanly from CSV, bulk PDFs, or optional public Google Sheets without losing existing `demo` CSV compatibility.

- **Source Selector (3 Sub-Tabs):**
  - **Tab A — CSV Upload (Google Form / Legacy):**
    - File uploader accepting `.csv`.
    - Helper caption listing supported schemas:
      - Google Form export: `Applicant ID`, `Name`, `Email`, `Role`, `Resume`
      - Legacy baseline: `ID`, `Resume` (plus optional quick-load button for preloaded `DATA_PATH`, e.g., `pdf-resumes.csv` or `synthetic-resumes.csv`).
    - Column-mapping expander if uploaded headers differ slightly (e.g., `Full Name` → `Name`).
  - **Tab B — Bulk PDF Upload:**
    - Multi-file uploader (`accept_multiple_files=True`, `type=["pdf"]`).
    - Optional target `Applied Role` text field applied to the uploaded batch.
    - Per-file extraction summary badge: `Parsed (N chars)` vs `Warning: Empty/Corrupt PDF skipped`.
  - **Tab C — Public Google Sheets URL (Optional):**
    - Text input for public share URL (`https://docs.google.com/spreadsheets/d/...`).
    - "Fetch & Preview Sheet" button converting URL to CSV export format without OAuth.
- **Ingestion Action & Preview Panel:**
  - Summary metric cards: `Valid Records`, `Missing Email Warnings`, `Duplicates Skipped`.
  - Interactive `st.dataframe` preview (`Applicant ID`, `Name`, `Email`, `Applied Role`, `Source`, `Resume Preview (120 chars)`).
  - Primary CTA: **"Save Applicants & Build FAISS Index"** with `st.progress` bar for embedding generation.

---

### Section 2: AI Screening

**Goal:** Convert a raw Job Description into an HR-approved rubric (Agent 1) and run grounded RAG Fusion screening + deterministic scoring (Agent 2).

- **Sub-Panel A — Job Description & Agent 1 (Rubric Extraction):**
  - Load sample JD dropdown (optional quick-fill from `data/supplementary-data/job_title_des.csv`) or paste custom JD into `st.text_area`.
  - Button: **"Extract Structured Rubric (Agent 1)"** with spinner.
  - **Rubric Review & Approval Card (Checkpoint 1):**
    - Editable fields pre-populated from Agent 1 Pydantic output:
      - `Job Title` (`st.text_input`)
      - `Min Years Experience` (`st.number_input`)
      - `Must-Have Skills` (comma-separated / tag editor)
      - `Nice-to-Have Skills` (comma-separated / tag editor)
      - `Required Qualifications` & `Evaluation Criteria` (`st.text_area` / list editor)
    - Primary CTA: **"Approve Rubric for Screening"** (locks/persists approved rubric version in SQLite and shows green `Approved` badge).
- **Sub-Panel B — Agent 2 (RAG Screening & Deterministic Scoring):**
  - Pre-flight summary: `"Screening {N} applicants against approved rubric '{job_title}' using {rag_mode}"`.
  - Option toggle: `Screen All Ingested Applicants` (default) or `Screen Top K Retrieval Candidates` (for huge datasets).
  - Primary CTA: **"Run AI Screening & Scoring"** (disabled until rubric is approved and applicants exist).
  - Real-time `st.progress(i / total)` bar showing `"Screening Applicant {id} ({i}/{total})..."` plus non-blocking per-candidate error log if any single record fails.
  - Completion banner with button: **"View Candidate Leaderboard →"**.

---

### Section 3: Candidate Leaderboard

**Goal:** Enable recruiters to compare ranked candidates, audit scorecards & verbatim resume evidence, and record final human decisions.

- **Filter & Summary Bar:**
  - Quick KPI chips: `Total Screened`, `Avg Score`, `Accepted`, `Rejected`, `On Hold`, `Pending Review`.
  - Filter controls: Search by Name/ID, Status multi-select (`PENDING_REVIEW`, `ACCEPTED`, `REJECTED`, `ON_HOLD`), Minimum Score slider (`0–100`).
- **Master-Detail Split Layout (Recommended: 55% Left Table / 45% Right Scorecard, or Top Table + Focused Scorecard Drawer):**
  - **Leaderboard Table (`st.dataframe` with row selection or clickable selectbox):**
    - Columns: `Rank`, `Applicant ID`, `Name`, `Applied Role`, `Total Score` (0–100 badge/bar), `Skills (50)`, `Exp (25)`, `Proj (15)`, `Edu (10)`, `AI Recommendation`, `HR Status`.
  - **Candidate Scorecard Panel (Detailed View for Selected Candidate):**
    - Header: Candidate Name, Applicant ID, Email (warning badge if missing), Applied Role, Total Score pill (`84.5 / 100`), Current HR Status pill.
    - **4-Dimension Deterministic Score Breakdown:**
      - `Technical Skills`: `XX.X / 50.0` (progress bar)
      - `Relevant Experience`: `XX.X / 25.0` (progress bar)
      - `Project Relevance`: `XX.X / 15.0` (progress bar)
      - `Education & Qualifications`: `XX.X / 10.0` (progress bar)
    - **Skills Verification Grid (2 columns):**
      - ✅ **Matched Skills (Verified):** Skill pill + verbatim quote tooltip/list.
      - ⚠️ **Unverified / Missing Skills:** Neutral amber/slate pill labeled `"Unverified in Resume"` (never red "Disqualified").
    - **Supporting Resume Evidence:** Styled verbatim quote callouts (`> "..."`) mapped to resume sections, plus expandable **"View Full Extracted Resume Text"**.
    - **AI Evaluation Explanation & Advisory Recommendation:** Clearly badged `"AI Advisory — Requires HR Decision"`.
    - **Human Decision Control Box:**
      - Radio / Segmented selector: `ACCEPTED` | `REJECTED` | `ON_HOLD`
      - Optional `Decision Rationale / HR Notes` text input.
      - **"Save HR Decision"** button → persists to SQLite `candidate_decisions`, refreshes KPI counts, and logs audit timestamp.

---

### Section 4: Communication Center

**Goal:** Draft personalized outreach via Agent 3, enforce human review/editing/approval of every draft, and execute safe bulk dispatch.

- **Eligibility Banner:**
  - Displays live counts:
    - `Accepted (Offer / Next Steps Eligible): X`
    - `Rejected (Constructive Feedback Eligible): Y`
    - `On Hold (Excluded from Emails): Z` (explicitly grayed info badge confirming `ON_HOLD` candidates receive no email)
    - `Missing Email Address Warnings: W`
- **Step 1 — Generate Drafts (Agent 3):**
  - Primary CTA: **"Generate Personalized Drafts for Decided Candidates"**.
  - Runs Agent 3 only for `ACCEPTED` and `REJECTED` candidates without active approved/sent drafts.
- **Step 2 — Draft Review, Inline Editing & Approval:**
  - Filter tabs: `All Drafts`, `Accepted (Offer)`, `Rejected (Feedback)`, `Approved Ready`.
  - Per-candidate expandable card or two-column list + editor:
    - Header: `[OFFER_NEXT_STEPS]` or `[REJECTION_FEEDBACK]` badge + Candidate Name + Email + Approval Status (`DRAFT` / `APPROVED` / `DISCARDED`).
    - Editable `Subject` (`st.text_input`) and `Body` (`st.text_area`, height ~220px).
    - Action buttons per draft:
      - **"Save & Approve Draft"** (green primary)
      - **"Discard Draft"** (secondary)
  - Batch convenience button: **"Approve All Unedited Drafts"** (still requires explicit click; clearly warns user to review before approving).
- **Step 3 — Dispatch Control Panel:**
  - Mode Selector:
    - `DRY_RUN (Simulated — Default)` — Sky-blue banner: *"Dry-Run Mode active. No external emails will be sent; full audit records will be generated."*
    - `SMTP (Live Gmail Delivery)` — Amber/Red warning banner: *"LIVE SMTP MODE. Approved drafts will be transmitted to real candidate email addresses."* Automatically disabled with clear setup instructions if `SMTP_EMAIL` / `SMTP_PASSWORD` are unset.
  - Explicit confirmation checkbox: `"I confirm I have reviewed the approved drafts and authorize bulk dispatch in [MODE] mode."`
  - Primary CTA: **"Dispatch Approved Emails"** with progress bar and real-time per-recipient status (`SIMULATED_SENT`, `SENT`, `FAILED`, `BLOCKED_DUPLICATE`).

---

### Section 5: Delivery Audit

**Goal:** Provide complete operational visibility, compliance traceability, and downloadable CSV audit reports.

- **Summary KPI Row:**
  - `Total Dispatches`, `Simulated Sent`, `Live Sent`, `Failed / Blocked Duplicates`.
- **Audit Log Table:**
  - Filters: `Delivery Mode` (`ALL`, `DRY_RUN`, `SMTP`), `Status`, `Email Type`.
  - Columns: `Timestamp (UTC)`, `Applicant ID`, `Candidate Name`, `Recipient Email`, `Email Type`, `Mode` (`DRY_RUN` / `SMTP`), `Status`, `Details / Error`.
  - Clear visual distinction: `DRY_RUN` rows clearly tagged `[SIMULATED]`.
- **Decision History Audit Sub-Tab:**
  - Shows immutable `candidate_decisions` log (`Timestamp`, `Applicant ID`, `Previous Status`, `New Status`, `Reason`, `Decided By`).
- **Export Action:**
  - **"Download Delivery Audit CSV"** (`st.download_button`) exporting `autohire_delivery_audit_<timestamp>.csv`.

---

## 4. Visual Design Tokens (Color & Typography)

### 4.1 Color Palette

| Token | Hex | Usage |
| :--- | :--- | :--- |
| **Primary Dark Slate** | `#0f172a` | Hero banner gradient start, high-contrast headers |
| **Secondary Slate** | `#1e293b` | Hero banner mid-tone, sidebar/card dark accents |
| **Brand Teal** | `#0f766e` | Hero gradient accent, active primary workflow actions |
| **Accepted / Approved** | `#16a34a` (bg `#dcfce7`) | `ACCEPTED` candidate badge, `APPROVED` rubric/draft badge, `SENT` status |
| **Rejected / Error** | `#dc2626` (bg `#fee2e2`) | `REJECTED` decision badge, `FAILED` SMTP status, live-mode warning border |
| **On Hold / Warning** | `#d97706` (bg `#fef3c7`) | `ON_HOLD` badge, unverified skill tag, missing email warning |
| **Dry-Run / Info** | `#0284c7` (bg `#e0f2fe`) | `DRY_RUN` / `SIMULATED_SENT` badge, informational callouts |
| **Neutral / Pending** | `#64748b` (bg `#f1f5f9`) | `PENDING_REVIEW`, `DISCARDED`, secondary metadata labels |

### 4.2 Typography
- **Font Family:** Streamlit clean sans-serif stack (`"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`); monospace (`"JetBrains Mono", monospace`) for `Applicant ID`, scores, and audit timestamps.
- **Hierarchy:**
  - Page Hero `<h1>`: `1.75rem`, weight `700`, tracking `-0.02em` (matching `demo/interface.py`).
  - Section Title `<h2>`: `1.35rem`, weight `600`.
  - Card Metric Value: `1.15rem–1.5rem`, weight `700`.
  - Card Uppercase Label: `0.72rem`, uppercase, tracking `0.05em` (`.status-label` from `demo/interface.py`).

---

## 5. User Interaction Patterns & Feedback

1. **Non-Blocking Progress Feedback:** Long operations (FAISS embedding indexing, batch RAG screening, bulk email dispatch) must always show `st.progress` + current item caption rather than a frozen spinner.
2. **Idempotent Buttons & Guardrails:**
   - Screening button disabled until rubric is `APPROVED`.
   - Dispatch button disabled unless >= 1 draft is `APPROVED` and confirmation checkbox is checked.
   - Changing a candidate's decision from `ACCEPTED` to `REJECTED` automatically flags stale un-dispatched drafts so HR doesn't accidentally send an offer email after rejecting a candidate.
3. **Resilient Error Messaging:**
   - Missing API key → friendly sidebar prompt + status card (`Key Required`) without stack traces.
   - Partial failures (e.g., 1 corrupt PDF out of 20, or 1 invalid email address out of 15) → `st.warning` listing exact failed items while celebrating successful items via `st.success`.
4. **No Cached Key Validation Overhead:** Unlike `demo/interface.py:300-306` (which calls `openai.chat.completions.create` and `openai.models.list()` on every rerun), AutoHire AI validates the OpenAI key once when changed and caches verification status in `st.session_state`.
