# User Flows (`USER_FLOWS.md`): AutoHire AI

> **Document Status:** Planned Expansion Blueprint (Phase 0 Documentation)  
> **Scope:** End-to-end recruiter journeys across the 5 AutoHire AI Streamlit sections and human-in-the-loop (HITL) checkpoints.

---

## End-to-End Recruitment Journey Overview

```mermaid
flowchart LR
    U1["1. Ingest Applications"] --> U2["2. Create JD & Approve Rubric"]
    U2 --> U3["3. Run RAG Screening & Scoring"]
    U3 --> U4["4. Review Leaderboard & Evidence"]
    U4 --> U5["5. Record HR Decisions"]
    U5 -->|"ACCEPTED / REJECTED"| U6["6. Draft & Edit Emails"]
    U5 -->|"ON_HOLD"| H1["Suppress Outreach"]
    U6 --> U7["7. Approve & Dispatch Emails"]
    U7 --> U8["8. Review Audit & Export CSV"]
```

---

## Flow 1: HR Application Ingestion

**Actor:** Talent Acquisition Specialist / HR  
**Preconditions:** Application open on **Section 1: Application Ingestion**.  
**Goal:** Load candidate records from CSV, Bulk PDFs, or an optional public Google Sheets URL, store them in SQLite, and build/update the FAISS vectorstore.

```mermaid
flowchart TD
    Start(["Open Application Ingestion"]) --> Source{"Select Input Channel"}
    Source -->|"A. CSV Upload"| CSV["Upload Google Form or Legacy ID/Resume CSV"]
    Source -->|"B. Bulk PDF"| PDF["Upload Multiple .pdf Resumes"]
    Source -->|"C. Public Sheet URL"| Sheet["Paste Google Sheets Share URL"]
    CSV --> ValidateCSV{"Valid Columns?"}
    ValidateCSV -->|"No"| ErrCSV["Show Column Error & Mapping Hint"]
    ValidateCSV -->|"Yes"| Normalize["Normalize to ApplicantRecord"]
    PDF --> ParsePDF["Extract Text with pypdf per File"]
    ParsePDF --> CheckPDF{"Text Extracted?"}
    CheckPDF -->|"Corrupt or Empty"| WarnPDF["Log Warning & Skip Bad PDF"]
    CheckPDF -->|"Valid Text"| Normalize
    Sheet --> ConvertURL["Convert to CSV Export URL"]
    ConvertURL --> FetchHTTP{"HTTP 200 & CSV?"}
    FetchHTTP -->|"No / Private"| ErrSheet["Prompt Public Access or CSV Fallback"]
    FetchHTTP -->|"Yes"| Normalize
    Normalize --> Preview["Preview Table & Missing-Email Warnings"]
    Preview --> Persist["Click Save Applicants & Build FAISS Index"]
    Persist --> Index["Store in SQLite + Index Chunks in FAISS"]
    Index --> Done(["Ready for AI Screening"])
```

### Step-by-Step Journey
1. Recruiter chooses **CSV Upload**, **Bulk PDF**, or **Public Google Sheets URL** (or loads the default pre-configured dataset).
2. System validates records, assigns deterministic `external_applicant_id`s where absent, extracts fallback email/name metadata if missing, and flags missing emails.
3. Recruiter inspects the preview table and clicks **"Save Applicants & Build FAISS Index"**.
4. System persists normalized `candidates` and `applications` rows in SQLite and updates the FAISS cosine index via existing `ingest()` chunking (`chunk_size=1024, chunk_overlap=500`).

---

## Flow 2: Creating a Job Description & Approving the Rubric

**Actor:** HR / Hiring Manager  
**Preconditions:** Valid OpenAI API key configured; navigating to **Section 2: AI Screening**.  
**Goal:** Turn raw job description text into a validated, HR-approved evaluation rubric before screening begins.

```mermaid
flowchart TD
    Start(["Open AI Screening Section"]) --> InputJD["Enter or Select Job Description"]
    InputJD --> ClickExtract["Click Extract Structured Rubric"]
    ClickExtract --> Agent1["Agent 1 extracts Pydantic JDRubric"]
    Agent1 --> Valid{"Valid JSON Schema?"}
    Valid -->|"Error"| Retry["Show Parse Error & Allow Retry"]
    Valid -->|"Yes"| Display["Render Editable Rubric Form"]
    Display --> Edit{"HR Needs Changes?"}
    Edit -->|"Yes"| Modify["Edit Title, Must-Have, Nice-to-Have, Min Years"]
    Modify --> Approve["Click Approve Rubric"]
    Edit -->|"No"| Approve
    Approve --> SaveDB["Persist Rubric as APPROVED in SQLite"]
    SaveDB --> Unlock(["Unlock Candidate Screening"])
```

### Step-by-Step Journey
1. Recruiter pastes a JD (or picks a sample from `job_title_des.csv`) and clicks **"Extract Structured Rubric (Agent 1)"**.
2. **Agent 1 (`JDRubricExtractor`)** returns `job_title`, `must_have_skills`, `nice_to_have_skills`, `min_years_experience`, `required_qualifications`, and `evaluation_criteria`.
3. Recruiter reviews the extracted fields—adding, removing, or correcting skills/experience requirements if needed.
4. Recruiter clicks **"Approve Rubric"** (mandatory HITL Checkpoint 1). Screening remains locked until approved.

---

## Flow 3: Running Candidate Screening & Deterministic Scoring

**Actor:** HR  
**Preconditions:** At least 1 indexed applicant and an `APPROVED` rubric.  
**Goal:** Evaluate all applicants using RAG / RAG Fusion and compute deterministic 0–100 scores.

```mermaid
flowchart TD
    Start(["Click Run AI Screening"]) --> SelectMode["Read Sidebar RAG Mode: Generic or RAG Fusion"]
    SelectMode --> SubQ{"RAG Fusion?"}
    SubQ -->|"Yes"| GenQ["Generate 3-4 Sub-Queries via ChatBot"]
    SubQ -->|"No"| SingleQ["Use Approved JD Summary Query"]
    GenQ --> Loop["For Each Ingested Applicant"]
    SingleQ --> Loop
    Loop --> Retrieve["Retrieve Top Chunks + Full Resume Text"]
    Retrieve --> Agent2["Agent 2 Extracts Structured Evidence & Tier Ratings"]
    Agent2 --> CheckQuote{"Non-Empty Verbatim Quotes?"}
    CheckQuote -->|"Missing Quote"| ZeroSkill["Exclude Uncited Skill from Credit"]
    CheckQuote -->|"Verified Quote"| ScorePy["Python Deterministic Scorer: 50/25/15/10"]
    ZeroSkill --> ScorePy
    ScorePy --> SaveRes["Persist Scorecard to SQLite screening_results"]
    SaveRes --> Next{"More Applicants?"}
    Next -->|"Yes"| Loop
    Next -->|"No"| Finish(["Show Summary & Link to Leaderboard"])
```

### Error Handling Path
- If OpenAI times out or fails schema parsing on one candidate, the system logs the per-candidate error, keeps processing remaining applicants, and offers a **"Retry Failed Candidates"** button.

---

## Flow 4: Reviewing Candidate Scores & Supporting Evidence

**Actor:** HR / Hiring Manager  
**Preconditions:** Screening completed for active job/rubric; user opens **Section 3: Candidate Leaderboard**.

```mermaid
flowchart TD
    Start(["Open Candidate Leaderboard"]) --> LoadTable["Load Ranked Candidates from SQLite"]
    LoadTable --> Filter["Filter by Status, Min Score, or Search"]
    Filter --> Select["Select Candidate Row"]
    Select --> Scorecard["Render Candidate Scorecard"]
    Scorecard --> Inspect["Inspect 50/25/15/10 Breakdown & Matched Skills"]
    Inspect --> Unverified["Inspect Unverified in Resume Skills"]
    Unverified --> Evidence["Read Verbatim Resume Evidence Quotes"]
    Evidence --> FullText["Optional: Expand Full Resume Text"]
    FullText --> DecisionGate(["Proceed to HR Decision Selector"])
```

---

## Flow 5: Accepting or Rejecting Candidates

**Actor:** HR / Hiring Manager  
**Preconditions:** Candidate Scorecard open on **Candidate Leaderboard**.  
**Goal:** Explicitly record `ACCEPTED` or `REJECTED` decision in SQLite audit log.

```mermaid
flowchart TD
    Start(["Review Candidate Scorecard"]) --> Choice{"Select Final HR Decision"}
    Choice -->|"Accept"| Acc["Select ACCEPTED + Optional Note"]
    Choice -->|"Reject"| Rej["Select REJECTED + Optional Note"]
    Acc --> Save["Click Save HR Decision"]
    Rej --> Save
    Save --> CheckPrev{"Prior Draft Exists?"}
    CheckPrev -->|"Decision Changed"| Invalidate["Mark Prior Unsent Drafts SUPERSEDED"]
    CheckPrev -->|"First Decision"| AuditLog["Insert Immutable Row in candidate_decisions"]
    Invalidate --> AuditLog
    AuditLog --> Refresh["Update Leaderboard Badge & Communication Eligibility"]
```

---

## Flow 6: Keeping Candidates On Hold (`ON_HOLD` Suppression)

**Actor:** HR / Hiring Manager  
**Goal:** Defer final decision while guaranteeing that `ON_HOLD` candidates never receive offer or rejection emails.

```mermaid
flowchart TD
    Start(["Review Borderline Candidate"]) --> SelectHold["Select ON_HOLD + Rationale"]
    SelectHold --> SaveHold["Save Decision in candidate_decisions"]
    SaveHold --> OpenComm["Navigate to Communication Center"]
    OpenComm --> FilterAgent3["Agent 3 Queries Eligible Candidates"]
    FilterAgent3 --> CheckStatus{"Status == ACCEPTED or REJECTED?"}
    CheckStatus -->|"No: ON_HOLD or PENDING_REVIEW"| Skip["Strictly Exclude from Draft Generation & Dispatch"]
    Skip --> ShowBadge["Display On Hold Excluded Count in UI"]
```

---

## Flow 7: Generating & Editing Personalized Email Drafts

**Actor:** HR  
**Preconditions:** One or more candidates marked `ACCEPTED` or `REJECTED`; user opens **Section 4: Communication Center**.

```mermaid
flowchart TD
    Start(["Open Communication Center"]) --> Trigger["Click Generate Personalized Drafts"]
    Trigger --> QueryEligible["Fetch ACCEPTED & REJECTED Candidates"]
    QueryEligible --> CheckEmail{"Candidate Has Valid Email?"}
    CheckEmail -->|"No"| WarnEmail["Flag Missing Email — Cannot Draft/Dispatch"]
    CheckEmail -->|"Yes"| RouteType{"HR Decision Status"}
    RouteType -->|"ACCEPTED"| DraftOffer["Agent 3 Drafts Offer / Next Steps citing Strengths"]
    RouteType -->|"REJECTED"| DraftRej["Agent 3 Drafts Respectful Rejection + Skill Gap Feedback"]
    DraftOffer --> StoreDraft["Save Draft as DRAFT in SQLite"]
    DraftRej --> StoreDraft
    StoreDraft --> ReviewUI["HR Previews & Edits Subject/Body"]
    ReviewUI --> Action{"HR Draft Action"}
    Action -->|"Approve"| MarkApp["Set approval_status = APPROVED"]
    Action -->|"Discard"| MarkDis["Set approval_status = DISCARDED"]
```

---

## Flow 8: Approving Bulk Dispatch (`DRY_RUN` vs. `SMTP`)

**Actor:** HR  
**Preconditions:** At least one `email_drafts` record has `approval_status = 'APPROVED'`.

```mermaid
flowchart TD
    Start(["Open Dispatch Control Panel"]) --> Mode{"Select Delivery Mode"}
    Mode -->|"Default"| Dry["DRY_RUN Mode Selected"]
    Mode -->|"Optional"| Live{"SMTP Credentials Configured?"}
    Live -->|"No"| BlockLive["Disable SMTP & Show .env Setup Guide"]
    Live -->|"Yes"| ConfirmLive["Show Live Send Warning Banner"]
    Dry --> ConfirmBox["HR Checks Dispatch Confirmation Box"]
    ConfirmLive --> ConfirmBox
    ConfirmBox --> ClickSend["Click Dispatch Approved Emails"]
    ClickSend --> FilterApp["Fetch ONLY approval_status == APPROVED Drafts"]
    FilterApp --> DupCheck{"Already SENT via SMTP for Application + Job + Type?"}
    DupCheck -->|"Yes"| LogDup["Log BLOCKED_DUPLICATE & Skip"]
    DupCheck -->|"No"| Exec{"Mode == DRY_RUN?"}
    Exec -->|"Yes"| Sim["Simulate Dispatch & Log SIMULATED_SENT"]
    Exec -->|"No"| SendSMTP["Send via Gmail SMTP TLS & Log SENT or FAILED"]
    Sim --> Done(["Update Progress & Refresh Audit Logs"])
    SendSMTP --> Done
    LogDup --> Done
```

---

## Flow 9: Reviewing Delivery Logs & Exporting Audit CSV

**Actor:** HR / Compliance Reviewer  
**Preconditions:** At least one dispatch batch executed; user opens **Section 5: Delivery Audit**.

```mermaid
flowchart TD
    Start(["Open Delivery Audit Section"]) --> LoadLogs["Query email_dispatch_logs + candidate_decisions"]
    LoadLogs --> Filter["Filter by Mode, Status, or Email Type"]
    Filter --> Inspect["Verify SIMULATED_SENT vs SENT Badges & Error Messages"]
    Inspect --> ClickExport["Click Download Delivery Audit CSV"]
    ClickExport --> GenerateCSV["Serialize Filtered Audit Rows to UTF-8 CSV"]
    GenerateCSV --> Download(["Browser Downloads autohire_delivery_audit.csv"])
```
