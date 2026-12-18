# Database Schema (`DATABASE_SCHEMA.md`): AutoHire AI

> **Document Status:** Planned Expansion Blueprint (Phase 0 Documentation)  
> **Current State:** Existing `demo/interface.py` has **no database**; all data lives ephemerally in `st.session_state.df` and `st.session_state.chat_history`.  
> **Planned State:** Normalized **SQLite 3** database (`./data/autohire.db` by default, configurable via `SQLITE_DB_PATH`) with `PRAGMA foreign_keys = ON` and `PRAGMA journal_mode = WAL`.

---

## 1. Entity-Relationship Diagram

```mermaid
erDiagram
    candidates ||--o{ applications : "submits"
    job_descriptions ||--o{ jd_rubrics : "defines"
    job_descriptions ||--o{ applications : "targets (optional)"
    job_descriptions ||--o{ workflow_executions : "tracks"
    applications ||--o{ screening_results : "evaluated_in"
    jd_rubrics ||--o{ screening_results : "scored_against"
    job_descriptions ||--o{ screening_results : "belongs_to"
    applications ||--o{ candidate_decisions : "receives_status"
    job_descriptions ||--o{ candidate_decisions : "for_role"
    applications ||--o{ email_drafts : "addressed_to"
    job_descriptions ||--o{ email_drafts : "for_role"
    candidate_decisions ||--o{ email_drafts : "triggers"
    email_drafts ||--o{ email_dispatch_logs : "dispatched_via"
    applications ||--o{ email_dispatch_logs : "sent_to"
    job_descriptions ||--o{ email_dispatch_logs : "for_role"

    candidates {
        INTEGER id PK
        TEXT external_applicant_id UK
        TEXT full_name
        TEXT email
        TEXT phone
        TEXT created_at
        TEXT updated_at
    }

    job_descriptions {
        INTEGER id PK
        TEXT title
        TEXT raw_description
        TEXT status
        TEXT created_at
        TEXT updated_at
    }

    jd_rubrics {
        INTEGER id PK
        INTEGER job_id FK
        INTEGER version
        TEXT job_title
        TEXT must_have_skills_json
        TEXT nice_to_have_skills_json
        REAL min_years_experience
        TEXT required_qualifications_json
        TEXT evaluation_criteria_json
        TEXT approval_status
        TEXT approved_by
        TEXT approved_at
        TEXT created_at
    }

    applications {
        INTEGER id PK
        INTEGER candidate_id FK
        INTEGER job_id FK
        TEXT applied_role
        TEXT source_type
        TEXT source_ref
        TEXT resume_text
        TEXT resume_sha256
        TEXT resume_metadata_json
        INTEGER faiss_indexed
        TEXT ingested_at
    }

    screening_results {
        INTEGER id PK
        INTEGER application_id FK
        INTEGER job_id FK
        INTEGER rubric_id FK
        TEXT rag_mode
        REAL retrieval_rrf_score
        REAL total_score
        REAL skill_score
        REAL experience_score
        REAL project_score
        REAL education_score
        TEXT matched_skills_json
        TEXT missing_skills_json
        TEXT supporting_evidence_json
        TEXT experience_assessment
        TEXT project_relevance
        TEXT education_assessment
        TEXT evaluation_explanation
        TEXT review_recommendation
        TEXT llm_model
        TEXT screened_at
    }

    candidate_decisions {
        INTEGER id PK
        INTEGER application_id FK
        INTEGER job_id FK
        TEXT previous_status
        TEXT decision_status
        TEXT decided_by
        TEXT decision_reason
        INTEGER is_active
        TEXT decided_at
    }

    email_drafts {
        INTEGER id PK
        INTEGER application_id FK
        INTEGER job_id FK
        INTEGER decision_id FK
        TEXT email_type
        TEXT recipient_email
        TEXT subject
        TEXT body_text
        INTEGER is_edited
        TEXT approval_status
        TEXT approved_by
        TEXT approved_at
        TEXT created_at
        TEXT updated_at
    }

    email_dispatch_logs {
        INTEGER id PK
        INTEGER draft_id FK
        INTEGER application_id FK
        INTEGER job_id FK
        TEXT recipient_email
        TEXT email_type
        TEXT delivery_mode
        TEXT dispatch_status
        TEXT smtp_response
        TEXT error_message
        TEXT dispatched_by
        TEXT dispatched_at
    }

    workflow_executions {
        INTEGER id PK
        TEXT thread_id UK
        INTEGER job_id FK
        TEXT current_stage
        TEXT workflow_status
        TEXT checkpoint_state_json
        TEXT error_details
        TEXT started_at
        TEXT updated_at
        TEXT completed_at
    }
```

---

## 2. Design Principles (Avoiding Duplication & Enforcing Auditability)

1. **Single Source of Candidate Identity (`candidates`):** Candidate PII (`full_name`, `email`, `phone`, `external_applicant_id`) lives exclusively in `candidates`. `applications`, `screening_results`, `candidate_decisions`, `email_drafts`, and `email_dispatch_logs` reference `candidate_id` / `application_id` via foreign keys rather than duplicating candidate attributes (except `email_dispatch_logs.recipient_email` and `email_drafts.recipient_email`, which snapshot the destination address used at dispatch time for compliance auditing).
2. **Immutable Decision Trail (`candidate_decisions`):** Status changes insert a new row with `is_active = 1` and flip the prior active row to `is_active = 0` inside one SQLite transaction. A partial unique index enforces at most one active decision per `(application_id, job_id)`.
3. **Duplicate Email Prevention (`email_dispatch_logs`):** A partial unique index on `(application_id, job_id, email_type) WHERE delivery_mode = 'SMTP' AND dispatch_status = 'SENT'` guarantees at the database level that a real email cannot be dispatched twice for the same decision outcome.

---

## 3. Detailed Table Specifications & DDL

### 3.1 `candidates`
Stores unique applicant identity records decoupled from individual resume submissions.

| Column | Type | Nullable | Default | Constraints / Keys | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | NO | Auto | `PRIMARY KEY AUTOINCREMENT` | Internal surrogate PK |
| `external_applicant_id` | `TEXT` | NO | — | `UNIQUE NOT NULL` | ID from CSV (`ID` / `Applicant ID`) or generated ID (e.g., `PDF-0001`) |
| `full_name` | `TEXT` | YES | `NULL` | — | Applicant name (nullable for legacy `[ID, Resume]` CSVs) |
| `email` | `TEXT` | YES | `NULL` | — | Applicant email (from CSV/Sheets or regex extraction) |
| `phone` | `TEXT` | YES | `NULL` | — | Optional phone number |
| `created_at` | `TEXT` | NO | UTC ISO | `NOT NULL` | Creation timestamp |
| `updated_at` | `TEXT` | NO | UTC ISO | `NOT NULL` | Last update timestamp |

### 3.2 `job_descriptions`
Stores raw job postings authored or imported by HR.

| Column | Type | Nullable | Default | Constraints / Keys | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | NO | Auto | `PRIMARY KEY AUTOINCREMENT` | Job PK |
| `title` | `TEXT` | NO | — | `NOT NULL` | Working job title |
| `raw_description` | `TEXT` | NO | — | `NOT NULL` | Raw JD text pasted or imported |
| `status` | `TEXT` | NO | `'ACTIVE'` | `CHECK(status IN ('ACTIVE','ARCHIVED'))` | Lifecycle status |
| `created_at` | `TEXT` | NO | UTC ISO | `NOT NULL` | Creation timestamp |
| `updated_at` | `TEXT` | NO | UTC ISO | `NOT NULL` | Last update timestamp |

### 3.3 `jd_rubrics`
Stores versioned Pydantic `JDRubric` outputs extracted by Agent 1 and reviewed/approved by HR.

| Column | Type | Nullable | Default | Constraints / Keys | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | NO | Auto | `PRIMARY KEY AUTOINCREMENT` | Rubric PK |
| `job_id` | `INTEGER` | NO | — | `FOREIGN KEY -> job_descriptions(id) ON DELETE CASCADE` | Parent JD |
| `version` | `INTEGER` | NO | `1` | `UNIQUE(job_id, version)` | Incremental rubric version |
| `job_title` | `TEXT` | NO | — | `NOT NULL` | Extracted/edited job title |
| `must_have_skills_json` | `TEXT` | NO | `'[]'` | `NOT NULL` | JSON array of must-have skills |
| `nice_to_have_skills_json` | `TEXT` | NO | `'[]'` | `NOT NULL` | JSON array of nice-to-have skills |
| `min_years_experience` | `REAL` | NO | `0.0` | `CHECK(min_years_experience >= 0)` | Minimum years required |
| `required_qualifications_json` | `TEXT` | NO | `'[]'` | `NOT NULL` | JSON array of education/certifications |
| `evaluation_criteria_json` | `TEXT` | NO | `'[]'` | `NOT NULL` | JSON array of qualitative criteria |
| `approval_status` | `TEXT` | NO | `'DRAFT'` | `CHECK(approval_status IN ('DRAFT','APPROVED','SUPERSEDED'))` | HITL Checkpoint 1 state |
| `approved_by` | `TEXT` | YES | `NULL` | — | Recruiter identifier |
| `approved_at` | `TEXT` | YES | `NULL` | — | Approval UTC timestamp |
| `created_at` | `TEXT` | NO | UTC ISO | `NOT NULL` | Creation timestamp |

### 3.4 `applications`
Stores ingested resume submissions and links to `candidates` and optional `job_descriptions`.

| Column | Type | Nullable | Default | Constraints / Keys | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | NO | Auto | `PRIMARY KEY AUTOINCREMENT` | Application PK |
| `candidate_id` | `INTEGER` | NO | — | `FOREIGN KEY -> candidates(id) ON DELETE CASCADE` | Candidate link |
| `job_id` | `INTEGER` | YES | `NULL` | `FOREIGN KEY -> job_descriptions(id) ON DELETE SET NULL` | Optional target JD |
| `applied_role` | `TEXT` | YES | `NULL` | — | Applied role string from CSV/PDF batch |
| `source_type` | `TEXT` | NO | — | `CHECK(source_type IN ('CSV','PDF_BULK','GOOGLE_SHEETS'))` | Ingestion channel |
| `source_ref` | `TEXT` | YES | `NULL` | — | Original filename or Sheet ID |
| `resume_text` | `TEXT` | NO | — | `NOT NULL` | Extracted/normalized resume plain text |
| `resume_sha256` | `TEXT` | NO | — | `NOT NULL` | Content hash for deduplication |
| `resume_metadata_json` | `TEXT` | NO | `'{}'` | `NOT NULL` | JSON metadata (page count, extra CSV columns, warnings) |
| `faiss_indexed` | `INTEGER` | NO | `0` | `CHECK(faiss_indexed IN (0,1))` | Whether indexed in active FAISS store |
| `ingested_at` | `TEXT` | NO | UTC ISO | `NOT NULL` | Ingestion timestamp |

### 3.5 `screening_results`
Stores Agent 2 evidence assessments and deterministic Python 50/25/15/10 scores.

| Column | Type | Nullable | Default | Constraints / Keys | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | NO | Auto | `PRIMARY KEY AUTOINCREMENT` | Result PK |
| `application_id` | `INTEGER` | NO | — | `FOREIGN KEY -> applications(id) ON DELETE CASCADE` | Screened application |
| `job_id` | `INTEGER` | NO | — | `FOREIGN KEY -> job_descriptions(id) ON DELETE CASCADE` | Target JD |
| `rubric_id` | `INTEGER` | NO | — | `FOREIGN KEY -> jd_rubrics(id) ON DELETE CASCADE` | Approved rubric used |
| `rag_mode` | `TEXT` | NO | — | `CHECK(rag_mode IN ('Generic RAG','RAG Fusion'))` | Retrieval strategy |
| `retrieval_rrf_score` | `REAL` | YES | `NULL` | — | RRF/similarity score from `AutoHireRAGRetriever` |
| `total_score` | `REAL` | NO | — | `CHECK(total_score >= 0 AND total_score <= 100)` | Deterministic total (`0.00–100.00`) |
| `skill_score` | `REAL` | NO | — | `CHECK(skill_score >= 0 AND skill_score <= 50)` | Technical skill component (`max 50`) |
| `experience_score` | `REAL` | NO | — | `CHECK(experience_score >= 0 AND experience_score <= 25)` | Experience component (`max 25`) |
| `project_score` | `REAL` | NO | — | `CHECK(project_score >= 0 AND project_score <= 15)` | Project relevance component (`max 15`) |
| `education_score` | `REAL` | NO | — | `CHECK(education_score >= 0 AND education_score <= 10)` | Education component (`max 10`) |
| `matched_skills_json` | `TEXT` | NO | `'[]'` | `NOT NULL` | JSON list of `{skill, category, verbatim_quote}` |
| `missing_skills_json` | `TEXT` | NO | `'[]'` | `NOT NULL` | JSON list of unverified skills |
| `supporting_evidence_json` | `TEXT` | NO | `'[]'` | `NOT NULL` | JSON list of verbatim resume quotes |
| `experience_assessment` | `TEXT` | NO | — | `NOT NULL` | Narrative summary + estimated years |
| `project_relevance` | `TEXT` | NO | — | `NOT NULL` | Narrative summary of project alignment |
| `education_assessment` | `TEXT` | NO | — | `NOT NULL` | Narrative summary of qualification match |
| `evaluation_explanation` | `TEXT` | NO | — | `NOT NULL` | Overall grounded rationale |
| `review_recommendation` | `TEXT` | NO | — | `CHECK(review_recommendation IN ('STRONG_FIT','MODERATE_FIT','POTENTIAL_FIT','LOW_EVIDENCE_FIT'))` | Advisory label only |
| `llm_model` | `TEXT` | NO | — | `NOT NULL` | Model ID used by Agent 2 |
| `screened_at` | `TEXT` | NO | UTC ISO | `NOT NULL` | Screening completion timestamp |

*Unique Constraint:* `UNIQUE(application_id, rubric_id)`.

### 3.6 `candidate_decisions`
Immutable, append-only audit log of HR hiring status decisions.

| Column | Type | Nullable | Default | Constraints / Keys | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | NO | Auto | `PRIMARY KEY AUTOINCREMENT` | Decision PK |
| `application_id` | `INTEGER` | NO | — | `FOREIGN KEY -> applications(id) ON DELETE CASCADE` | Candidate application |
| `job_id` | `INTEGER` | NO | — | `FOREIGN KEY -> job_descriptions(id) ON DELETE CASCADE` | Target JD |
| `previous_status` | `TEXT` | NO | `'PENDING_REVIEW'` | `CHECK(previous_status IN ('PENDING_REVIEW','ACCEPTED','REJECTED','ON_HOLD'))` | Prior status |
| `decision_status` | `TEXT` | NO | — | `CHECK(decision_status IN ('ACCEPTED','REJECTED','ON_HOLD'))` | Explicit HR status |
| `decided_by` | `TEXT` | NO | `'hr_recruiter'` | `NOT NULL` | Human decision maker |
| `decision_reason` | `TEXT` | YES | `NULL` | — | Optional HR notes |
| `is_active` | `INTEGER` | NO | `1` | `CHECK(is_active IN (0,1))` | `1` for current active status |
| `decided_at` | `TEXT` | NO | UTC ISO | `NOT NULL` | Decision UTC timestamp |

*Unique Index:* `CREATE UNIQUE INDEX idx_active_decision ON candidate_decisions(application_id, job_id) WHERE is_active = 1;`

### 3.7 `email_drafts`
Stores Agent 3 generated outreach drafts, HR edits, and explicit approval flags.

| Column | Type | Nullable | Default | Constraints / Keys | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | NO | Auto | `PRIMARY KEY AUTOINCREMENT` | Draft PK |
| `application_id` | `INTEGER` | NO | — | `FOREIGN KEY -> applications(id) ON DELETE CASCADE` | Recipient application |
| `job_id` | `INTEGER` | NO | — | `FOREIGN KEY -> job_descriptions(id) ON DELETE CASCADE` | Target JD |
| `decision_id` | `INTEGER` | NO | — | `FOREIGN KEY -> candidate_decisions(id) ON DELETE CASCADE` | Decision that triggered draft |
| `email_type` | `TEXT` | NO | — | `CHECK(email_type IN ('OFFER_NEXT_STEPS','REJECTION_FEEDBACK'))` | Never generated for `ON_HOLD` |
| `recipient_email` | `TEXT` | NO | — | `NOT NULL` | Destination email at draft time |
| `subject` | `TEXT` | NO | — | `NOT NULL` | Editable email subject |
| `body_text` | `TEXT` | NO | — | `NOT NULL` | Editable plain-text email body |
| `is_edited` | `INTEGER` | NO | `0` | `CHECK(is_edited IN (0,1))` | `1` if modified by HR |
| `approval_status` | `TEXT` | NO | `'DRAFT'` | `CHECK(approval_status IN ('DRAFT','APPROVED','DISCARDED','SUPERSEDED'))` | HITL Checkpoint 3 state |
| `approved_by` | `TEXT` | YES | `NULL` | — | Approving recruiter |
| `approved_at` | `TEXT` | YES | `NULL` | — | Approval UTC timestamp |
| `created_at` | `TEXT` | NO | UTC ISO | `NOT NULL` | Creation timestamp |
| `updated_at` | `TEXT` | NO | UTC ISO | `NOT NULL` | Last edit timestamp |

### 3.8 `email_dispatch_logs`
Immutable operational and compliance audit log of simulated (`DRY_RUN`) and real (`SMTP`) dispatches.

| Column | Type | Nullable | Default | Constraints / Keys | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | NO | Auto | `PRIMARY KEY AUTOINCREMENT` | Log PK |
| `draft_id` | `INTEGER` | NO | — | `FOREIGN KEY -> email_drafts(id) ON DELETE CASCADE` | Approved draft dispatched |
| `application_id` | `INTEGER` | NO | — | `FOREIGN KEY -> applications(id) ON DELETE CASCADE` | Application ID |
| `job_id` | `INTEGER` | NO | — | `FOREIGN KEY -> job_descriptions(id) ON DELETE CASCADE` | Job ID |
| `recipient_email` | `TEXT` | NO | — | `NOT NULL` | Target email address |
| `email_type` | `TEXT` | NO | — | `CHECK(email_type IN ('OFFER_NEXT_STEPS','REJECTION_FEEDBACK'))` | Email category |
| `delivery_mode` | `TEXT` | NO | — | `CHECK(delivery_mode IN ('DRY_RUN','SMTP'))` | Dispatch mode |
| `dispatch_status` | `TEXT` | NO | — | `CHECK(dispatch_status IN ('SIMULATED_SENT','SIMULATED_FAILED','SENT','FAILED','BLOCKED_DUPLICATE'))` | Outcome |
| `smtp_response` | `TEXT` | YES | `NULL` | — | Server ack or dry-run note |
| `error_message` | `TEXT` | YES | `NULL` | — | Sanitized failure details |
| `dispatched_by` | `TEXT` | NO | `'hr_recruiter'` | `NOT NULL` | Operator initiating send |
| `dispatched_at` | `TEXT` | NO | UTC ISO | `NOT NULL` | Dispatch UTC timestamp |

*Duplicate Guard Index:*  
`CREATE UNIQUE INDEX idx_prevent_duplicate_smtp ON email_dispatch_logs(application_id, job_id, email_type) WHERE delivery_mode = 'SMTP' AND dispatch_status = 'SENT';`

### 3.9 `workflow_executions`
Tracks LangGraph `StateGraph` runs and HITL checkpoint transitions.

| Column | Type | Nullable | Default | Constraints / Keys | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | NO | Auto | `PRIMARY KEY AUTOINCREMENT` | Run PK |
| `thread_id` | `TEXT` | NO | — | `UNIQUE NOT NULL` | LangGraph thread identifier |
| `job_id` | `INTEGER` | YES | `NULL` | `FOREIGN KEY -> job_descriptions(id) ON DELETE SET NULL` | Active job ID |
| `current_stage` | `TEXT` | NO | — | `NOT NULL` | e.g., `INGESTED`, `RUBRIC_REVIEW`, `SCREENED`, `DECISION_REVIEW`, `DRAFT_APPROVAL`, `DISPATCHED` |
| `workflow_status` | `TEXT` | NO | `'IN_PROGRESS'` | `CHECK(workflow_status IN ('IN_PROGRESS','AWAITING_HUMAN','COMPLETED','FAILED'))` | Execution state |
| `checkpoint_state_json` | `TEXT` | NO | `'{}'` | `NOT NULL` | Serialized LangGraph state snapshot |
| `error_details` | `TEXT` | YES | `NULL` | — | Last workflow error message |
| `started_at` | `TEXT` | NO | UTC ISO | `NOT NULL` | Start timestamp |
| `updated_at` | `TEXT` | NO | UTC ISO | `NOT NULL` | Last transition timestamp |
| `completed_at` | `TEXT` | YES | `NULL` | — | Completion timestamp |

---

## 4. Complete Reference SQLite DDL

```sql
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    external_applicant_id TEXT NOT NULL UNIQUE,
    full_name TEXT,
    email TEXT,
    phone TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_descriptions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    raw_description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'ARCHIVED')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jd_rubrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    job_title TEXT NOT NULL,
    must_have_skills_json TEXT NOT NULL DEFAULT '[]',
    nice_to_have_skills_json TEXT NOT NULL DEFAULT '[]',
    min_years_experience REAL NOT NULL DEFAULT 0.0 CHECK (min_years_experience >= 0),
    required_qualifications_json TEXT NOT NULL DEFAULT '[]',
    evaluation_criteria_json TEXT NOT NULL DEFAULT '[]',
    approval_status TEXT NOT NULL DEFAULT 'DRAFT' CHECK (approval_status IN ('DRAFT', 'APPROVED', 'SUPERSEDED')),
    approved_by TEXT,
    approved_at TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (job_id, version),
    FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS applications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL,
    job_id INTEGER,
    applied_role TEXT,
    source_type TEXT NOT NULL CHECK (source_type IN ('CSV', 'PDF_BULK', 'GOOGLE_SHEETS')),
    source_ref TEXT,
    resume_text TEXT NOT NULL,
    resume_sha256 TEXT NOT NULL,
    resume_metadata_json TEXT NOT NULL DEFAULT '{}',
    faiss_indexed INTEGER NOT NULL DEFAULT 0 CHECK (faiss_indexed IN (0, 1)),
    ingested_at TEXT NOT NULL,
    UNIQUE (candidate_id, resume_sha256),
    FOREIGN KEY (candidate_id) REFERENCES candidates(id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS screening_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER NOT NULL,
    job_id INTEGER NOT NULL,
    rubric_id INTEGER NOT NULL,
    rag_mode TEXT NOT NULL CHECK (rag_mode IN ('Generic RAG', 'RAG Fusion')),
    retrieval_rrf_score REAL,
    total_score REAL NOT NULL CHECK (total_score >= 0 AND total_score <= 100),
    skill_score REAL NOT NULL CHECK (skill_score >= 0 AND skill_score <= 50),
    experience_score REAL NOT NULL CHECK (experience_score >= 0 AND experience_score <= 25),
    project_score REAL NOT NULL CHECK (project_score >= 0 AND project_score <= 15),
    education_score REAL NOT NULL CHECK (education_score >= 0 AND education_score <= 10),
    matched_skills_json TEXT NOT NULL DEFAULT '[]',
    missing_skills_json TEXT NOT NULL DEFAULT '[]',
    supporting_evidence_json TEXT NOT NULL DEFAULT '[]',
    experience_assessment TEXT NOT NULL,
    project_relevance TEXT NOT NULL,
    education_assessment TEXT NOT NULL,
    evaluation_explanation TEXT NOT NULL,
    review_recommendation TEXT NOT NULL CHECK (
        review_recommendation IN ('STRONG_FIT', 'MODERATE_FIT', 'POTENTIAL_FIT', 'LOW_EVIDENCE_FIT')
    ),
    llm_model TEXT NOT NULL,
    screened_at TEXT NOT NULL,
    UNIQUE (application_id, rubric_id),
    FOREIGN KEY (application_id) REFERENCES applications(id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE CASCADE,
    FOREIGN KEY (rubric_id) REFERENCES jd_rubrics(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS candidate_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER NOT NULL,
    job_id INTEGER NOT NULL,
    previous_status TEXT NOT NULL DEFAULT 'PENDING_REVIEW' CHECK (
        previous_status IN ('PENDING_REVIEW', 'ACCEPTED', 'REJECTED', 'ON_HOLD')
    ),
    decision_status TEXT NOT NULL CHECK (decision_status IN ('ACCEPTED', 'REJECTED', 'ON_HOLD')),
    decided_by TEXT NOT NULL DEFAULT 'hr_recruiter',
    decision_reason TEXT,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    decided_at TEXT NOT NULL,
    FOREIGN KEY (application_id) REFERENCES applications(id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_active_decision
    ON candidate_decisions(application_id, job_id)
    WHERE is_active = 1;

CREATE TABLE IF NOT EXISTS email_drafts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER NOT NULL,
    job_id INTEGER NOT NULL,
    decision_id INTEGER NOT NULL,
    email_type TEXT NOT NULL CHECK (email_type IN ('OFFER_NEXT_STEPS', 'REJECTION_FEEDBACK')),
    recipient_email TEXT NOT NULL,
    subject TEXT NOT NULL,
    body_text TEXT NOT NULL,
    is_edited INTEGER NOT NULL DEFAULT 0 CHECK (is_edited IN (0, 1)),
    approval_status TEXT NOT NULL DEFAULT 'DRAFT' CHECK (
        approval_status IN ('DRAFT', 'APPROVED', 'DISCARDED', 'SUPERSEDED')
    ),
    approved_by TEXT,
    approved_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (application_id) REFERENCES applications(id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE CASCADE,
    FOREIGN KEY (decision_id) REFERENCES candidate_decisions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS email_dispatch_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    draft_id INTEGER NOT NULL,
    application_id INTEGER NOT NULL,
    job_id INTEGER NOT NULL,
    recipient_email TEXT NOT NULL,
    email_type TEXT NOT NULL CHECK (email_type IN ('OFFER_NEXT_STEPS', 'REJECTION_FEEDBACK')),
    delivery_mode TEXT NOT NULL CHECK (delivery_mode IN ('DRY_RUN', 'SMTP')),
    dispatch_status TEXT NOT NULL CHECK (
        dispatch_status IN ('SIMULATED_SENT', 'SIMULATED_FAILED', 'SENT', 'FAILED', 'BLOCKED_DUPLICATE')
    ),
    smtp_response TEXT,
    error_message TEXT,
    dispatched_by TEXT NOT NULL DEFAULT 'hr_recruiter',
    dispatched_at TEXT NOT NULL,
    FOREIGN KEY (draft_id) REFERENCES email_drafts(id) ON DELETE CASCADE,
    FOREIGN KEY (application_id) REFERENCES applications(id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_prevent_duplicate_smtp
    ON email_dispatch_logs(application_id, job_id, email_type)
    WHERE delivery_mode = 'SMTP' AND dispatch_status = 'SENT';

CREATE TABLE IF NOT EXISTS workflow_executions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL UNIQUE,
    job_id INTEGER,
    current_stage TEXT NOT NULL,
    workflow_status TEXT NOT NULL DEFAULT 'IN_PROGRESS' CHECK (
        workflow_status IN ('IN_PROGRESS', 'AWAITING_HUMAN', 'COMPLETED', 'FAILED')
    ),
    checkpoint_state_json TEXT NOT NULL DEFAULT '{}',
    error_details TEXT,
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE SET NULL
);
```
