# System Architecture (`ARCHITECTURE.md`): AutoHire AI

> **Document Status:** Planned Expansion Blueprint (Phase 0 Documentation)  
> **Rule of Transparency:** Section 1 documents the **verified existing codebase** (`demo/`). Sections 2–8 document the **planned AutoHire AI expansion** (`app.py` + `autohire/`).

---

## 1. Existing Architecture (Verified Current State)

The current repository implements an interactive **Resume Screening RAG Chatbot** centered around `demo/interface.py`.

### 1.1 Existing Component Flow

```mermaid
flowchart LR
    UI["Streamlit Chat UI (demo/interface.py)"] -->|"CSV Upload (ID, Resume)"| Ingest["demo/ingest_data.py::ingest()"]
    Ingest -->|"RecursiveCharacterTextSplitter (1024/500)"| Emb["HuggingFaceEmbeddings (all-MiniLM-L6-v2)"]
    Emb --> FAISS["In-Memory / Prebuilt FAISS Index"]
    UI -->|"User Prompt + RAG Mode"| SQR["demo/retriever.py::SelfQueryRetriever"]
    SQR -->|"OpenAI Function Calling"| Router{"Tool Router"}
    Router -->|"retrieve_applicant_id"| Exact["Exact DataFrame ID Lookup"]
    Router -->|"retrieve_applicant_jd"| RAGR["RAGRetriever + RRF (k=50)"]
    SQR -->|"RAG Fusion Mode"| SubQ["demo/llm_agent.py::ChatBot.generate_subquestions()"]
    SubQ --> RAGR
    RAGR -->|"Small-to-Big Lookup"| DF["pd.DataFrame (ID, Resume)"]
    DF -->|"Top 5 Full Resumes"| Stream["ChatBot.generate_message_stream()"]
    Stream --> UI
```

### 1.2 Audit of Existing Modules

| Existing File | Role | Status & Assessment |
| :--- | :--- | :--- |
| [demo/interface.py](file:///c:/Users/arjun/OneDrive/Desktop/Internship/Resume-Screening/demo/interface.py) | 350-line Streamlit chat interface | **Works** for interactive Q&A. Validates OpenAI key & model on every rerun (`lines 300–306`), passes empty `[]` chat history (`line 341`), stores data in `st.session_state` only. |
| [demo/retriever.py](file:///c:/Users/arjun/OneDrive/Desktop/Internship/Resume-Screening/demo/retriever.py) | `RAGRetriever` & `SelfQueryRetriever` | **Partially works / Reusable core.** RRF (`__reciprocal_rank_fusion__`) and Small-to-Big (`retrieve_documents_with_id`) work cleanly. Limitations: `RAG_K_THRESHOLD = 5` chunks per sub-query causes chunk-to-candidate collisions; `{ID: score}` dict overwrites earlier chunk scores; `threshold=5` caps returned candidates; `AgentFinish` returns `str` instead of `list[str]`. |
| [demo/llm_agent.py](file:///c:/Users/arjun/OneDrive/Desktop/Internship/Resume-Screening/demo/llm_agent.py) | `ChatBot` class (`ChatOpenAI`, `temperature=0.1`) | **Works.** One-shot `generate_subquestions` works well for RAG Fusion (though `.split("\n\n")` relies on double newlines). `generate_message_stream` emits markdown prose only (no structured Pydantic outputs). |
| [demo/ingest_data.py](file:///c:/Users/arjun/OneDrive/Desktop/Internship/Resume-Screening/demo/ingest_data.py) | `ingest(df, content_column, embedding_model)` | **Works.** Uses `DataFrameLoader` + `RecursiveCharacterTextSplitter(1024, 500)` + `FAISS.from_documents(..., DistanceStrategy.COSINE)`. Does not save custom indices to disk. |
| [demo/interactive/convert_pdf.py](file:///c:/Users/arjun/OneDrive/Desktop/Internship/Resume-Screening/demo/interactive/convert_pdf.py) | Offline `pypdf` PDF-to-CSV converter | **Incomplete / Buggy path.** Uses `r"./data/supplementary-data/pdf-resumes/\*.pdf"` (`\*` literal backslash) and lacks per-PDF error handling or email/name extraction. |
| [demo/chatbot_verbosity.py](file:///c:/Users/arjun/OneDrive/Desktop/Internship/Resume-Screening/demo/chatbot_verbosity.py) | Retrieval debug expander | **Works.** Renders query type, sub-questions, RRF scores, and resume popovers. |

---

## 2. Proposed AutoHire AI Target Architecture

AutoHire AI preserves `demo/` untouched as a working baseline while introducing a modular `app.py` + `autohire/` architecture organized into five clean layers:

```mermaid
flowchart TB
    subgraph Presentation["1. Presentation Layer (Streamlit: app.py + autohire/ui/)"]
        T1["1. Application Ingestion"]
        T2["2. AI Screening"]
        T3["3. Candidate Leaderboard"]
        T4["4. Communication Center"]
        T5["5. Delivery Audit"]
    end

    subgraph Services["2. Logical Service Layer (autohire/services/)"]
        IngSvc["IngestionService"]
        ScrSvc["ScreeningService"]
        DecSvc["DecisionService"]
        ComSvc["CommunicationService"]
        AudSvc["AuditService"]
    end

    subgraph Orchestration["3. LangGraph Orchestrator (autohire/graph.py)"]
        Graph["AutoHire StateGraph + HITL Checkpoints"]
        A1["Agent 1: JDRubricExtractor (LLM)"]
        A2["Agent 2: RAGCandidateScreener (LLM + RAG)"]
        A3["Agent 3: PersonalizedCommunicator (LLM)"]
        T_Score["Tool: DeterministicScorer (Python)"]
        T_Disp["Tool: EmailDispatcher (DRY_RUN / SMTP)"]
    end

    subgraph RetrievalReuse["4. RAG Reuse & Adapter Layer (autohire/rag/)"]
        IdxAdapter["IndexerAdapter -> demo.ingest_data.ingest()"]
        RetAdapter["AutoHireRAGRetriever -> subclasses demo.retriever.RAGRetriever"]
        SubQReuse["Sub-Query Gen -> demo.llm_agent.ChatBot.generate_subquestions()"]
    end

    subgraph Storage["5. Persistence & External Systems"]
        SQLite[("SQLite DB: autohire.db (9 Tables)")]
        FAISS[("FAISS Vectorstore (Cosine)")]
        OpenAI["OpenAI API"]
        SMTP["Gmail SMTP (Optional)"]
    end

    Presentation --> Services
    Services --> Orchestration
    Services --> SQLite
    A1 --> OpenAI
    A2 --> RetAdapter
    A2 --> OpenAI
    A2 --> T_Score
    A3 --> OpenAI
    T_Disp --> SMTP
    T_Disp --> SQLite
    IngSvc --> IdxAdapter
    IdxAdapter --> FAISS
    RetAdapter --> FAISS
    RetAdapter --> SubQReuse
    SubQReuse --> OpenAI
    Graph --> SQLite
```

---

## 3. Component Reuse & Module Mapping

| Existing Component | How AutoHire AI Reuses / Wraps It |
| :--- | :--- |
| `demo.ingest_data.ingest()` | Wrapped by `autohire/rag/indexer.py` to chunk resumes (`1024/500`), preserve `ID` metadata, build FAISS cosine index, and optionally persist to `AUTOHIRE_FAISS_PATH`. |
| `demo.retriever.RAGRetriever` | Subclassed by `autohire/rag/retriever_adapter.py` (`AutoHireRAGRetriever`) to retain `__reciprocal_rank_fusion__` and `retrieve_documents_with_id` while fixing top-K chunk collision for full-pool screening. |
| `demo.llm_agent.ChatBot.generate_subquestions()` | Reused in `RAG Fusion` mode inside `AutoHireRAGRetriever` (normalizing `\n\n` and `\n` line splitting). |
| `HuggingFaceEmbeddings("sentence-transformers/all-MiniLM-L6-v2")` | Reused unchanged via singleton cache (`@st.cache_resource`) on CPU so existing `.env` and prebuilt vectorstores stay compatible. |
| `pypdf.PdfReader` (`demo/interactive/convert_pdf.py`) | Upgraded into `autohire/ingestion/pdf_ingestor.py` with per-file `try/except`, empty-text rejection, and regex metadata extraction (`Email`, `Name`). |
| `demo/interface.py` CSS & `.status-card` | Adapted into `app.py` shared layout header and KPI strip. |

---

## 4. Agent Architecture (LLM Agents vs. Deterministic Tools)

AutoHire AI strictly avoids labeling plain functions as "agents." Each of the three agents is a genuine **LLM-backed reasoning node** with typed Pydantic input/output contracts, separated from deterministic Python execution tools:

| Node Type | Name | Inputs | Outputs | Responsibilities & Guardrails |
| :--- | :--- | :--- | :--- | :--- |
| **LLM Agent 1** | `JDRubricExtractor` | Raw JD string, optional target role | `JDRubric` (Pydantic) | Extracts `job_title`, `must_have_skills`, `nice_to_have_skills`, `min_years_experience`, `required_qualifications`, `evaluation_criteria`. Never starts screening without HR approval. |
| **LLM Agent 2** | `RAGCandidateScreener` | Approved `JDRubric`, candidate `ApplicantRecord`, retrieved chunks + full resume text | `CandidateEvidenceAssessment` (Pydantic) | Identifies matched skills (with mandatory verbatim resume quotes), unverified/missing skills, experience tier & years, project relevance tier, education tier, explanation, and advisory recommendation. **Forbidden from assigning numerical 0–100 scores.** |
| **Deterministic Tool** | `DeterministicScorer` | `JDRubric`, `CandidateEvidenceAssessment`, raw resume text | `CandidateScorecard` (0–100) | Verifies quote presence, computes `50%` skill + `25%` experience + `15%` project + `10%` education scores in Python. |
| **LLM Agent 3** | `PersonalizedCommunicator` | `CandidateScorecard`, HR `DecisionStatus` (`ACCEPTED` or `REJECTED`), `JDRubric` | `EmailDraftSchema` (`subject`, `body_text`) | Drafts personalized offer/next-steps (citing verified strengths) or constructive rejection (citing skill gaps). **Never invoked for `ON_HOLD` or `PENDING_REVIEW`.** Generates drafts only. |
| **Deterministic Tool** | `EmailDispatcher` | Approved `email_drafts`, `delivery_mode` (`DRY_RUN` / `SMTP`) | `DispatchResult` list | Validates `approval_status == 'APPROVED'`, enforces duplicate SMTP guard, simulates or transmits via Gmail TLS SMTP, writes `email_dispatch_logs`. |

---

## 5. LangGraph Stateful Workflow & HITL Checkpoints

AutoHire AI uses a LangGraph `StateGraph` (`autohire/graph.py`) backed by SQLite persistence (`workflow_executions` and domain tables) so the workflow survives Streamlit reruns cleanly across asynchronous human review phases.

```mermaid
stateDiagram-v2
    [*] --> Ingested: "Stage 1: Ingest CSV / PDF / Sheets + Build FAISS"
    Ingested --> RubricExtracted: "Agent 1: JDRubricExtractor"
    RubricExtracted --> HITL_RubricGate: "Checkpoint 1: HR Reviews & Edits Rubric"
    HITL_RubricGate --> RubricExtracted: "Re-extract / Edit"
    HITL_RubricGate --> CandidateScreened: "Approved -> Agent 2 (RAG + Deterministic Scorer)"
    CandidateScreened --> HITL_LeaderboardGate: "Checkpoint 2: HR Reviews Leaderboard"
    HITL_LeaderboardGate --> DecisionAccepted: "HR selects ACCEPTED"
    HITL_LeaderboardGate --> DecisionRejected: "HR selects REJECTED"
    HITL_LeaderboardGate --> DecisionOnHold: "HR selects ON_HOLD"
    DecisionOnHold --> HITL_LeaderboardGate: "Suppressed from Emails (Await Future Decision)"
    DecisionAccepted --> DraftsGenerated: "Agent 3: Offer / Next Steps Draft"
    DecisionRejected --> DraftsGenerated: "Agent 3: Constructive Rejection Draft"
    DraftsGenerated --> HITL_EmailApprovalGate: "Checkpoint 3: HR Edits & Approves Drafts"
    HITL_EmailApprovalGate --> Dispatched: "Approve -> EmailDispatcher (DRY_RUN or SMTP)"
    Dispatched --> [*]: "Delivery Audit & CSV Export"
```

### Shared LangGraph State (`AutoHireGraphState`)
```python
class AutoHireGraphState(TypedDict):
    thread_id: str
    job_id: int
    rubric_id: Optional[int]
    rubric_approved: bool
    rag_mode: Literal["Generic RAG", "RAG Fusion"]
    application_ids: list[int]
    screened_count: int
    failed_application_ids: list[int]
    eligible_for_email_ids: list[int]   # Only ACCEPTED and REJECTED
    on_hold_application_ids: list[int]  # Explicitly excluded
    delivery_mode: Literal["DRY_RUN", "SMTP"]
    current_stage: str
    error_messages: list[str]
```

**Checkpoint Execution Pattern in Streamlit:** Because Streamlit runs interactively across browser requests, the LangGraph graph supports **segmented stage execution** (or `interrupt_before` checkpoints keyed by `thread_id`):
1. Run `ingest -> extract_rubric` and pause at Checkpoint 1 until HR approves the rubric.
2. Resume from Checkpoint 1 into `rag_screen_and_score` and pause at Checkpoint 2 (Leaderboard).
3. Resume from Checkpoint 2 into `route_decisions -> generate_email_drafts` and pause at Checkpoint 3 (Email Approval).
4. Resume from Checkpoint 3 into `dispatch_emails -> finalize_audit`.

---

## 6. RAG, RAG Fusion & Evidence Retrieval Flow

Existing `RAGRetriever` (`demo/retriever.py`) was designed to find the **top 5 resumes overall** for a chat prompt. Screening an entire applicant pool requires preserving both **pool-wide candidate evaluation** and **section-level evidence retrieval** per candidate.

```mermaid
sequenceDiagram
    participant UI as AI Screening UI
    participant Agent2 as Agent 2 Screener
    participant Ret as AutoHireRAGRetriever
    participant ChatBot as demo.llm_agent.ChatBot
    participant FAISS as FAISS Vectorstore
    participant DB as SQLite / DataFrame

    UI->>Ret: Prepare retrieval context for approved JDRubric
    alt RAG Mode == "RAG Fusion"
        Ret->>ChatBot: generate_subquestions(approved_jd_summary)
        ChatBot-->>Ret: 3 to 4 focused sub-queries
    else RAG Mode == "Generic RAG"
        Ret-->>Ret: Use single rubric-derived query
    end
    loop For each sub-query
        Ret->>FAISS: similarity_search_with_score(sub_query, k=max(20, N*3))
        FAISS-->>Ret: Chunk docs + cosine distance scores + metadata["ID"]
    end
    Ret->>Ret: Aggregate best chunk score per candidate + RRF rank fusion
    loop For each Candidate in Applicant Pool
        Ret->>DB: Fetch Full Resume Text + Top Matching Chunks for Candidate ID
        DB-->>Agent2: Candidate Full Context + Top Retrieved Evidence Chunks
        Agent2->>Agent2: Extract matched_skills + verbatim quotes (OpenAI Structured Output)
        Agent2->>Agent2: Run DeterministicScorer (50/25/15/10)
    end
```

### Key Retrieval Fixes Over Existing `demo/retriever.py`
1. **Fix Chunk Overwrite & Top-5 Bottleneck:** `demo/retriever.py:48` uses `{str(doc.metadata["ID"]): score for doc, score in docs_score}`, which overwrites earlier higher-ranked chunk scores for the same applicant and fetches only `k=5` total chunks per sub-query. `AutoHireRAGRetriever` groups chunks by `ID`, keeps the strongest chunk similarity per sub-query before RRF, and retrieves `k = max(20, pool_size * 3)`.
2. **Evidence Chunks + Small-to-Big Full Resume:** Small-to-Big retrieval passes the full resume text for holistic accuracy (avoiding missed skills if a chunk was slightly below threshold) while highlighting the highest-scoring FAISS chunks as prioritized evidence anchors for Agent 2.

---

## 7. Email Dispatch Architecture (`DRY_RUN` & `SMTP`)

1. **Safety-First Default:** `EMAIL_MODE` defaults to `"DRY_RUN"` in `config.py` and `.env.example`.
2. **Pre-Dispatch Guards (Non-Bypassable):**
   - Draft `approval_status` **must** equal `'APPROVED'`.
   - Associated candidate active decision **must** be `'ACCEPTED'` or `'REJECTED'` (re-verified at dispatch time so a candidate later moved to `'ON_HOLD'` cannot receive a stale draft).
   - Recipient `email` must pass syntax validation (`^[^@\s]+@[^@\s]+\.[^@\s]+$`).
   - In `SMTP` mode, `email_dispatch_logs` is checked for an existing `SENT` row matching `(application_id, job_id, email_type)` (also enforced by SQLite partial unique index). Duplicate attempts log `BLOCKED_DUPLICATE` and skip sending.
3. **Delivery Execution:**
   - `DRY_RUN`: Simulates dispatch with zero network calls, records UTC timestamp, sets `dispatch_status = 'SIMULATED_SENT'` (or `'SIMULATED_FAILED'` if email invalid/missing).
   - `SMTP`: Opens `smtplib.SMTP(SMTP_HOST, SMTP_PORT)` with `starttls()`, authenticates with `SMTP_EMAIL` and `SMTP_PASSWORD`, sends `EmailMessage`, and logs `SENT` or `FAILED` + error message per recipient.

---

## 8. Error Handling & Resilience Strategy

| Failure Scenario | Handling Strategy |
| :--- | :--- |
| **Corrupt, Encrypted, or Empty PDF** | `pdf_ingestor.py` wraps each `PdfReader` call in `try/except`, rejects `<30` extracted characters, appends warning to ingestion report, and continues remaining PDFs. |
| **Private or Unreachable Google Sheet URL** | `sheets_ingestor.py` validates host `docs.google.com`, enforces 10s `httpx` timeout, checks `text/csv` content-type (rejecting HTML login pages), and prompts user to enable public link-sharing or upload CSV. |
| **OpenAI Rate Limit / Timeout / Invalid JSON** | Agents use `with_structured_output(..., method="json_schema")` (or strict function-calling) with bounded exponential backoff (2 retries) and per-candidate error isolation—remaining candidates still complete. |
| **Missing Candidate Email at Dispatch Time** | Flagged early during Ingestion and Communication Center; skips drafting/sending with `SIMULATED_FAILED` / explicit warning rather than crashing batch dispatch. |
| **Gmail SMTP Auth Failure (`535`) or Network Drop** | Caught per message or connection batch; logs `FAILED` with sanitized error text (never logging `SMTP_PASSWORD`) and preserves already-recorded `SENT` entries. |
| **Streamlit Session Reset** | All durable state (applications, rubrics, scores, HR decisions, drafts, dispatch logs, workflow stage) is persisted in SQLite (`autohire.db`) and rehydrated automatically on page reload. |
