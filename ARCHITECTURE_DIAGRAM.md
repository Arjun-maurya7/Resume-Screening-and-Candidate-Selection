# AutoHire AI — Architecture Diagrams (`ARCHITECTURE_DIAGRAM.md`)

> **Scope & Accuracy Note:** All module paths, function/class symbols, database tables, and workflow edges in these diagrams reflect the verified implementation across `demo/`, `autohire/`, `autohire/demo_assets/`, `autohire/ui/`, and `app.py`.

---

## 1. End-to-End Layered System Architecture

This diagram illustrates how AutoHire AI wraps and extends the existing `demo/` RAG baseline (`ingest_data.py`, `retriever.py`, `llm_agent.py`) via `autohire/compat.py`, adding typed ingestion, three structured-output LLM agents, deterministic Python scoring and dispatch guardrails, LangGraph orchestration, and 9-table SQLite persistence.

```mermaid
flowchart TB
    subgraph Entrypoints["1. Presentation and Execution Entrypoints"]
        UI["Streamlit 5-Section UI (app.py and autohire/ui)"]
        CLI["Offline Demo CLI (python -m autohire.graph --demo)"]
        LegacyUI["Preserved Baseline Chat UI (demo/interface.py)"]
    end

    subgraph IngestionServices["2. Ingestion and Service Layer (autohire/ingestion and autohire/services)"]
        CSV["CSV Ingestor (autohire/ingestion/csv_ingestor.py)"]
        PDF["Bulk PDF Ingestor via pypdf (autohire/ingestion/pdf_ingestor.py)"]
        Sheets["Public Sheets Ingestor via httpx (autohire/ingestion/sheets_ingestor.py)"]
        Pipe["Application Pipeline (persist_applications and applications_to_dataframe)"]
        RubricSvc["Rubric Service (create_and_extract_rubric and approve_jd_rubric)"]
        ScreenSvc["Screening Service (run_candidate_screening)"]
        DecSvc["Decision Service (record_candidate_decision and get_candidate_leaderboard)"]
        CommSvc["Communication Service (generate_drafts_for_decided_candidates and approve_email_draft)"]
        AuditSvc["Audit Service (get_delivery_audit_logs and export_delivery_audit_csv)"]
    end

    subgraph Orchestration["3. LangGraph StateGraph and Agents vs. Deterministic Tools"]
        Graph["LangGraph Orchestrator (autohire/graph.py: build_autohire_graph)"]
        A1["Agent 1: JDRubricExtractor (autohire/agents/jd_extractor.py)"]
        A2["Agent 2: RAGCandidateScreener (autohire/agents/candidate_screener.py)"]
        A3["Agent 3: PersonalizedCommunicator (autohire/agents/communicator.py)"]
        Scorer["Deterministic Tool: calculate_candidate_score 50/25/15/10 (autohire/scoring.py)"]
        Dispatcher["Deterministic Tool: dispatch_approved_emails DRY_RUN Guard (autohire/email_dispatcher.py)"]
    end

    subgraph RAGReuse["4. RAG Reuse and Compatibility Layer (autohire/rag and demo)"]
        Compat["Legacy Alias Bridge (autohire/compat.py: register_legacy_langchain_aliases)"]
        Indexer["Indexer Adapter (autohire/rag/indexer.py: build_faiss_index)"]
        Retriever["Pool-Wide Retriever (autohire/rag/retriever_adapter.py: AutoHireRAGRetriever)"]
        DemoIngest["Reused: demo/ingest_data.py (ingest 1024/500 Cosine)"]
        DemoRet["Reused Base: demo/retriever.py (RAGRetriever RRF k=50)"]
        DemoLLM["Reused Sub-Query Gen: demo/llm_agent.py (ChatBot.generate_subquestions)"]
    end

    subgraph StorageExternal["5. Persistence, Embeddings, and LLM Backends"]
        SQLite[("SQLite Database: AutoHireDatabase (9 Tables and Partial Unique Indexes)")]
        FAISS[("FAISS Cosine Vectorstore (all-MiniLM-L6-v2 on CPU)")]
        LiveOpenAI["Live OpenAI API (ChatOpenAI.with_structured_output, requires OPENAI_API_KEY)"]
        OfflineMocks["Offline Demo Mocks (autohire/demo_assets/offline_mocks.py)"]
        DryRunLog["DRY_RUN Simulated Delivery (Live SMTP Deferred in Current Build)"]
    end

    UI --> CSV
    UI --> PDF
    UI --> Sheets
    UI --> RubricSvc
    UI --> DecSvc
    UI --> CommSvc
    UI --> AuditSvc
    UI --> Graph
    CLI --> Graph

    CSV --> Pipe
    PDF --> Pipe
    Sheets --> Pipe
    Pipe --> SQLite
    Pipe --> Indexer

    RubricSvc --> A1
    RubricSvc --> SQLite
    ScreenSvc --> Retriever
    ScreenSvc --> A2
    ScreenSvc --> Scorer
    ScreenSvc --> SQLite
    DecSvc --> SQLite
    CommSvc --> A3
    CommSvc --> SQLite
    AuditSvc --> SQLite

    Graph --> Retriever
    Graph --> A2
    Graph --> Scorer
    Graph --> DecSvc
    Graph --> CommSvc
    Graph --> Dispatcher
    Graph --> AuditSvc
    Graph --> SQLite

    Indexer --> Compat
    Retriever --> Compat
    Indexer --> DemoIngest
    DemoIngest --> FAISS
    Retriever --> DemoRet
    Retriever --> DemoLLM
    Retriever --> FAISS
    LegacyUI --> DemoRet

    A1 --> LiveOpenAI
    A2 --> LiveOpenAI
    A3 --> LiveOpenAI
    DemoLLM --> LiveOpenAI

    A1 -. "Offline Demo Mode" .-> OfflineMocks
    A2 -. "Offline Demo Mode" .-> OfflineMocks
    A3 -. "Offline Demo Mode" .-> OfflineMocks
    DemoLLM -. "Offline Demo Mode" .-> OfflineMocks

    Dispatcher --> DryRunLog
    Dispatcher --> SQLite
```

---

## 2. LangGraph Stateful Workflow & Conditional Routing

`autohire/graph.py` compiles a typed `StateGraph(AutoHireWorkflowState)` backed by `AutoHireDatabase` (`workflow_executions` and domain tables). Mandatory Human-in-the-Loop (HITL) checkpoints govern rubric approval (pre-graph gate), hiring decisions (between screening Pass 1 and outreach Pass 2), and draft approval + dispatch confirmation (`hr_confirmed=True`).

```mermaid
flowchart TD
    Pre1["1. Ingest CSV / Bulk PDF / Sheets into SQLite and FAISS"] --> Pre2["2. Agent 1: create_and_extract_rubric (status = DRAFT)"]
    Pre2 --> Gate1{"HITL Gate 1: HR Reviews and Approves Rubric?"}
    Gate1 -- "Not Approved (DRAFT)" --> BlockScreen["Blocked by require_approved_rubric (RubricNotApprovedError)"]
    Gate1 -- "Approved (APPROVED)" --> StartNode(["START (LangGraph StateGraph)"])

    StartNode --> N_Ret["retrieve_evidence (AutoHireRAGRetriever: RAG Fusion or Generic RAG)"]
    N_Ret --> N_Screen["candidate_screening (Agent 2: RAGCandidateScreener + Verbatim Quote Check)"]
    N_Screen --> N_Score["python_scoring (Deterministic 50/25/15/10 Scorer + Save screening_results)"]
    N_Score --> N_Check["check_decisions (Query Leaderboard HR Statuses)"]

    N_Check --> Route1{"_route_after_decisions: Any ACCEPTED or REJECTED?"}
    Route1 -- "No (Only PENDING_REVIEW or ON_HOLD)" --> N_Skip["skip_communication (Zero Drafts Generated)"]
    N_Skip --> N_Audit["delivery_audit (Fetch Logs + Export UTF-8 Audit CSV)"]

    Route1 -- "Yes (ACCEPTED or REJECTED Present; ON_HOLD Excluded)" --> N_Draft["generate_drafts (Agent 3 Drafts + Optional auto_approve_for_demo)"]
    N_Draft --> Route2{"_route_after_drafts: hr_confirmed == True AND approved_draft_ids non-empty?"}
    Route2 -- "No (AWAITING_HUMAN Draft Review)" --> N_Audit
    Route2 -- "Yes (HITL Gate 3 Confirmed)" --> N_Dispatch["dispatch_dry_run (EmailDispatcher DRY_RUN + Duplicate Guard)"]
    N_Dispatch --> N_Audit

    N_Audit --> EndNode(["END (workflow_status = COMPLETED)"])

    N_Score -. "Pass 1 Pause: HITL Gate 2 in Leaderboard" .-> HRDec{"HR Records Decision: ACCEPTED / ON_HOLD / REJECTED"}
    HRDec -. "ON_HOLD Excluded from Agent 3" .-> N_Check
    HRDec -. "ACCEPTED / REJECTED Triggers Pass 2" .-> N_Check
```

---

## 3. RAG Fusion + Small-to-Big Retrieval Sequence Diagram

This sequence shows how `AutoHireRAGRetriever` (`autohire/rag/retriever_adapter.py`) reuses `demo/llm_agent.py` and `demo/retriever.py` while eliminating the legacy `RAG_K_THRESHOLD = 5` candidate cap and `{ID: score}` dict comprehension chunk-overwrite bug.

```mermaid
sequenceDiagram
    participant Caller as Screening Service or Graph Node
    participant Ret as AutoHireRAGRetriever
    participant SubQ as ChatBot.generate_subquestions
    participant FAISS as FAISS Cosine Vectorstore
    participant Pool as DataFrame / SQLite Resume Pool
    participant Agent2 as Agent 2 + DeterministicScorer

    Caller->>Ret: retrieve_candidate_evidence(vectorstore, df, approved_rubric, rag_mode)
    Ret->>Ret: rubric_to_search_query(approved_rubric) -> base_query

    alt rag_mode == RAG Fusion
        Ret->>SubQ: generate_subquestions(base_query)
        SubQ-->>Ret: 3 to 4 focused sub-queries
        Ret->>Ret: parse_subquestions() normalizes single/double newlines and bullets
    else rag_mode == Generic RAG
        Ret->>Ret: Use single [base_query]
    end

    loop For each query in queries_used
        Ret->>FAISS: similarity_search_with_score(subquery, k=min(ntotal, max(50, pool_size * 4)))
        FAISS-->>Ret: Matched chunks + L2 cosine distances + metadata["ID"]
        Ret->>Ret: Sort ascending by distance, keep ONLY lowest distance per (subquery, ID)
        Ret->>Ret: Convert distance to similarity = max(0.0, 1.0 - distance / 2.0)
    end

    Ret->>Ret: Inherited RAGRetriever.__reciprocal_rank_fusion__(document_rank_list, k=50)
    Ret->>Ret: Sort matched IDs by (-rrf_score, best_distance, ID) + append unmatched IDs
    Ret->>Pool: Lookup full_resume_text per applicant (Small-to-Big, untruncated if top_k=None)
    Pool-->>Ret: CandidateEvidenceBundle (full_resume_text + top 3 matched_chunks)
    Ret-->>Caller: RetrievalBatchResult (total_pool_size == all candidates)

    loop For each CandidateEvidenceBundle in RetrievalBatchResult
        Caller->>Agent2: screen_candidate_evidence(rubric, bundle)
        Agent2->>Agent2: verify_quote_in_resume() filters out unquoted/fabricated skill claims
        Agent2->>Agent2: calculate_candidate_score() computes exact 50/25/15/10 Python score
    end
```
