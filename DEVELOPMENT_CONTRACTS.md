# Shared Development Contracts: Stage 2 (Workstream A) & Stage 3 (Workstream B)

> **Purpose:** Frozen interface specification coordinating parallel development of **Stage 2 (Application Ingestion & FAISS Indexing)** and **Stage 3 (JD Rubric Agent & Enhanced RAG Retriever Adapter)** without conflicting edits to shared files.

---

## 1. Shared Pydantic Models (`autohire/schemas.py`)

Both workstreams import and strictly conform to:
- **Stage 2 Output Models:** `ApplicantRecord`, `IngestionReport`
- **Stage 3 Models:** `JDRubric`, `JDRubricRecord`, `RetrievedChunk`, `CandidateEvidenceBundle`, `RetrievalBatchResult`

---

## 2. Database Contract (`autohire/db.py`)

`autohire/db.py` requires **zero modifications**; both workstreams call existing methods:
- **Workstream A (Stage 2):**
  - `db.upsert_candidate_and_application(record: ApplicantRecord, job_id: int | None = None) -> tuple[int, int, bool]`
  - `db.list_applications(job_id: int | None = None, only_unindexed: bool = False) -> list[dict[str, Any]]`
  - `db.mark_applications_indexed(application_ids: list[int], indexed: bool = True) -> None`
- **Workstream B (Stage 3):**
  - `db.create_job_description(title: str, raw_description: str) -> int`
  - `db.save_jd_rubric(job_id: int, rubric: JDRubric, approval_status: RubricApprovalStatus = "DRAFT", approved_by: str | None = None) -> JDRubricRecord`
  - `db.approve_jd_rubric(rubric_id: int, edited_rubric: JDRubric | None = None, approved_by: str = "hr_recruiter") -> JDRubricRecord`
  - `db.get_jd_rubric(rubric_id: int) -> JDRubricRecord | None`
  - `db.get_active_approved_rubric(job_id: int) -> JDRubricRecord | None`

---

## 3. Standardized DataFrame & FAISS `Document.metadata` Contract

- Standardized `applications_df` columns passed to `demo.ingest_data.ingest(df, "Resume", embedding_model)` and `AutoHireRAGRetriever`:
  `["ID", "Resume", "application_id", "candidate_id", "full_name", "email", "applied_role", "source_type"]`
- `"ID"` is **always** `str(external_applicant_id)`.
- `"Resume"` is **always** `resume_text`.
- Chunking & Embeddings (reused from `demo/ingest_data.py`):
  - `chunk_size = 1024`, `chunk_overlap = 500`
  - `embedding_model = "sentence-transformers/all-MiniLM-L6-v2"` (`device="cpu"`)
  - `DistanceStrategy.COSINE` (smaller L2-normalized distance = higher cosine similarity; `similarity_score = max(0.0, 1.0 - distance_score / 2.0)`).
- **Backward Compatibility:** `AutoHireRAGRetriever` must also work when given a legacy 2-column DataFrame (`["ID", "Resume"]`) without optional metadata columns.

---

## 4. Agreed Function Signatures

### Workstream A — Stage 2 Functions

1. **`autohire/ingestion/csv_ingestor.py`**
   ```python
   def ingest_csv(
       csv_source: bytes | str | Path,
       *,
       filename: str = "uploaded.csv",
       default_applied_role: str | None = None,
       column_map: Mapping[str, str] | None = None,
   ) -> IngestionReport: ...
   ```
2. **`autohire/ingestion/pdf_ingestor.py`**
   ```python
   def ingest_pdfs(
       pdf_inputs: Sequence[tuple[str, bytes] | Path],
       *,
       default_applied_role: str | None = None,
       id_prefix: str = "PDF",
   ) -> IngestionReport: ...
   ```
3. **`autohire/ingestion/sheets_ingestor.py`**
   ```python
   def ingest_google_sheet(
       sheet_url: str,
       *,
       default_applied_role: str | None = None,
       timeout_seconds: float = 10.0,
       http_client: httpx.Client | None = None,
   ) -> IngestionReport: ...
   ```
4. **`autohire/ingestion/pipeline.py`**
   ```python
   def persist_applications(
       db: AutoHireDatabase,
       report_or_records: IngestionReport | Sequence[ApplicantRecord],
       *,
       job_id: int | None = None,
   ) -> IngestionReport: ...
   ```
5. **`autohire/rag/indexer.py`**
   ```python
   def build_faiss_index(
       records_or_applications: Sequence[ApplicantRecord | Mapping[str, Any]] | pd.DataFrame,
       *,
       embedding_model: Any | None = None,
       embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
       persist_path: Path | str | None = None,
       existing_index_path: Path | str | None = None,
       db: AutoHireDatabase | None = None,
   ) -> tuple[FAISS, pd.DataFrame]: ...
   ```

### Workstream B — Stage 3 Functions

6. **`autohire/agents/jd_extractor.py`**
   ```python
   def extract_jd_rubric(
       raw_description: str,
       *,
       job_title_hint: str | None = None,
       api_key: str | None = None,
       model: str | None = None,
       temperature: float = 0.1,
       llm: Any | None = None,
   ) -> JDRubric: ...
   ```
7. **`autohire/services/rubric_service.py`**
   ```python
   def approve_jd_rubric(
       db: AutoHireDatabase,
       rubric_id: int,
       *,
       edited_rubric: JDRubric | None = None,
       approved_by: str = "hr_recruiter",
   ) -> JDRubricRecord: ...
   ```
8. **`autohire/rag/retriever_adapter.py`**
   ```python
   def retrieve_candidate_evidence(
       vectorstore: FAISS,
       applications_df: pd.DataFrame,
       rubric_or_query: JDRubric | str,
       *,
       rag_mode: RAGMode = "RAG Fusion",
       top_k_candidates: int | None = None,
       chunks_per_candidate: int = 3,
       api_key: str | None = None,
       model: str | None = None,
       llm: Any | None = None,
   ) -> RetrievalBatchResult: ...
   ```

---

## 5. Disjoint File Ownership

| Owner | Files Owned (Exclusive Write Scope) |
| :--- | :--- |
| **Coordinator (Pre- & Post-Parallel)** | `autohire/schemas.py`, `autohire/*/__init__.py`, `DEVELOPMENT_CONTRACTS.md`, `tests/test_stage2_stage3_integration.py`, `TASKS.md` |
| **Workstream A (Stage 2)** | `autohire/ingestion/pdf_ingestor.py`, `autohire/ingestion/csv_ingestor.py`, `autohire/ingestion/sheets_ingestor.py`, `autohire/ingestion/pipeline.py`, `autohire/rag/indexer.py`, `tests/test_ingestion.py` |
| **Workstream B (Stage 3)** | `autohire/agents/jd_extractor.py`, `autohire/services/rubric_service.py`, `autohire/rag/retriever_adapter.py`, `tests/test_rubric_and_retriever.py` |
| **Read-Only / Untouched** | `demo/*`, `.env`, `data/*`, `vectorstore*/*`, `autohire/db.py`, `autohire/config.py`, `autohire/compat.py`, `tests/test_db.py` |
