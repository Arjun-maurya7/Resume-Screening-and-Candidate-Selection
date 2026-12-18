"""Stage 3 unit and integration tests for Agent 1 (JDRubricExtractor), RubricService, and AutoHireRAGRetriever."""

from __future__ import annotations

import sys
from typing import Any

import pandas as pd
import pytest
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.faiss import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from autohire.agents.jd_extractor import JDExtractionError, extract_jd_rubric
from autohire.compat import register_legacy_langchain_aliases
from autohire.config import PROJECT_ROOT
from autohire.db import AutoHireDatabase
from autohire.rag.retriever_adapter import (
    AutoHireRAGRetriever,
    RAGRetriever,
    parse_subquestions,
    retrieve_candidate_evidence,
    rubric_to_search_query,
)
from autohire.schemas import ApplicantRecord, JDRubric
from autohire.services.rubric_service import (
    RubricNotApprovedError,
    approve_jd_rubric,
    create_and_extract_rubric,
    require_approved_rubric,
)

register_legacy_langchain_aliases()
_DEMO_DIR = str(PROJECT_ROOT / "demo")
if _DEMO_DIR not in sys.path:
    sys.path.insert(0, _DEMO_DIR)

from ingest_data import ingest as demo_ingest  # noqa: E402


def _sample_jd_text() -> str:
    return (
        "Senior Python Backend Developer\n"
        "We are seeking a Python Backend Engineer with at least 3 years of production experience "
        "building RESTful APIs using FastAPI and PostgreSQL. Nice-to-have skills include Docker and AWS. "
        "Candidates should hold a B.S. in Computer Science or equivalent and demonstrate API scalability."
    )


def _sample_rubric() -> JDRubric:
    return JDRubric(
        job_title="Senior Python Backend Developer",
        must_have_skills=["Python", "FastAPI", "PostgreSQL"],
        nice_to_have_skills=["Docker", "AWS"],
        min_years_experience=3.0,
        required_qualifications=["B.S. in Computer Science"],
        evaluation_criteria=["Production REST API design", "Database query optimization"],
    )


def _records_to_applications_df(records: list[ApplicantRecord]) -> pd.DataFrame:
    rows = []
    for idx, rec in enumerate(records, start=1):
        rows.append(
            {
                "ID": rec.external_applicant_id,
                "Resume": rec.resume_text,
                "application_id": rec.application_id or (100 + idx),
                "candidate_id": rec.candidate_id or idx,
                "full_name": rec.full_name,
                "email": rec.email,
                "applied_role": rec.applied_role,
                "source_type": rec.source_type,
            }
        )
    return pd.DataFrame(rows)


class _DeterministicChunkEmbeddings(Embeddings):
    """Deterministic unit-norm embeddings for testing FAISS cosine retrieval without overwrite."""

    _VECTORS: dict[str, list[float]] = {
        "query": [1.0, 0.0, 0.0, 0.0],
        "alpha_strong": [1.0, 0.0, 0.0, 0.0],      # distance 0.0
        "beta_medium": [0.8, 0.6, 0.0, 0.0],       # distance 0.4
        "gamma_fair": [0.6, 0.8, 0.0, 0.0],        # distance 0.8
        "alpha_weak": [0.2, 0.0, 0.979796, 0.0],   # distance 1.6
    }

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            if "ALPHA_STRONG" in text:
                vectors.append(self._VECTORS["alpha_strong"])
            elif "ALPHA_WEAK" in text:
                vectors.append(self._VECTORS["alpha_weak"])
            elif "BETA_MEDIUM" in text:
                vectors.append(self._VECTORS["beta_medium"])
            elif "GAMMA_FAIR" in text:
                vectors.append(self._VECTORS["gamma_fair"])
            else:
                vectors.append([0.0, 0.0, 0.0, 1.0])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._VECTORS["query"]


@pytest.fixture(scope="module")
def minilm_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )


def test_extract_jd_rubric_supports_mock_llm_variants_and_ac_rub_01() -> None:
    expected = _sample_rubric()
    captured_prompts: list[Any] = []

    class _StructuredRunner:
        def invoke(self, messages: Any) -> JDRubric:
            captured_prompts.append(messages)
            return expected

    class _ChatOpenAIMock:
        def __init__(self) -> None:
            self.schema_received: Any = None

        def with_structured_output(self, schema: Any) -> _StructuredRunner:
            self.schema_received = schema
            return _StructuredRunner()

    openai_mock = _ChatOpenAIMock()
    rubric = extract_jd_rubric(
        _sample_jd_text(),
        job_title_hint="Senior Python Backend Developer",
        llm=openai_mock,
    )
    assert openai_mock.schema_received is JDRubric
    assert rubric == expected
    assert rubric.min_years_experience >= 0.0
    assert len(captured_prompts) == 1
    assert "Target Role / Job Title Hint: Senior Python Backend Developer" in captured_prompts[0][1].content

    class _JsonMessageRunnable:
        def invoke(self, messages: Any) -> AIMessage:
            return AIMessage(content=f"```json\n{expected.model_dump_json()}\n```")

    from_runnable = extract_jd_rubric(_sample_jd_text(), llm=_JsonMessageRunnable())
    assert from_runnable == expected

    from_callable = extract_jd_rubric(
        _sample_jd_text(),
        llm=lambda _msgs: expected.model_dump(),
    )
    assert from_callable == expected


def test_extract_jd_rubric_rejects_short_jd_and_missing_key() -> None:
    with pytest.raises(ValueError, match="at least 20"):
        extract_jd_rubric("Too short JD")

    with pytest.raises(ValueError, match="at least 20"):
        extract_jd_rubric("                    ")

    with pytest.raises(JDExtractionError, match="API key"):
        extract_jd_rubric(_sample_jd_text(), api_key="")

    with pytest.raises(JDExtractionError, match="invalid JDRubric"):
        extract_jd_rubric(_sample_jd_text(), llm=lambda _msgs: '{"job_title": ""}')


def test_rubric_service_draft_gate_edits_and_approval_audit() -> None:
    db = AutoHireDatabase(":memory:")
    try:
        initial = _sample_rubric()

        class _MockLLM:
            def invoke(self, _messages: Any) -> JDRubric:
                return initial

        draft = create_and_extract_rubric(
            db,
            _sample_jd_text(),
            job_title_hint="Senior Python Backend Developer",
            llm=_MockLLM(),
        )
        assert draft.approval_status == "DRAFT"
        assert draft.approved_by is None
        assert draft.approved_at is None

        # AC-RUB-03: DRAFT rubrics must block screening
        with pytest.raises(RubricNotApprovedError):
            require_approved_rubric(db, draft.job_id)

        with pytest.raises(RubricNotApprovedError):
            require_approved_rubric(db, draft.job_id, rubric_id=draft.id)

        # AC-RUB-02 & AC-RUB-04: HR edits + approval metadata persistence
        edited = JDRubric(
            job_title="Staff Python Backend Engineer",
            must_have_skills=["Python", "FastAPI", "PostgreSQL", "Redis"],
            nice_to_have_skills=["Kubernetes"],
            min_years_experience=5.0,
            required_qualifications=["B.S. in Computer Science or equivalent"],
            evaluation_criteria=["High-throughput API architecture"],
        )
        approved = approve_jd_rubric(
            db,
            draft.id,
            edited_rubric=edited,
            approved_by="hr_director_sara",
        )
        assert approved.approval_status == "APPROVED"
        assert approved.approved_by == "hr_director_sara"
        assert approved.approved_at is not None
        assert approved.job_title == "Staff Python Backend Engineer"
        assert approved.must_have_skills == ["Python", "FastAPI", "PostgreSQL", "Redis"]
        assert approved.min_years_experience == 5.0

        verified = require_approved_rubric(db, draft.job_id)
        assert verified.id == approved.id
        assert verified.approval_status == "APPROVED"

        # Mismatched job_id or missing rubric_id is rejected
        with pytest.raises(RubricNotApprovedError):
            require_approved_rubric(db, draft.job_id + 999, rubric_id=approved.id)

        # Newer version supersedes earlier approved rubric
        second_draft = create_and_extract_rubric(
            db,
            _sample_jd_text(),
            job_id=draft.job_id,
            llm=_MockLLM(),
        )
        assert second_draft.version == 2
        second_approved = approve_jd_rubric(db, second_draft.id, approved_by="hr_lead")
        assert second_approved.approval_status == "APPROVED"

        with pytest.raises(RubricNotApprovedError):
            require_approved_rubric(db, draft.job_id, rubric_id=approved.id)

        assert require_approved_rubric(db, draft.job_id).id == second_approved.id
    finally:
        db.close()


def test_parse_subquestions_and_rubric_to_search_query() -> None:
    query = rubric_to_search_query(_sample_rubric())
    assert "Role: Senior Python Backend Developer" in query
    assert "Must-have skills: Python, FastAPI, PostgreSQL" in query
    assert "Nice-to-have skills: Docker, AWS" in query
    assert "Minimum experience: 3 years" in query

    assert rubric_to_search_query("  Python FastAPI engineer  ") == "Python FastAPI engineer"
    with pytest.raises(ValueError):
        rubric_to_search_query("   ")

    # Single-newline numbered output inside ChatBot.generate_subquestions() 1-item list
    single_newline = [
        "1. Python and FastAPI API engineering skills\n"
        "2. PostgreSQL schema and query tuning\n"
        "3. Docker and AWS cloud deployment\n"
    ]
    assert parse_subquestions(single_newline) == [
        "Python and FastAPI API engineering skills",
        "PostgreSQL schema and query tuning",
        "Docker and AWS cloud deployment",
    ]

    # Double-newline multi-line blocks with indented bullets + empty entries
    double_newline = (
        "\n1. Backend Skills:\n  - Python and FastAPI\n  - PostgreSQL\n\n"
        "   \n\n"
        "2. Cloud Experience:\n  - Docker\n  - AWS\n\n"
        "1. Backend Skills:\n  - Python and FastAPI\n  - PostgreSQL\n"
    )
    assert parse_subquestions(double_newline) == [
        "Backend Skills:\n- Python and FastAPI\n- PostgreSQL",
        "Cloud Experience:\n- Docker\n- AWS",
    ]


def test_chunk_score_overwrite_fix_preserves_strongest_chunk_per_applicant() -> None:
    docs = [
        Document(page_content="ALPHA_STRONG Python FastAPI PostgreSQL lead architect", metadata={"ID": "APP-ALPHA"}),
        Document(page_content="BETA_MEDIUM Python developer", metadata={"ID": "APP-BETA"}),
        Document(page_content="GAMMA_FAIR Backend developer", metadata={"ID": "APP-GAMMA"}),
        Document(page_content="ALPHA_WEAK Unrelated hobbies and volunteer notes", metadata={"ID": "APP-ALPHA"}),
    ]
    embeddings = _DeterministicChunkEmbeddings()
    vectorstore = FAISS.from_documents(docs, embeddings, distance_strategy=DistanceStrategy.COSINE)

    # Legacy 2-column DataFrame backward compatibility (ID, Resume only)
    legacy_df = pd.DataFrame(
        [
            {"ID": "APP-ALPHA", "Resume": "Full resume text for Alpha."},
            {"ID": "APP-BETA", "Resume": "Full resume text for Beta."},
            {"ID": "APP-GAMMA", "Resume": "Full resume text for Gamma."},
        ]
    )

    retriever = AutoHireRAGRetriever(vectorstore, legacy_df)
    assert isinstance(retriever, RAGRetriever)

    # Confirm legacy RAGRetriever.__retrieve_docs_id__ had the overwrite bug on APP-ALPHA
    legacy_scores = RAGRetriever(vectorstore, legacy_df).__retrieve_docs_id__("query", k=4)
    assert float(legacy_scores["APP-ALPHA"]) == pytest.approx(1.6, abs=1e-4)

    batch = retrieve_candidate_evidence(
        vectorstore,
        legacy_df,
        "Python FastAPI PostgreSQL engineer",
        rag_mode="Generic RAG",
        chunks_per_candidate=3,
    )
    assert batch.total_pool_size == 3
    assert [c.external_applicant_id for c in batch.candidates] == [
        "APP-ALPHA",
        "APP-BETA",
        "APP-GAMMA",
    ]

    alpha = batch.candidates[0]
    assert alpha.rank == 1
    assert alpha.best_distance_score == pytest.approx(0.0, abs=1e-4)
    assert alpha.full_resume_text == "Full resume text for Alpha."
    assert alpha.application_id is None
    assert len(alpha.matched_chunks) == 2
    assert alpha.matched_chunks[0].chunk_text.startswith("ALPHA_STRONG")
    assert alpha.matched_chunks[0].distance_score == pytest.approx(0.0, abs=1e-4)
    assert alpha.matched_chunks[0].similarity_score == pytest.approx(1.0, abs=1e-5)
    assert alpha.matched_chunks[1].chunk_text.startswith("ALPHA_WEAK")
    assert alpha.matched_chunks[1].distance_score == pytest.approx(1.6, abs=1e-4)
    assert alpha.matched_chunks[1].similarity_score == pytest.approx(0.2, abs=1e-4)

    # Direct AutoHireRAGRetriever call with small chunk_k keeps unmatched pool candidates at bottom
    partial = retriever.retrieve_evidence(["query"], rag_mode="Generic RAG", chunk_k=2)
    assert len(partial.candidates) == 3
    assert partial.candidates[2].external_applicant_id == "APP-GAMMA"
    assert partial.candidates[2].rrf_score == 0.0
    assert partial.candidates[2].best_distance_score is None
    assert partial.candidates[2].matched_chunks == []

    # Direct RAGRetriever API compatibility: retrieve_id_and_rerank & retrieve_documents_with_id
    reranked = retriever.retrieve_id_and_rerank(["query"])
    assert list(reranked.keys()) == ["APP-ALPHA", "APP-BETA", "APP-GAMMA"]
    resumes_all = retriever.retrieve_documents_with_id(reranked, threshold=None)
    assert len(resumes_all) == 3
    assert resumes_all[0].startswith("Applicant ID APP-ALPHA\nFull resume text for Alpha.")


def test_pool_wide_generic_rag_and_rag_fusion_exceeding_top_5_with_demo_ingest(
    minilm_embeddings: HuggingFaceEmbeddings,
) -> None:
    long_filler = (
        "Led weekly sprint planning, documented internal architecture runbooks, mentored junior teammates, "
        "collaborated across product design reviews, and maintained compliance checklists across quarters. "
    ) * 18  # > 2,500 chars so RecursiveCharacterTextSplitter(1024, 500) produces >= 3 chunks

    records = [
        ApplicantRecord(
            external_applicant_id="APP-01",
            full_name="Alice Strong",
            email="alice@example.com",
            applied_role="Senior Python Backend Developer",
            resume_text=(
                "Senior Python Backend Engineer with 6 years building FastAPI microservices and PostgreSQL databases. "
                "Deployed containerized services on Docker and AWS ECS with automated pytest suites. "
                + long_filler
            ),
        ),
        ApplicantRecord(
            external_applicant_id="APP-02",
            full_name="Bob Backend",
            email="bob@example.com",
            applied_role="Python Developer",
            resume_text=(
                "Python and FastAPI developer with 4 years of REST API development, SQL indexing, and Docker CI/CD. "
                "Holds a B.S. in Computer Science."
            ),
        ),
        ApplicantRecord(
            external_applicant_id="APP-03",
            full_name="Carol MultiChunk",
            email="carol@example.com",
            applied_role="Backend Engineer",
            resume_text=(
                "Software Engineer experienced in project coordination and agile ceremonies. "
                + long_filler
                + " Specialized in Python FastAPI REST endpoints, PostgreSQL tuning, and AWS Lambda deployment."
            ),
        ),
        ApplicantRecord(
            external_applicant_id="APP-04",
            full_name="Dan Data",
            email="dan@example.com",
            applied_role="Data Analyst",
            resume_text="SQL reporting analyst working with Tableau dashboards, Excel macros, and business KPIs.",
        ),
        ApplicantRecord(
            external_applicant_id="APP-05",
            full_name="Eve Frontend",
            email="eve@example.com",
            applied_role="Frontend Engineer",
            resume_text="React, TypeScript, CSS3, and Figma UI developer focused on accessibility and responsive design.",
        ),
        ApplicantRecord(
            external_applicant_id="APP-06",
            full_name="Frank Java",
            email="frank@example.com",
            applied_role="Java Developer",
            resume_text="Java Spring Boot and Oracle SQL engineer maintaining legacy banking SOAP services.",
        ),
        ApplicantRecord(
            external_applicant_id="APP-07",
            full_name="Grace Mobile",
            email="grace@example.com",
            applied_role="Mobile Developer",
            resume_text="Flutter and Swift iOS mobile application developer shipping consumer e-commerce apps.",
        ),
        ApplicantRecord(
            external_applicant_id="APP-08",
            full_name="Hank Marketing",
            email="hank@example.com",
            applied_role="Marketing Specialist",
            resume_text="Digital marketing campaign strategist managing SEO, Google Ads, and social media calendars.",
        ),
    ]
    assert len(records[0].resume_text) > 2500
    assert len(records[2].resume_text) > 2500

    applications_df = _records_to_applications_df(records)
    vectorstore = demo_ingest(applications_df, "Resume", minilm_embeddings)
    rubric = _sample_rubric()

    # 1. Generic RAG over full 8-applicant pool (no truncation at 5)
    generic_res = retrieve_candidate_evidence(
        vectorstore,
        applications_df,
        rubric,
        rag_mode="Generic RAG",
        top_k_candidates=None,
        chunks_per_candidate=3,
    )
    assert generic_res.rag_mode == "Generic RAG"
    assert len(generic_res.queries_used) == 1
    assert generic_res.total_pool_size == 8
    assert len(generic_res.candidates) == 8
    assert [c.rank for c in generic_res.candidates] == list(range(1, 9))

    resume_by_id = {rec.external_applicant_id: rec.resume_text for rec in records}
    for bundle in generic_res.candidates:
        assert bundle.full_resume_text == resume_by_id[bundle.external_applicant_id]
        assert bundle.application_id is not None
        assert len(bundle.matched_chunks) <= 3
        distances = [chunk.distance_score for chunk in bundle.matched_chunks]
        assert distances == sorted(distances)
        for chunk in bundle.matched_chunks:
            expected_sim = round(max(0.0, 1.0 - chunk.distance_score / 2.0), 6)
            assert chunk.similarity_score == pytest.approx(expected_sim, abs=1e-6)

    top_three_generic = {c.external_applicant_id for c in generic_res.candidates[:3]}
    assert "APP-01" in top_three_generic
    assert "APP-02" in top_three_generic

    # 2. RAG Fusion using ChatBot.generate_subquestions flow with single-newline mock AIMessage
    class _FusionMockLLM:
        def invoke(self, _messages: Any) -> AIMessage:
            return AIMessage(
                content=(
                    "1. Python FastAPI backend microservices and REST API development\n"
                    "2. PostgreSQL SQL database schema optimization\n"
                    "3. Docker containerization and AWS cloud deployment"
                )
            )

    fusion_res = retrieve_candidate_evidence(
        vectorstore,
        applications_df,
        rubric,
        rag_mode="RAG Fusion",
        top_k_candidates=None,
        chunks_per_candidate=2,
        llm=_FusionMockLLM(),
    )
    assert fusion_res.rag_mode == "RAG Fusion"
    assert len(fusion_res.queries_used) == 4
    assert fusion_res.total_pool_size == 8
    assert len(fusion_res.candidates) == 8
    assert fusion_res.candidates[0].external_applicant_id in {"APP-01", "APP-02", "APP-03"}
    assert all(len(c.matched_chunks) <= 2 for c in fusion_res.candidates)

    # Verify Small-to-Big full_resume_text preserved for multi-chunk APP-03
    carol_bundle = next(c for c in fusion_res.candidates if c.external_applicant_id == "APP-03")
    assert carol_bundle.full_resume_text == resume_by_id["APP-03"]
    assert len(carol_bundle.matched_chunks) >= 1

    # 3. Optional top_k_candidates slicing preserves total_pool_size=8
    sliced_res = retrieve_candidate_evidence(
        vectorstore,
        applications_df,
        rubric,
        rag_mode="RAG Fusion",
        top_k_candidates=6,
        chunks_per_candidate=2,
        llm=_FusionMockLLM(),
    )
    assert sliced_res.total_pool_size == 8
    assert len(sliced_res.candidates) == 6
