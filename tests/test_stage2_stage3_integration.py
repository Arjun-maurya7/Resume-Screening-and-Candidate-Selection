"""End-to-end Stage 2 -> Stage 3 integration tests (CSV -> SQLite -> FAISS -> Rubric -> RAG Fusion)."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from autohire.db import AutoHireDatabase
from autohire.ingestion import ingest_csv, persist_applications
from autohire.rag import build_faiss_index, load_faiss_index, retrieve_candidate_evidence
from autohire.schemas import JDRubric
from autohire.services import approve_jd_rubric, create_and_extract_rubric, require_approved_rubric
from autohire.services.rubric_service import RubricNotApprovedError


class _MockRubricLLM:
    def with_structured_output(self, schema):  # noqa: ANN001
        return self

    def invoke(self, _messages):  # noqa: ANN001
        return JDRubric(
            job_title="Python Backend Developer",
            must_have_skills=["Python", "FastAPI", "SQL", "REST APIs"],
            nice_to_have_skills=["Docker", "PostgreSQL", "AWS"],
            min_years_experience=2.0,
            required_qualifications=["B.S. in Computer Science or equivalent"],
            evaluation_criteria=["Production REST API design", "Relational database optimization"],
        )


class _MockFusionLLM:
    def generate_subquestions(self, _query: str) -> list[str]:
        return [
            "1. Python backend development with FastAPI and REST APIs",
            "2. Relational database experience using SQL and PostgreSQL",
            "3. Containerized deployment with Docker and AWS cloud infrastructure",
        ]


def _build_8_candidate_csv() -> bytes:
    padding_python = (
        "Led architecture reviews, automated CI/CD checks, wrote extensive pytest integration suites, "
        "optimized SQL query plans, and mentored junior backend developers across quarterly release cycles. "
    ) * 14  # > 2,200 chars to span multiple 1024/500 FAISS chunks

    rows = [
        {
            "Applicant ID": "APP-001",
            "Name": "Aarav Sharma",
            "Email": "aarav@example.com",
            "Role": "Python Backend Developer",
            "Resume": (
                "Senior Python Backend Developer with 5 years building FastAPI microservices, REST APIs, "
                "PostgreSQL schemas, SQL migrations, Docker containers, and AWS ECS deployments. "
                + padding_python
            ),
        },
        {
            "Applicant ID": "APP-002",
            "Name": "Maya Lin",
            "Email": "maya@example.com",
            "Role": "Python Backend Developer",
            "Resume": (
                "Backend Software Engineer specializing in Python, FastAPI, SQLAlchemy, PostgreSQL, "
                "REST APIs, Docker Compose, and AWS Lambda for 3.5 years."
            ),
        },
        {
            "Applicant ID": "APP-003",
            "Name": "Carlos Rivera",
            "Email": "carlos@example.com",
            "Role": "Backend Engineer",
            "Resume": (
                "Python Developer with 3 years experience in FastAPI and Django REST APIs, MySQL/SQL "
                "query tuning, and containerized deployments on AWS."
            ),
        },
        {
            "Applicant ID": "APP-004",
            "Name": "Priya Nair",
            "Email": "priya@example.com",
            "Role": "Data Analyst",
            "Resume": (
                "Data Analyst skilled in Python pandas scripting, SQL reporting dashboards, Tableau, "
                "and PostgreSQL analytics pipelines with 2 years experience."
            ),
        },
        {
            "Applicant ID": "APP-005",
            "Name": "Liam Chen",
            "Email": "liam@example.com",
            "Role": "Full Stack Developer",
            "Resume": (
                "Full Stack Engineer working with React, TypeScript, Flask REST APIs, Python, and SQLite."
            ),
        },
        {
            "Applicant ID": "APP-006",
            "Name": "Elena Petrova",
            "Email": "elena@example.com",
            "Role": "Java Enterprise Architect",
            "Resume": (
                "Principal Java J2EE Architect with 9 years in Spring Boot, Hibernate, Oracle WebLogic, "
                "SOAP services, and Maven enterprise banking portals."
            ),
        },
        {
            "Applicant ID": "APP-007",
            "Name": "Jordan Brooks",
            "Email": "jordan@example.com",
            "Role": "Technical Recruiter",
            "Resume": (
                "Talent Acquisition Partner with 6 years sourcing executive leadership, running HR "
                "interview panels, onboarding programs, and employer branding campaigns."
            ),
        },
        {
            "Applicant ID": "APP-008",
            "Name": "Sofia Rossi",
            "Email": "sofia@example.com",
            "Role": "Brand Designer",
            "Resume": (
                "Senior Visual & Brand Designer creating Figma design systems, typography guidelines, "
                "marketing illustrations, and print packaging in Adobe Illustrator."
            ),
        },
    ]

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["Applicant ID", "Name", "Email", "Role", "Resume"])
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def test_end_to_end_stage2_to_stage3_pipeline_with_more_than_5_applicants(tmp_path: Path) -> None:
    db_path = tmp_path / "integration.db"
    faiss_dir = tmp_path / "vectorstore-integration"
    db = AutoHireDatabase(db_path)

    try:
        # 1. Stage 2: CSV ingestion -> SQLite persistence
        csv_bytes = _build_8_candidate_csv()
        parsed_report = ingest_csv(csv_bytes, filename="google_form_export.csv")
        assert parsed_report.total_rows == 8
        assert parsed_report.ingested_count == 8

        persisted_report = persist_applications(db, parsed_report)
        assert persisted_report.ingested_count == 8
        assert all(rec.candidate_id is not None and rec.application_id is not None for rec in persisted_report.records)

        # 2. Stage 2: Build & persist FAISS index via demo/ingest_data.py + all-MiniLM-L6-v2
        vectorstore, apps_df = build_faiss_index(
            persisted_report.records,
            embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
            persist_path=faiss_dir,
            db=db,
        )
        assert len(apps_df) == 8
        assert (faiss_dir / "index.faiss").exists()
        assert (faiss_dir / "index.pkl").exists()

        stored_apps = db.list_applications()
        assert len(stored_apps) == 8
        assert all(row["faiss_indexed"] == 1 for row in stored_apps)
        expected_by_ext_id = {row["external_applicant_id"]: row for row in stored_apps}

        # Reload FAISS from disk to confirm durability
        from autohire.rag.indexer import get_embedding_model

        reloaded_vs = load_faiss_index(faiss_dir, get_embedding_model("sentence-transformers/all-MiniLM-L6-v2"))
        assert reloaded_vs.index.ntotal == vectorstore.index.ntotal

        # 3. Stage 3: Extract JD rubric & enforce HR approval gate
        raw_jd = (
            "We are hiring a Python Backend Developer with 2+ years of experience building "
            "REST APIs using FastAPI and SQL. Docker, PostgreSQL, and AWS are a strong plus."
        )
        draft_rubric = create_and_extract_rubric(
            db,
            raw_jd,
            job_title_hint="Python Backend Developer",
            llm=_MockRubricLLM(),
        )
        assert draft_rubric.approval_status == "DRAFT"

        try:
            require_approved_rubric(db, draft_rubric.job_id, draft_rubric.id)
            raise AssertionError("Expected RubricNotApprovedError for DRAFT rubric")
        except RubricNotApprovedError:
            pass

        approved_rubric = approve_jd_rubric(
            db,
            draft_rubric.id,
            edited_rubric=JDRubric(
                job_title="Python Backend Developer",
                must_have_skills=draft_rubric.must_have_skills,
                nice_to_have_skills=draft_rubric.nice_to_have_skills,
                min_years_experience=2.0,
                required_qualifications=draft_rubric.required_qualifications,
                evaluation_criteria=draft_rubric.evaluation_criteria,
            ),
            approved_by="hr_lead",
        )
        assert approved_rubric.approval_status == "APPROVED"

        # 4. Stage 3: Pool-wide RAG Fusion retrieval (> 5 applicants)
        batch_result = retrieve_candidate_evidence(
            reloaded_vs,
            apps_df,
            approved_rubric,
            rag_mode="RAG Fusion",
            top_k_candidates=None,
            chunks_per_candidate=3,
            llm=_MockFusionLLM(),
        )

        assert batch_result.rag_mode == "RAG Fusion"
        assert len(batch_result.queries_used) == 4
        assert batch_result.total_pool_size == 8
        assert len(batch_result.candidates) == 8  # Exceeds legacy top-5 cap

        # Top 3 positions must belong to the Python FastAPI backend candidates
        top_3_ids = {cand.external_applicant_id for cand in batch_result.candidates[:3]}
        assert top_3_ids == {"APP-001", "APP-002", "APP-003"}

        # Every candidate ID must remain strictly paired with its own resume & verbatim chunks
        for bundle in batch_result.candidates:
            db_row = expected_by_ext_id[bundle.external_applicant_id]
            assert bundle.application_id == db_row["id"]
            assert bundle.full_name == db_row["full_name"]
            assert bundle.email == db_row["email"]
            assert bundle.full_resume_text == db_row["resume_text"]
            for chunk in bundle.matched_chunks:
                assert chunk.chunk_text in bundle.full_resume_text
    finally:
        db.close()
