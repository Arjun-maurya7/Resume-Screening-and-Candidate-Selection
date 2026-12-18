"""Stage 2 unit and integration tests for CSV, PDF, Google Sheets ingestion, persistence, and FAISS indexing."""

from __future__ import annotations

import io
from pathlib import Path

import httpx
import pandas as pd
import pypdf
import pytest
from langchain_community.vectorstores.faiss import DistanceStrategy

from autohire.config import PROJECT_ROOT
from autohire.db import AutoHireDatabase
from autohire.ingestion.csv_ingestor import CsvParseError, CsvSchemaError, ingest_csv
from autohire.ingestion.pdf_ingestor import (
    PdfExtractionError,
    extract_metadata_from_text,
    ingest_pdfs,
    parse_single_pdf,
)
from autohire.ingestion.pipeline import (
    STANDARD_DATAFRAME_COLUMNS,
    applications_to_dataframe,
    persist_applications,
)
from autohire.ingestion.sheets_ingestor import (
    InvalidGoogleSheetUrlError,
    SheetAccessError,
    build_google_sheet_csv_url,
    ingest_google_sheet,
)
from autohire.rag.indexer import build_faiss_index, get_embedding_model, load_faiss_index

SYNTHETIC_CSV = PROJECT_ROOT / "data" / "main-data" / "synthetic-resumes.csv"
PDF_RESUMES_CSV = PROJECT_ROOT / "data" / "supplementary-data" / "pdf-resumes.csv"
PDF_RESUMES_DIR = PROJECT_ROOT / "data" / "supplementary-data" / "pdf-resumes"


def _make_blank_pdf_bytes() -> bytes:
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_encrypted_pdf_bytes() -> bytes:
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret-password")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture(scope="module")
def shared_embedding_model():
    return get_embedding_model("sentence-transformers/all-MiniLM-L6-v2")


def test_google_form_csv_ingestion_variants_and_fallbacks() -> None:
    """AC-ING-01: Google Form CSVs, header variants, fallback IDs/metadata, short-row & duplicate handling."""
    csv_payload = (
        "Applicant ID,Full Name,Email Address,Phone,Applied Role,Resume\n"
        "APP-101,Ada Lovelace,ADA@EXAMPLE.COM,555-123-4567,Backend Engineer,"
        "\"Built distributed Python and FastAPI microservices with PostgreSQL over 5 years.\"\n"
        ",Grace Hopper,,,Staff Engineer,"
        "\"Name: Grace Hopper\\nEmail: grace@navy.mil\\nPhone: (202) 555-0144\\nCompiler and systems engineer with 10 years experience.\"\n"
        "APP-101,Ada Lovelace,ADA@EXAMPLE.COM,555-123-4567,Backend Engineer,"
        "\"Built distributed Python and FastAPI microservices with PostgreSQL over 5 years.\"\n"
        "APP-SHORT,Too Short,short@example.com,,QA Engineer,N/A\n"
        "APP-NO-EMAIL,No Mail,,,Data Analyst,"
        "\"Experienced SQL and Tableau analyst delivering executive KPI dashboards.\"\n"
    )

    report = ingest_csv(csv_payload.encode("utf-8"), filename="google_form_responses.csv")
    assert report.total_rows == 5
    assert report.ingested_count == 3
    assert report.skipped_duplicates == 1
    assert report.missing_email_count == 1
    assert len(report.records) == 3

    ada, grace, no_mail = report.records
    assert ada.external_applicant_id == "APP-101"
    assert ada.full_name == "Ada Lovelace"
    assert ada.email == "ada@example.com"
    assert ada.phone == "555-123-4567"
    assert ada.applied_role == "Backend Engineer"
    assert ada.source_type == "CSV"
    assert ada.source_ref == "google_form_responses.csv"

    assert grace.external_applicant_id.startswith("CSV-")
    assert len(grace.external_applicant_id) == 12
    assert grace.full_name == "Grace Hopper"
    assert grace.email == "grace@navy.mil"
    assert grace.phone == "(202) 555-0144"
    assert grace.applied_role == "Staff Engineer"

    assert no_mail.external_applicant_id == "APP-NO-EMAIL"
    assert no_mail.has_valid_email is False
    assert any("too short" in w.lower() for w in report.warnings)
    assert any("APP-NO-EMAIL" in w for w in report.warnings)


def test_csv_category_alias_explicit_column_map_and_errors() -> None:
    variant_csv = (
        "Candidate_ID,  Email_Address ,Category,Profile\n"
        "CAND-9,  dev@example.org ,ML Engineer,"
        "\"PyTorch and LangChain RAG systems engineer with production vector search.\"\n"
    )
    report = ingest_csv(
        variant_csv,
        column_map={"Profile": "Resume"},
        default_applied_role="Fallback Role",
    )
    assert report.ingested_count == 1
    rec = report.records[0]
    assert rec.external_applicant_id == "CAND-9"
    assert rec.email == "dev@example.org"
    assert rec.applied_role == "ML Engineer"

    # Also verify canonical -> actual column_map direction
    reverse_map_report = ingest_csv(
        variant_csv,
        column_map={"Resume": "Profile", "applied_role": "Category"},
    )
    assert reverse_map_report.ingested_count == 1
    assert reverse_map_report.records[0].applied_role == "ML Engineer"

    with pytest.raises(CsvSchemaError):
        ingest_csv("Name,Email\nAlice,alice@example.com\n")

    with pytest.raises(CsvParseError):
        ingest_csv(b"\xff\xfe\xfa\xfb")

    with pytest.raises(CsvParseError):
        ingest_csv("   \n  ")


def test_legacy_synthetic_resumes_csv_subset_compatibility() -> None:
    """AC-ING-02: Legacy 2-column [ID, Resume] CSV compatibility using synthetic-resumes.csv subset."""
    subset_df = pd.read_csv(SYNTHETIC_CSV, nrows=10)
    subset_csv = subset_df.to_csv(index=False)

    report = ingest_csv(
        subset_csv,
        filename="synthetic-resumes.csv",
        default_applied_role="General Applicant",
    )
    assert report.total_rows == 10
    assert report.ingested_count == 10
    assert report.records[0].external_applicant_id == "0"
    assert report.records[0].source_type == "CSV"
    assert report.records[0].applied_role == "General Applicant"
    assert report.records[1].external_applicant_id == "1"
    assert report.records[1].full_name == "Jane Smith"
    assert report.records[1].email == "janesmith@email.com"
    assert report.missing_email_count >= 1
    assert any("missing or invalid email" in w.lower() for w in report.warnings)

    if PDF_RESUMES_CSV.exists():
        pdf_csv_subset = pd.read_csv(PDF_RESUMES_CSV, nrows=3).to_csv(index=False)
        pdf_csv_report = ingest_csv(pdf_csv_subset, filename="pdf-resumes.csv")
        assert pdf_csv_report.total_rows == 3
        assert pdf_csv_report.ingested_count == 3
        assert pdf_csv_report.records[0].external_applicant_id == "0"


def test_pdf_metadata_extraction_and_bulk_ingestion_with_real_pdfs() -> None:
    """AC-ING-03: Bulk PDF upload & extraction across 5 real resumes + metadata regex extraction."""
    meta = extract_metadata_from_text(
        "Name: Jane Doe\nEmail: JANE.DOE@EXAMPLE.COM\nPhone: (415) 555-0192\nPython Backend Engineer",
        fallback_name="ignored_file_stem",
    )
    assert meta == {
        "email": "jane.doe@example.com",
        "phone": "(415) 555-0192",
        "full_name": "Jane Doe",
    }

    fallback_meta = extract_metadata_from_text(
        "Senior Java Developer\nContact: john.smith@example.org",
        fallback_name="John_Smith_Resume.pdf",
    )
    assert fallback_meta["full_name"] == "John Smith"
    assert fallback_meta["email"] == "john.smith@example.org"

    pdf_paths = sorted(PDF_RESUMES_DIR.glob("*.pdf"))[:5]
    assert len(pdf_paths) == 5

    report = ingest_pdfs(pdf_paths, default_applied_role="Backend Developer")
    assert report.total_rows == 5
    assert report.ingested_count == 5
    assert report.skipped_duplicates == 0
    for rec in report.records:
        assert rec.external_applicant_id.startswith("PDF-")
        assert rec.source_type == "PDF_BULK"
        assert rec.applied_role == "Backend Developer"
        assert len(rec.resume_text.strip()) >= 20
        assert rec.resume_metadata["page_count"] >= 1
        assert rec.resume_metadata["filename"].endswith(".pdf")


def test_corrupt_empty_encrypted_and_duplicate_pdf_resilience() -> None:
    """AC-ING-04: Corrupt, blank, encrypted, and duplicate PDFs are isolated without crashing valid PDFs."""
    valid_paths = sorted(PDF_RESUMES_DIR.glob("*.pdf"))[:2]
    p1_bytes = valid_paths[0].read_bytes()
    p2_bytes = valid_paths[1].read_bytes()

    with pytest.raises(PdfExtractionError):
        parse_single_pdf("corrupt.pdf", b"%PDF-1.4\nnot-actually-valid-pdf")
    with pytest.raises(PdfExtractionError):
        parse_single_pdf("blank.pdf", _make_blank_pdf_bytes())
    with pytest.raises(PdfExtractionError):
        parse_single_pdf("encrypted.pdf", _make_encrypted_pdf_bytes())

    report = ingest_pdfs(
        [
            (valid_paths[0].name, p1_bytes),
            ("corrupt.pdf", b"not a pdf"),
            ("blank.pdf", _make_blank_pdf_bytes()),
            ("encrypted.pdf", _make_encrypted_pdf_bytes()),
            (valid_paths[1].name, p2_bytes),
            ("duplicate_copy.pdf", p1_bytes),
        ]
    )
    assert report.total_rows == 6
    assert report.ingested_count == 2
    assert report.skipped_duplicates == 1
    assert any("corrupt.pdf" in w for w in report.warnings)
    assert any("blank.pdf" in w for w in report.warnings)
    assert any("encrypted.pdf" in w for w in report.warnings)


def test_google_sheets_url_conversion_and_mocked_http() -> None:
    """AC-ING-06: Public Google Sheets URL export conversion, mocked 200 CSV, 403 error, and HTML auth wall."""
    assert (
        build_google_sheet_csv_url(
            "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit#gid=42"
        )
        == "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/export?format=csv&gid=42"
    )
    assert (
        build_google_sheet_csv_url(
            "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit?usp=sharing"
        )
        == "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/export?format=csv"
    )

    with pytest.raises(InvalidGoogleSheetUrlError):
        build_google_sheet_csv_url("https://example.com/spreadsheets/d/123/edit")
    with pytest.raises(InvalidGoogleSheetUrlError):
        build_google_sheet_csv_url("https://docs.google.com/document/d/123/edit")

    sheet_url = "https://docs.google.com/spreadsheets/d/SHEET12345/edit?gid=7#gid=7"
    csv_body = (
        "Applicant ID,Name,Email,Role,Resume\n"
        "GS-1,Katherine Johnson,kj@nasa.gov,Data Scientist,"
        "\"Orbital mechanics and Python numerical modeling expert with 8 years experience.\"\n"
    )

    ok_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            text=csv_body,
            headers={"content-type": "text/csv; charset=utf-8"},
        )
    )
    with httpx.Client(transport=ok_transport) as client:
        report = ingest_google_sheet(sheet_url, http_client=client)
    assert report.ingested_count == 1
    assert report.records[0].source_type == "GOOGLE_SHEETS"
    assert report.records[0].source_ref == sheet_url
    assert report.records[0].email == "kj@nasa.gov"

    forbidden_transport = httpx.MockTransport(
        lambda request: httpx.Response(403, text="Forbidden")
    )
    with httpx.Client(transport=forbidden_transport) as client:
        with pytest.raises(SheetAccessError, match="403"):
            ingest_google_sheet(sheet_url, http_client=client)

    html_wall_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            text="<!DOCTYPE html><html><head><title>Sign in</title></head><body>Google Accounts</body></html>",
            headers={"content-type": "text/html; charset=utf-8"},
        )
    )
    with httpx.Client(transport=html_wall_transport) as client:
        with pytest.raises(SheetAccessError, match="HTML"):
            ingest_google_sheet(sheet_url, http_client=client)

    def _raise_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    timeout_transport = httpx.MockTransport(_raise_timeout)
    with httpx.Client(transport=timeout_transport) as client:
        with pytest.raises(SheetAccessError, match="Timed out"):
            ingest_google_sheet(sheet_url, http_client=client, timeout_seconds=1.0)


def test_sqlite_persistence_deduplication_and_faiss_indexing(
    tmp_path: Path,
    shared_embedding_model,
) -> None:
    """AC-ING-05 & AC-ING-07: SQLite persistence, duplicate skipping, DataFrame contract, and cosine FAISS."""
    csv_data = (
        "Applicant ID,Name,Email,Role,Resume\n"
        "CAND-PY-1,Alice Python,alice@example.com,Backend Developer,"
        "\"Senior Python and FastAPI engineer building PostgreSQL REST microservices and Docker deployments.\"\n"
        "CAND-ML-2,Bob ML,bob@example.com,ML Engineer,"
        "\"Machine learning researcher specializing in PyTorch transformers, NLP, and FAISS vector search.\"\n"
    )
    parsed = ingest_csv(csv_data, filename="batch1.csv")

    db = AutoHireDatabase(tmp_path / "autohire.db")
    try:
        job_id = db.create_job_description("Python Backend Developer", "Need Python, FastAPI, PostgreSQL.")

        first_persist = persist_applications(db, parsed, job_id=job_id)
        assert first_persist.ingested_count == 2
        assert first_persist.skipped_duplicates == 0
        assert all(r.candidate_id is not None and r.application_id is not None for r in first_persist.records)

        # AC-ING-07: Re-ingesting exact same records skips duplicates without creating extra DB rows
        parsed_again = ingest_csv(csv_data, filename="batch1_reupload.csv")
        second_persist = persist_applications(db, parsed_again, job_id=job_id)
        assert second_persist.ingested_count == 0
        assert second_persist.skipped_duplicates == 2
        assert len(db.list_applications(job_id=job_id)) == 2

        df_from_records = applications_to_dataframe(first_persist.records)
        df_from_db = applications_to_dataframe(db.list_applications(job_id=job_id))
        assert list(df_from_records.columns) == STANDARD_DATAFRAME_COLUMNS
        assert list(df_from_db.columns) == STANDARD_DATAFRAME_COLUMNS
        assert df_from_records["ID"].tolist() == ["CAND-PY-1", "CAND-ML-2"]
        assert df_from_db["ID"].tolist() == ["CAND-PY-1", "CAND-ML-2"]

        faiss_dir = tmp_path / "vectorstore-autohire"
        vectorstore, built_df = build_faiss_index(
            first_persist.records,
            embedding_model=shared_embedding_model,
            persist_path=faiss_dir,
            db=db,
        )
        assert list(built_df.columns) == STANDARD_DATAFRAME_COLUMNS
        assert vectorstore.distance_strategy == DistanceStrategy.COSINE
        assert db.list_applications(job_id=job_id, only_unindexed=True) == []

        # AC-ING-05: Every FAISS chunk's metadata["ID"] maps back to exact resume_text in SQLite
        db_by_ext_id = {
            row["external_applicant_id"]: row["resume_text"]
            for row in db.list_applications(job_id=job_id)
        }
        all_docs = [
            vectorstore.docstore.search(doc_id)
            for doc_id in vectorstore.index_to_docstore_id.values()
        ]
        assert len(all_docs) >= 2
        for doc in all_docs:
            ext_id = str(doc.metadata["ID"])
            assert ext_id in db_by_ext_id
            assert doc.page_content in db_by_ext_id[ext_id]

        top_matches = vectorstore.similarity_search_with_score("FastAPI PostgreSQL REST microservices", k=2)
        assert str(top_matches[0][0].metadata["ID"]) == "CAND-PY-1"

        # Incremental update via existing_index_path + load_faiss_index
        extra_csv = (
            "Applicant ID,Name,Email,Role,Resume\n"
            "CAND-FE-3,Carol Frontend,carol@example.com,Frontend Engineer,"
            "\"React, TypeScript, and Next.js UI engineer delivering accessible web apps.\"\n"
        )
        extra_persist = persist_applications(db, ingest_csv(extra_csv), job_id=job_id)
        assert extra_persist.ingested_count == 1
        merged_vs, _ = build_faiss_index(
            extra_persist.records,
            embedding_model=shared_embedding_model,
            existing_index_path=faiss_dir,
            persist_path=faiss_dir,
            db=db,
        )
        reloaded_vs = load_faiss_index(faiss_dir, shared_embedding_model)
        reloaded_ids = {
            str(reloaded_vs.docstore.search(doc_id).metadata["ID"])
            for doc_id in reloaded_vs.index_to_docstore_id.values()
        }
        assert reloaded_ids == {"CAND-PY-1", "CAND-ML-2", "CAND-FE-3"}
        assert len(merged_vs.index_to_docstore_id) == len(reloaded_vs.index_to_docstore_id)
        assert db.list_applications(job_id=job_id, only_unindexed=True) == []

        empty_df = applications_to_dataframe([])
        assert empty_df.empty
        assert list(empty_df.columns) == STANDARD_DATAFRAME_COLUMNS
        with pytest.raises(ValueError, match="empty"):
            build_faiss_index([], embedding_model=shared_embedding_model)
    finally:
        db.close()
