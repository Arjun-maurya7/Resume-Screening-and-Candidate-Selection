"""Page 2: Application Ingestion (CSV, Bulk PDF, Synthetic Demo Dataset, and FAISS Indexing)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from autohire.config import AppConfig
from autohire.db import AutoHireDatabase
from autohire.demo_assets import load_synthetic_csv_bytes
from autohire.ingestion import (
    CsvParseError,
    CsvSchemaError,
    applications_to_dataframe,
    ingest_csv,
    ingest_pdfs,
    persist_applications,
)
from autohire.rag import build_faiss_index
from autohire.schemas import IngestionReport
from autohire.ui.state import (
    NAV_SCREENING,
    faiss_index_exists,
    get_cached_embedding_model,
    request_navigation,
    set_cached_vectorstore,
)


def _persist_and_record_report(db: AutoHireDatabase, parsed_report: IngestionReport) -> IngestionReport:
    """Persist parsed records to SQLite and save the resulting report in session state."""
    persisted = persist_applications(db, parsed_report, job_id=None)
    st.session_state["last_ingestion_report"] = persisted
    return persisted


def _render_ingestion_summary(report: IngestionReport) -> None:
    """Display structured metrics and warnings for the latest ingestion run."""
    cols = st.columns(4)
    cols[0].metric("Total Rows Processed", report.total_rows)
    cols[1].metric("Newly Ingested", report.ingested_count)
    cols[2].metric("Duplicates Skipped", report.skipped_duplicates)
    cols[3].metric("Missing Email Warnings", report.missing_email_count)

    if report.warnings:
        with st.expander(f"Ingestion Warnings ({len(report.warnings)})", expanded=False):
            for warning in report.warnings:
                st.warning(warning)


def render(db: AutoHireDatabase, config: AppConfig) -> None:
    """Render the Application Ingestion section."""
    st.subheader("Application Ingestion & FAISS Vector Indexing")
    st.caption(
        "Ingest candidate applications from Google Form CSVs, legacy [ID, Resume] CSVs, bulk PDF resumes, "
        "or the deterministic 6-candidate synthetic demo dataset."
    )

    if "_ingestion_flash" in st.session_state:
        level, msg = st.session_state.pop("_ingestion_flash")
        if level == "warning":
            st.warning(msg)
        else:
            st.success(msg)

    with st.container(border=True):
        demo_col, info_col = st.columns([2, 3])
        with demo_col:
            if st.button(
                "Load Synthetic Demo Dataset (6 Candidates)",
                key="btn_load_synthetic_demo",
                type="primary",
                width="stretch",
            ):
                try:
                    raw_bytes = load_synthetic_csv_bytes()
                    parsed = ingest_csv(raw_bytes, filename="synthetic_candidates.csv")
                    persisted = _persist_and_record_report(db, parsed)
                    st.session_state["_ingestion_flash"] = (
                        "success",
                        f"Loaded synthetic dataset: {persisted.ingested_count} new record(s) persisted, "
                        f"{persisted.skipped_duplicates} duplicate(s) skipped.",
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to load synthetic demo dataset: {exc}")
        with info_col:
            st.caption(
                "Includes 6 realistic profiles (`SYN-001` through `SYN-006`) covering strong matches, "
                "borderline data/platform fits, junior profiles, unrelated domains, and sparse resumes."
            )

    tab_csv, tab_pdf = st.tabs(["CSV Upload (Google Form / Legacy)", "Bulk PDF Resume Upload"])

    with tab_csv:
        st.caption(
            "Supported CSV schemas: Google Form exports (`Applicant ID`, `Name`, `Email`, `Role`, `Resume`) "
            "or legacy baseline CSVs (`ID`, `Resume`)."
        )
        csv_default_role = st.text_input(
            "Default Applied Role (used if CSV omits Role)",
            value="",
            key="csv_default_role",
            placeholder="e.g., Python Backend Developer",
        )
        uploaded_csv = st.file_uploader(
            "Upload Candidate CSV",
            type=["csv"],
            key="csv_file_uploader",
        )
        if st.button(
            "Ingest Uploaded CSV",
            key="btn_ingest_csv",
            disabled=uploaded_csv is None,
        ):
            if uploaded_csv is not None:
                try:
                    parsed = ingest_csv(
                        uploaded_csv.getvalue(),
                        filename=uploaded_csv.name,
                        default_applied_role=csv_default_role or None,
                    )
                    persisted = _persist_and_record_report(db, parsed)
                    st.session_state["_ingestion_flash"] = (
                        "success",
                        f"CSV '{uploaded_csv.name}': ingested {persisted.ingested_count} new application(s), "
                        f"skipped {persisted.skipped_duplicates} duplicate(s).",
                    )
                    st.rerun()
                except (CsvSchemaError, CsvParseError, ValueError) as exc:
                    st.error(f"CSV ingestion error: {exc}")

    with tab_pdf:
        st.caption(
            "Upload multiple selectable-text `.pdf` resumes. Corrupt, encrypted, or empty PDFs are "
            "isolated as warnings without halting valid resumes."
        )
        pdf_default_role = st.text_input(
            "Default Applied Role for PDF Batch",
            value="",
            key="pdf_default_role",
            placeholder="e.g., Backend Engineer",
        )
        uploaded_pdfs = st.file_uploader(
            "Upload PDF Resumes",
            type=["pdf"],
            accept_multiple_files=True,
            key="pdf_file_uploader",
        )
        if st.button(
            "Ingest Uploaded PDFs",
            key="btn_ingest_pdfs",
            disabled=not uploaded_pdfs,
        ):
            if uploaded_pdfs:
                pdf_inputs = [(f.name, f.getvalue()) for f in uploaded_pdfs]
                parsed = ingest_pdfs(
                    pdf_inputs,
                    default_applied_role=pdf_default_role or None,
                )
                persisted = _persist_and_record_report(db, parsed)
                if persisted.ingested_count > 0:
                    st.session_state["_ingestion_flash"] = (
                        "success",
                        f"PDF batch complete: ingested {persisted.ingested_count} resume(s), "
                        f"skipped {persisted.skipped_duplicates} duplicate(s).",
                    )
                else:
                    st.session_state["_ingestion_flash"] = (
                        "warning",
                        "No new valid PDF applications were ingested. Check warnings below.",
                    )
                st.rerun()

    last_report: IngestionReport | None = st.session_state.get("last_ingestion_report")
    if last_report is not None:
        st.markdown("### Latest Ingestion Summary")
        _render_ingestion_summary(last_report)

    st.divider()
    st.markdown("### Stored Applications & FAISS Vectorstore")

    apps = db.list_applications()
    indexed_count = sum(1 for row in apps if int(row.get("faiss_indexed") or 0) == 1)
    unindexed_apps = db.list_applications(only_unindexed=True)
    index_ready = faiss_index_exists(config)

    idx_cols = st.columns(3)
    idx_cols[0].metric("Stored Applications", len(apps))
    idx_cols[1].metric("FAISS Indexed", indexed_count)
    idx_cols[2].metric("Pending Indexing", len(unindexed_apps))

    if not apps:
        st.info("No applications stored in SQLite yet. Load the synthetic demo dataset or upload files above.")
        return

    preview_df = applications_to_dataframe(apps)
    indexed_by_app_id = {int(row["id"]): bool(row.get("faiss_indexed")) for row in apps}
    display_df = pd.DataFrame(
        {
            "Applicant ID": preview_df["ID"],
            "Name": preview_df["full_name"].fillna("—"),
            "Email": preview_df["email"].fillna("Missing"),
            "Applied Role": preview_df["applied_role"].fillna("—"),
            "Source": preview_df["source_type"].fillna("CSV"),
            "FAISS Indexed": [
                "Yes" if indexed_by_app_id.get(int(aid), False) else "No"
                if aid is not None and not pd.isna(aid)
                else "No"
                for aid in preview_df["application_id"]
            ],
            "Resume Preview": [
                (txt[:117] + "...") if len(txt) > 120 else txt
                for txt in preview_df["Resume"].astype(str)
            ],
        }
    )
    st.dataframe(display_df, width="stretch", hide_index=True)

    action_col1, action_col2 = st.columns([2, 1])
    with action_col1:
        if st.button(
            "Build / Update FAISS Index",
            key="btn_build_faiss",
            type="primary",
            disabled=len(apps) == 0,
            width="stretch",
        ):
            progress_bar = st.progress(0, text="Preparing embedding model...")
            try:
                emb_model = get_cached_embedding_model(config.embedding_model)
                use_incremental = index_ready and len(unindexed_apps) > 0
                target_apps = unindexed_apps if use_incremental else apps
                existing_path = config.autohire_faiss_path if use_incremental else None

                progress_bar.progress(
                    35,
                    text=f"Generating FAISS embeddings for {len(target_apps)} application(s)...",
                )
                vectorstore, built_df = build_faiss_index(
                    target_apps,
                    embedding_model=emb_model,
                    persist_path=config.autohire_faiss_path,
                    existing_index_path=existing_path,
                    db=db,
                )
                set_cached_vectorstore(config, vectorstore)
                progress_bar.progress(100, text="FAISS index build complete!")
                ntotal = getattr(getattr(vectorstore, "index", None), "ntotal", 0)
                st.session_state["_ingestion_flash"] = (
                    "success",
                    f"FAISS index built and saved ({len(built_df)} processed, {ntotal} total chunks indexed).",
                )
                st.rerun()
            except Exception as exc:
                progress_bar.empty()
                st.error(f"FAISS indexing failed: {exc}")

    with action_col2:
        st.button(
            "Proceed to JD & Screening →",
            key="ingestion_goto_screening",
            on_click=request_navigation,
            args=(NAV_SCREENING,),
            width="stretch",
        )
