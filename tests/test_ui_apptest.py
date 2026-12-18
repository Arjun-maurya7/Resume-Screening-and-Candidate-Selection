"""Tests for simplified Auto-Screen & Score-Based Email UI and automation service."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from autohire.config import PROJECT_ROOT
from autohire.db import AutoHireDatabase
from autohire.demo_assets import (
    OfflineMockFusionLLM,
    OfflineMockRubricLLM,
    load_python_backend_jd,
    load_synthetic_csv_bytes,
    make_offline_screener_for_rubric,
)
from autohire.ingestion import ingest_csv, persist_applications
from autohire.services import (
    automate_score_based_outreach,
    get_candidate_leaderboard,
    get_delivery_audit_logs,
    run_automated_screening_pipeline,
)
from autohire.ui.state import (
    DRY_RUN_BADGE_TEXT,
    LLM_MODE_OFFLINE,
    LLM_MODE_OPENAI,
    NAV_AUTO_PIPELINE,
    NAV_DETAILS_AUDIT,
    OfflineCommunicatorAdapter,
    SIMPLE_NAV_SECTIONS,
)

APP_PATH = str((PROJECT_ROOT / "app.py").resolve())


def _find_button(at: AppTest, label: str):
    matches = [btn for btn in at.button if btn.label == label]
    assert len(matches) == 1, f"Expected 1 button '{label}', found {len(matches)}: {[b.label for b in at.button]}"
    return matches[0]


def _find_widget_by_key(elements, key: str):  # noqa: ANN001
    matches = [el for el in elements if el.key == key]
    assert len(matches) == 1, f"Expected 1 widget with key '{key}', found {len(matches)}"
    return matches[0]


def _configure_isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    db_path = tmp_path / "autohire_simple_ui.db"
    faiss_dir = tmp_path / "vectorstore_simple_ui"
    monkeypatch.setenv("SQLITE_DB_PATH", str(db_path))
    monkeypatch.setenv("AUTOHIRE_FAISS_PATH", str(faiss_dir))
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("EMAIL_MODE", "DRY_RUN")
    monkeypatch.setenv("SMTP_EMAIL", "")
    monkeypatch.setenv("SMTP_PASSWORD", "")
    return db_path, faiss_dir


def test_automation_service_score_cutoff_sends_to_exact_qualifying_count() -> None:
    """Selecting a score cutoff auto-accepts and emails only the matching count (others ON_HOLD)."""
    db = AutoHireDatabase(":memory:")
    try:
        report = persist_applications(db, ingest_csv(load_synthetic_csv_bytes(), filename="synthetic.csv"))
        assert report.ingested_count == 6

        run_summary = run_automated_screening_pipeline(
            db,
            raw_jd_text=load_python_backend_jd(),
            rag_mode="RAG Fusion",
            rubric_llm=OfflineMockRubricLLM(),
            screener_llm_factory=lambda r: make_offline_screener_for_rubric(r),
            fusion_llm=OfflineMockFusionLLM(),
        )
        assert run_summary.screening.screened_count == 6

        # Cutoff 82 -> SYN-001 (98.5) and SYN-002 (85.83) qualify (2 people)
        outreach = automate_score_based_outreach(
            db,
            job_id=run_summary.job_id,
            rubric_id=run_summary.rubric.id,
            min_score=82.0,
            reject_below_cutoff=False,
            delivery_mode="DRY_RUN",
            hr_confirmed=True,
            llm=OfflineCommunicatorAdapter(),
        )
        assert outreach.selected_applicant_ids == ["SYN-001", "SYN-002"]
        assert outreach.dispatch_summary.sent_count == 2

        logs = get_delivery_audit_logs(db, job_id=run_summary.job_id)
        assert len(logs) == 2
        assert {row["external_applicant_id"] for row in logs} == {"SYN-001", "SYN-002"}

        board = {r["external_applicant_id"]: r["hr_status"] for r in get_candidate_leaderboard(db, run_summary.job_id)}
        assert board["SYN-001"] == "ACCEPTED"
        assert board["SYN-002"] == "ACCEPTED"
        assert board["SYN-003"] == "ON_HOLD"
        assert board["SYN-005"] == "ON_HOLD"
    finally:
        db.close()


def test_simplified_app_startup_and_two_view_navigation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify simplified app opens cleanly on Auto-Screen & Email with 2 views and DRY_RUN default."""
    _configure_isolated_env(monkeypatch, tmp_path)

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert len(at.exception) == 0

    nav_radio = _find_widget_by_key(at.sidebar.radio, "active_section")
    assert tuple(nav_radio.options) == SIMPLE_NAV_SECTIONS
    assert nav_radio.value == NAV_AUTO_PIPELINE

    llm_radio = _find_widget_by_key(at.sidebar.radio, "llm_mode")
    assert llm_radio.value == LLM_MODE_OFFLINE

    sidebar_text = "\n".join(str(m.value) for m in at.sidebar.markdown)
    assert DRY_RUN_BADGE_TEXT in sidebar_text

    # Switch to Detailed Scorecards & Audit cleanly
    at = nav_radio.set_value(NAV_DETAILS_AUDIT).run()
    assert len(at.exception) == 0

    # Switch to Live OpenAI mode without triggering live network probe on rerun
    llm_radio = _find_widget_by_key(at.sidebar.radio, "llm_mode")
    at = llm_radio.set_value(LLM_MODE_OPENAI).run()
    assert len(at.exception) == 0
    _find_widget_by_key(at.sidebar.text_input, "openai_api_key_input")


def test_simplified_app_score_cutoff_one_click_automation_flow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """End-to-end UI flow: Load Resumes & JD -> Auto-Screen -> Pick Score Cutoff -> Send Emails to N People."""
    db_path, _ = _configure_isolated_env(monkeypatch, tmp_path)

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert len(at.exception) == 0

    # Step 1: One-click demo resumes + demo JD + Run Automated Screening
    at = _find_button(at, "Load Demo Resumes (6 Candidates)").click().run()
    assert len(at.exception) == 0

    at = _find_button(at, "Load Demo Python Backend JD").click().run()
    assert len(at.exception) == 0

    at = _find_button(at, "Run Automated Screening & Scoring").click().run()
    assert len(at.exception) == 0

    # Step 2: Default score cutoff 75 matches 3 candidates (SYN-001 98.5, SYN-002 85.83, SYN-003 81.17)
    metrics_75 = {m.label: m.value for m in at.metric}
    assert metrics_75["Total Screened"] == "6"
    assert metrics_75["Qualify (Score >= 75)"] == "3"
    assert metrics_75["Emails to Send"] == "3"

    # Raising score slider to 88 narrows selection to 1 candidate (SYN-001 only)
    score_slider = _find_widget_by_key(at.slider, "auto_min_score")
    at = score_slider.set_value(88).run()
    metrics_88 = {m.label: m.value for m in at.metric}
    assert metrics_88["Qualify (Score >= 88)"] == "1"
    assert metrics_88["Emails to Send"] == "1"

    # Set score slider to 82 -> 2 candidates qualify (SYN-001, SYN-002)
    score_slider = _find_widget_by_key(at.slider, "auto_min_score")
    at = score_slider.set_value(82).run()
    metrics_82 = {m.label: m.value for m in at.metric}
    assert metrics_82["Qualify (Score >= 82)"] == "2"
    assert metrics_82["Emails to Send"] == "2"

    # Step 3: Confirm and send DRY_RUN emails to the 2 qualifying candidates
    confirm_chk = _find_widget_by_key(at.checkbox, "auto_confirm_send")
    at = confirm_chk.check().run()
    send_btn = _find_button(at, "Send DRY_RUN Emails to 2 Candidate(s)")
    assert send_btn.disabled is False
    at = send_btn.click().run()
    assert len(at.exception) == 0
    assert any("sent: 2" in s.value.lower() for s in at.success)

    # Verify SQLite reflects exact 2 ACCEPTED/emailed candidates and 4 ON_HOLD candidates
    db = AutoHireDatabase(db_path)
    try:
        logs = get_delivery_audit_logs(db)
        assert len(logs) == 2
        assert {row["external_applicant_id"] for row in logs} == {"SYN-001", "SYN-002"}
        assert all(row["dispatch_status"] == "SIMULATED_SENT" for row in logs)

        board = {row["external_applicant_id"]: row["hr_status"] for row in get_candidate_leaderboard(db, 1)}
        assert board["SYN-001"] == "ACCEPTED"
        assert board["SYN-002"] == "ACCEPTED"
        assert board["SYN-003"] == "ON_HOLD"
        assert board["SYN-004"] == "ON_HOLD"
        assert board["SYN-005"] == "ON_HOLD"
        assert board["SYN-006"] == "ON_HOLD"
    finally:
        db.close()

    # Switching to Detailed Scorecards & Audit still renders all detailed tabs cleanly
    nav_radio = _find_widget_by_key(at.sidebar.radio, "active_section")
    at = nav_radio.set_value(NAV_DETAILS_AUDIT).run()
    assert len(at.exception) == 0


def test_simplified_app_clear_pool_and_rerun_new_jd(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify clicking Clear Pool removes prior resumes + FAISS index so a new candidate list & JD run cleanly."""
    db_path, faiss_dir = _configure_isolated_env(monkeypatch, tmp_path)

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert len(at.exception) == 0

    # Run #1: Load 6 demo resumes + Demo JD and run screening
    at = _find_button(at, "Load Demo Resumes (6 Candidates)").click().run()
    at = _find_button(at, "Load Demo Python Backend JD").click().run()
    at = _find_button(at, "Run Automated Screening & Scoring").click().run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert faiss_dir.exists()

    # Clear Pool -> removes candidates and FAISS index
    clear_btn = _find_button(at, "Clear Pool")
    assert clear_btn.disabled is False
    at = clear_btn.click().run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert not faiss_dir.exists()
    assert any("cleared 6 candidate" in s.value.lower() for s in at.success)

    # Run #2: Ingest a different candidate list + enter a different JD
    new_csv = (
        "Applicant ID,Name,Email,Role,Resume\n"
        "NEW-101,Neha Sharma,neha@example.com,Data Engineer,"
        "Neha Sharma - Data Engineer with 4 years Python SQL Airflow Spark PostgreSQL AWS ETL pipelines\n"
    ).encode("utf-8")
    db = AutoHireDatabase(db_path)
    try:
        assert len(db.list_applications()) == 0
        persist_applications(db, ingest_csv(new_csv, filename="new_batch.csv"))
        assert len(db.list_applications()) == 1
    finally:
        db.close()

    jd_area = _find_widget_by_key(at.text_area, "auto_jd_text")
    at = jd_area.set_value(
        "Data Engineer JD: Must have Python, SQL, Airflow, Spark, PostgreSQL, and 2+ years ETL experience."
    ).run()
    at = _find_button(at, "Run Automated Screening & Scoring").click().run()
    assert len(at.exception) == 0
    assert len(at.error) == 0

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total Screened"] == "1"
    sidebar_job = _find_widget_by_key(at.sidebar.selectbox, "sidebar_active_job")
    assert sidebar_job.value == 2
