"""Tests for standalone Gradio Hugging Face entrypoint (`hf_app.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest

import hf_app
from autohire.demo_assets import load_python_backend_jd


def test_hf_gradio_blocks_and_end_to_end_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify Gradio UI builds cleanly and runs load -> screen -> cutoff -> DRY_RUN dispatch."""
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "hf_gradio.db"))
    monkeypatch.setenv("AUTOHIRE_FAISS_PATH", str(tmp_path / "hf_vectorstore"))
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("EMAIL_MODE", "DRY_RUN")
    monkeypatch.setenv("SMTP_EMAIL", "")
    monkeypatch.setenv("SMTP_PASSWORD", "")

    demo = hf_app.create_demo()
    assert demo is not None

    msg, status = hf_app.action_load_demo_resumes()
    assert "6 demo resume" in msg
    assert "`6`" in status

    screen_out = hf_app.action_run_screening(
        jd_text=load_python_backend_jd(),
        llm_mode=hf_app.LLM_MODE_OFFLINE,
        openai_api_key="",
        openai_model="gpt-4o-mini",
        rag_mode="RAG Fusion",
        min_score=82,
        max_count=0,
        reject_below=False,
    )
    screen_msg, _, _, metrics_md, board_df, _, detail_md, _, _ = screen_out
    assert "Screened 6 candidate" in screen_msg
    assert "`2`" in metrics_md  # SYN-001 (98.5) and SYN-002 (85.83)
    assert len(board_df) == 6
    assert "SYN-001" in detail_md

    send_out = hf_app.action_send_emails(
        job_id_val=1,
        min_score=82,
        max_count=0,
        reject_below=False,
        delivery_choice="DRY_RUN (Simulated — Safe Default)",
        hr_confirmed=True,
        llm_mode=hf_app.LLM_MODE_OFFLINE,
        openai_api_key="",
        openai_model="gpt-4o-mini",
    )
    send_status, email_preview_md, _, _, audit_df, csv_path = send_out
    assert "Sent: `2`" in send_status
    assert "elena.vance.demo@example.com" in email_preview_md
    assert len(audit_df) == 2
    assert csv_path is not None and Path(csv_path).exists()

    cleared_msg, cleared_status = hf_app.action_clear_pool()
    assert "Cleared 6 candidate" in cleared_msg
    assert "`0`" in cleared_status
