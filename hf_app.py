"""Gradio entrypoint for TalentLens AI (AutoHire AI) on Hugging Face Spaces.

Reuses the existing `autohire` backend services without modifying or duplicating
the Streamlit dashboard (`app.py`).
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

try:
    import spaces  # type: ignore[import-not-found]
except ImportError:
    spaces = None

if spaces is not None:
    @spaces.GPU
    def _hf_zerogpu_noop() -> None:
        """Satisfy Hugging Face ZeroGPU startup validation without using global CUDA."""
        return None

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from autohire.config import AppConfig, load_config  # noqa: E402
from autohire.db import AutoHireDatabase  # noqa: E402
from autohire.demo_assets import (  # noqa: E402
    OfflineMockCommunicatorLLM,
    OfflineMockFusionLLM,
    OfflineMockRubricLLM,
    load_python_backend_jd,
    load_synthetic_csv_bytes,
    make_offline_screener_for_rubric,
)
from autohire.ingestion import (  # noqa: E402
    CsvParseError,
    CsvSchemaError,
    ingest_csv,
    ingest_pdfs,
    persist_applications,
)
from autohire.rag import get_embedding_model  # noqa: E402
from autohire.schemas import EmailDraftSchema, RAGMode, is_valid_email  # noqa: E402
from autohire.services import (  # noqa: E402
    automate_score_based_outreach,
    export_delivery_audit_csv,
    get_candidate_leaderboard,
    get_delivery_audit_logs,
    run_automated_screening_pipeline,
    select_candidates_by_score,
)

LLM_MODE_OFFLINE = "Offline Demo Mode (Mocked LLMs)"
LLM_MODE_OPENAI = "Live OpenAI API Mode"

_CUSTOM_CSS = """
.hero-box {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 58%, #0f766e 100%);
    color: #f8fafc;
    padding: 1.2rem 1.5rem;
    border-radius: 12px;
    margin-bottom: 0.75rem;
}
.hero-box h1 {
    margin: 0;
    font-size: 1.6rem;
    color: #f8fafc;
}
.hero-box p {
    margin: 0.35rem 0 0 0;
    color: #cbd5e1;
}
"""


class _GradioOfflineCommunicatorAdapter:
    """Adapt OfflineMockCommunicatorLLM to `communicator._invoke_communicator_llm`."""

    def __init__(self) -> None:
        self._inner = OfflineMockCommunicatorLLM()

    def __call__(self, payload: Any) -> EmailDraftSchema:
        if isinstance(payload, Mapping):
            return self._inner(payload)
        raise TypeError("OfflineMockCommunicatorLLM expects a candidate context mapping.")


@lru_cache(maxsize=2)
def _cached_embedding_model(model_name: str) -> Any:
    return get_embedding_model(model_name)


def _runtime_config() -> AppConfig:
    return load_config()


def _pool_status_markdown(config: AppConfig) -> str:
    db = AutoHireDatabase(config.sqlite_db_path)
    try:
        apps = db.list_applications()
        indexed = sum(1 for row in apps if int(row.get("faiss_indexed") or 0) == 1)
        jobs = db.list_job_descriptions()
        return (
            f"**Resumes in Pool:** `{len(apps)}` (`{indexed}` indexed) &nbsp;|&nbsp; "
            f"**Jobs Screened:** `{len(jobs)}` &nbsp;|&nbsp; "
            f"**Default Dispatch:** `DRY_RUN`"
        )
    finally:
        db.close()


def _job_choices(config: AppConfig) -> list[tuple[str, int]]:
    db = AutoHireDatabase(config.sqlite_db_path)
    try:
        jobs = db.list_job_descriptions()
        return [(f"#{j['id']} — {j['title']}", int(j["id"])) for j in jobs]
    finally:
        db.close()


def _parse_job_id(job_value: Any) -> int | None:
    if job_value is None or str(job_value).strip() == "":
        return None
    try:
        return int(job_value)
    except (TypeError, ValueError):
        return None


def _build_preview_and_audit(
    config: AppConfig,
    job_id: int | None,
    min_score: float,
    max_count: int,
    reject_below: bool,
) -> tuple[str, pd.DataFrame, list[tuple[str, int]], pd.DataFrame, str | None, str]:
    empty_board = pd.DataFrame(
        columns=["Rank", "ID", "Name", "Email", "Score", "Skills (50)", "Exp (25)", "Proj (15)", "Edu (10)", "Planned Action", "HR Status"]
    )
    empty_audit = pd.DataFrame(columns=["Time (UTC)", "ID", "Recipient", "Mode", "Status", "Notes"])
    if job_id is None:
        return (
            "Run **Automated Screening & Scoring** in Step 1 to see ranked candidates.",
            empty_board,
            [],
            empty_audit,
            None,
            "Select a candidate after screening to inspect verified resume quotes.",
        )

    db = AutoHireDatabase(config.sqlite_db_path)
    try:
        leaderboard = get_candidate_leaderboard(db, job_id)
        if not leaderboard:
            return (
                f"No screened candidates for job `#{job_id}` yet.",
                empty_board,
                [],
                empty_audit,
                None,
                "No candidate scorecards found for this job.",
            )

        selected_rows, remaining_rows = select_candidates_by_score(
            leaderboard,
            min_score=float(min_score),
            max_count=int(max_count) if int(max_count) > 0 else None,
        )
        valid_sel = [r for r in selected_rows if is_valid_email(r.get("email"))]
        valid_rej = [r for r in remaining_rows if reject_below and is_valid_email(r.get("email"))]
        total_emails = len(valid_sel) + len(valid_rej)
        avg_score = sum(float(r["total_score"]) for r in leaderboard) / len(leaderboard)

        selected_ids = {int(r["application_id"]) for r in selected_rows}
        preview_rows: list[dict[str, Any]] = []
        cand_choices: list[tuple[str, int]] = []
        for rank_idx, row in enumerate(leaderboard, start=1):
            app_id = int(row["application_id"])
            ext_id = str(row["external_applicant_id"])
            name = str(row.get("full_name") or "Candidate")
            has_mail = is_valid_email(row.get("email"))
            if app_id in selected_ids:
                action = "EMAIL (Selected / Accept)" if has_mail else "Selected (No Email)"
            elif reject_below:
                action = "EMAIL (Rejection Feedback)" if has_mail else "Below Cutoff (No Email)"
            else:
                action = "Skip (On Hold)"

            preview_rows.append(
                {
                    "Rank": rank_idx,
                    "ID": ext_id,
                    "Name": name,
                    "Email": str(row.get("email") or "Missing"),
                    "Score": round(float(row["total_score"]), 2),
                    "Skills (50)": round(float(row["skill_score"]), 1),
                    "Exp (25)": round(float(row["experience_score"]), 1),
                    "Proj (15)": round(float(row["project_score"]), 1),
                    "Edu (10)": round(float(row["education_score"]), 1),
                    "Planned Action": action,
                    "HR Status": str(row.get("hr_status") or "PENDING_REVIEW"),
                }
            )
            cand_choices.append((f"#{rank_idx} {ext_id} — {name} ({float(row['total_score']):.1f}/100)", app_id))

        metrics_md = (
            f"**Total Screened:** `{len(leaderboard)}` &nbsp;|&nbsp; "
            f"**Qualify (Score >= {int(min_score)}):** `{len(selected_rows)}` &nbsp;|&nbsp; "
            f"**Emails to Send:** `{total_emails}` &nbsp;|&nbsp; "
            f"**Average Score:** `{avg_score:.1f} / 100`"
        )

        logs = get_delivery_audit_logs(db, job_id=job_id)
        audit_df = (
            pd.DataFrame(
                [
                    {
                        "Time (UTC)": r["dispatched_at"],
                        "ID": r["external_applicant_id"],
                        "Recipient": r["recipient_email"],
                        "Mode": r["delivery_mode"],
                        "Status": r["dispatch_status"],
                        "Notes": r.get("smtp_response") or r.get("error_message") or "",
                    }
                    for r in logs
                ]
            )
            if logs
            else empty_audit
        )

        csv_path: str | None = None
        if logs:
            csv_bytes = export_delivery_audit_csv(db, job_id=job_id)
            out_path = Path(tempfile.gettempdir()) / f"talentlens_delivery_audit_job_{job_id}.csv"
            out_path.write_bytes(csv_bytes)
            csv_path = str(out_path)

        detail_md = _format_candidate_detail(leaderboard[0])
        return metrics_md, pd.DataFrame(preview_rows), cand_choices, audit_df, csv_path, detail_md
    finally:
        db.close()


def _format_candidate_detail(row: dict[str, Any]) -> str:
    matched_items = row.get("matched_skills") or []
    matched_labels: list[str] = []
    for item in matched_items:
        skill_name = getattr(item, "skill", None) or (item.get("skill") if isinstance(item, dict) else str(item))
        category = getattr(item, "category", None) or (item.get("category") if isinstance(item, dict) else "MUST_HAVE")
        matched_labels.append(f"{skill_name} ({category})")
    matched = ", ".join(matched_labels) if matched_labels else "None verified"

    missing = ", ".join(str(m) for m in (row.get("missing_skills") or [])) or "None"
    quotes = row.get("supporting_evidence") or []
    quote_lines = "\n".join(f"> \"{q}\"" for q in quotes) if quotes else "_No verbatim quotes extracted._"
    return (
        f"### {row.get('full_name') or row['external_applicant_id']} (`{row['external_applicant_id']}`)\n"
        f"**Total Score:** `{float(row['total_score']):.2f} / 100` "
        f"(Skills `{float(row['skill_score']):.1f}/50`, Exp `{float(row['experience_score']):.1f}/25`, "
        f"Projects `{float(row['project_score']):.1f}/15`, Education `{float(row['education_score']):.1f}/10`)  \n"
        f"**HR Status:** `{row.get('hr_status')}` &nbsp;|&nbsp; **AI Recommendation:** `{row.get('review_recommendation')}`\n\n"
        f"**Matched Skills:** {matched}\n\n"
        f"**Missing / Unverified Skills:** {missing}\n\n"
        f"**Supporting Resume Quotes:**\n{quote_lines}\n\n"
        f"**Experience:** {row.get('experience_assessment') or ''}  \n"
        f"**Projects:** {row.get('project_relevance') or ''}  \n"
        f"**Education:** {row.get('education_assessment') or ''}\n\n"
        f"**Explanation:** {row.get('evaluation_explanation') or ''}"
    )


def action_load_demo_resumes() -> tuple[str, str]:
    config = _runtime_config()
    db = AutoHireDatabase(config.sqlite_db_path)
    try:
        parsed = ingest_csv(load_synthetic_csv_bytes(), filename="synthetic_candidates.csv")
        persisted = persist_applications(db, parsed, job_id=None)
        msg = f"Loaded {persisted.ingested_count} demo resume(s) ({persisted.skipped_duplicates} already in database)."
    finally:
        db.close()
    return msg, _pool_status_markdown(config)


def action_load_fullstack_resumes() -> tuple[str, str, str]:
    config = _runtime_config()
    csv_path = _PROJECT_ROOT / "data" / "test_fullstack_candidates_22.csv"
    jd_path = _PROJECT_ROOT / "data" / "test_fullstack_jd.txt"
    if not csv_path.exists():
        return "Full-Stack test CSV not found.", _pool_status_markdown(config), ""
    db = AutoHireDatabase(config.sqlite_db_path)
    try:
        parsed = ingest_csv(csv_path.read_bytes(), filename=csv_path.name)
        persisted = persist_applications(db, parsed, job_id=None)
        msg = f"Loaded {persisted.ingested_count} Full-Stack candidate(s) ({persisted.skipped_duplicates} duplicate(s) skipped)."
    finally:
        db.close()
    jd_text = jd_path.read_text(encoding="utf-8") if jd_path.exists() else ""
    return msg, _pool_status_markdown(config), jd_text


def action_clear_pool() -> tuple[str, str]:
    config = _runtime_config()
    db = AutoHireDatabase(config.sqlite_db_path)
    try:
        deleted = db.clear_applications()
    finally:
        db.close()
    if config.autohire_faiss_path.exists():
        shutil.rmtree(config.autohire_faiss_path, ignore_errors=True)
    return (
        f"Cleared {deleted} candidate(s) and reset the FAISS index. Upload your new batch.",
        _pool_status_markdown(config),
    )


def action_ingest_files(files: list[Any] | None, applied_role: str) -> tuple[str, str]:
    config = _runtime_config()
    if not files:
        return "Please select at least one CSV or PDF file first.", _pool_status_markdown(config)

    role_hint = str(applied_role or "").strip() or None
    csv_items: list[tuple[str, bytes]] = []
    pdf_items: list[tuple[str, bytes]] = []
    for item in files:
        file_path = Path(item.name if hasattr(item, "name") else str(item))
        raw = file_path.read_bytes()
        if file_path.name.lower().endswith(".csv"):
            csv_items.append((file_path.name, raw))
        elif file_path.name.lower().endswith(".pdf"):
            pdf_items.append((file_path.name, raw))

    db = AutoHireDatabase(config.sqlite_db_path)
    total_new = 0
    total_dups = 0
    warnings: list[str] = []
    try:
        for fname, raw_bytes in csv_items:
            parsed = ingest_csv(raw_bytes, filename=fname, default_applied_role=role_hint)
            persisted = persist_applications(db, parsed, job_id=None)
            total_new += persisted.ingested_count
            total_dups += persisted.skipped_duplicates
            warnings.extend(persisted.warnings)
        if pdf_items:
            parsed_pdfs = ingest_pdfs(pdf_items, default_applied_role=role_hint)
            persisted_pdfs = persist_applications(db, parsed_pdfs, job_id=None)
            total_new += persisted_pdfs.ingested_count
            total_dups += persisted_pdfs.skipped_duplicates
            warnings.extend(persisted_pdfs.warnings)
        msg = f"Saved {total_new} new resume(s), skipped {total_dups} duplicate(s)."
        if warnings:
            msg += f" ({len(warnings)} warning(s): {warnings[0]})"
    except (CsvSchemaError, CsvParseError, ValueError) as exc:
        msg = f"Upload error: {exc}"
    finally:
        db.close()
    return msg, _pool_status_markdown(config)


def action_run_screening(
    jd_text: str,
    llm_mode: str,
    openai_api_key: str,
    openai_model: str,
    rag_mode: str,
    min_score: float,
    max_count: int,
    reject_below: bool,
) -> tuple[Any, ...]:
    config = _runtime_config()
    if len(str(jd_text or "").strip()) < 20:
        raise gr.Error("Please enter a Job Description (at least 20 characters).")

    is_offline = llm_mode == LLM_MODE_OFFLINE
    effective_key = str(openai_api_key or "").strip() or config.openai_api_key.strip()
    effective_model = str(openai_model or "").strip() or config.openai_model or "gpt-4o-mini"
    if not is_offline and not effective_key:
        raise gr.Error("OpenAI API key is required in Live OpenAI API Mode (or switch to Offline Demo Mode).")

    resolved_rag: RAGMode = "Generic RAG" if rag_mode == "Generic RAG" else "RAG Fusion"
    emb_model = _cached_embedding_model(config.embedding_model)

    db = AutoHireDatabase(config.sqlite_db_path)
    try:
        rubric_llm = OfflineMockRubricLLM() if is_offline else None
        fusion_llm = OfflineMockFusionLLM() if is_offline else None
        screener_factory = (lambda rubric: make_offline_screener_for_rubric(rubric)) if is_offline else None

        summary = run_automated_screening_pipeline(
            db,
            raw_jd_text=jd_text,
            rag_mode=resolved_rag,
            embedding_model=emb_model,
            embedding_model_name=config.embedding_model,
            persist_faiss_path=config.autohire_faiss_path,
            rubric_llm=rubric_llm,
            screener_llm_factory=screener_factory,
            fusion_llm=fusion_llm,
            api_key=None if is_offline else effective_key,
            model=effective_model,
        )
        new_job_id = int(summary.job_id)
        status_msg = (
            f"Screened {summary.screening.screened_count} candidate(s) for "
            f"**{summary.rubric.job_title}** (Job `#{new_job_id}`)."
        )
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    finally:
        db.close()

    job_choices = _job_choices(config)
    metrics_md, board_df, cand_choices, audit_df, csv_path, detail_md = _build_preview_and_audit(
        config, new_job_id, min_score, max_count, reject_below
    )
    cand_default = cand_choices[0][1] if cand_choices else None
    return (
        status_msg,
        _pool_status_markdown(config),
        gr.update(choices=job_choices, value=new_job_id),
        metrics_md,
        board_df,
        gr.update(choices=cand_choices, value=cand_default),
        detail_md,
        audit_df,
        csv_path,
    )


def action_refresh_job_or_cutoff(
    job_id_val: Any,
    min_score: float,
    max_count: int,
    reject_below: bool,
) -> tuple[Any, ...]:
    config = _runtime_config()
    job_id = _parse_job_id(job_id_val)
    metrics_md, board_df, cand_choices, audit_df, csv_path, detail_md = _build_preview_and_audit(
        config, job_id, min_score, max_count, reject_below
    )
    cand_default = cand_choices[0][1] if cand_choices else None
    return (
        metrics_md,
        board_df,
        gr.update(choices=cand_choices, value=cand_default),
        detail_md,
        audit_df,
        csv_path,
    )


def action_send_emails(
    job_id_val: Any,
    min_score: float,
    max_count: int,
    reject_below: bool,
    delivery_choice: str,
    hr_confirmed: bool,
    llm_mode: str,
    openai_api_key: str,
    openai_model: str,
) -> tuple[Any, ...]:
    config = _runtime_config()
    job_id = _parse_job_id(job_id_val)
    if job_id is None:
        raise gr.Error("Screen candidates for a job description first.")
    if not hr_confirmed:
        raise gr.Error("Please check the HR confirmation box before sending.")

    chosen_mode = "SMTP" if str(delivery_choice).startswith("SMTP") else "DRY_RUN"
    if chosen_mode == "SMTP" and not config.smtp_configured:
        raise gr.Error("Gmail SMTP credentials are not configured in Space/environment secrets. Use DRY_RUN mode.")

    is_offline = llm_mode == LLM_MODE_OFFLINE
    effective_key = str(openai_api_key or "").strip() or config.openai_api_key.strip()
    effective_model = str(openai_model or "").strip() or config.openai_model or "gpt-4o-mini"
    if not is_offline and not effective_key:
        raise gr.Error("OpenAI API key is required in Live OpenAI API Mode (or switch to Offline Demo Mode).")

    db = AutoHireDatabase(config.sqlite_db_path)
    try:
        approved_rubric = db.get_active_approved_rubric(job_id)
        outreach = automate_score_based_outreach(
            db,
            job_id=job_id,
            rubric_id=approved_rubric.id if approved_rubric else None,
            min_score=float(min_score),
            max_count=int(max_count) if int(max_count) > 0 else None,
            reject_below_cutoff=bool(reject_below),
            delivery_mode=chosen_mode,  # type: ignore[arg-type]
            hr_confirmed=True,
            decided_by="hr_recruiter",
            config=config,
            llm=_GradioOfflineCommunicatorAdapter() if is_offline else None,
            api_key=None if is_offline else effective_key,
            model=effective_model,
        )
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    finally:
        db.close()

    draft_blocks = []
    for draft in outreach.approved_drafts:
        draft_blocks.append(
            f"**To:** `{draft.recipient_email}` ({draft.email_type} — `{draft.approval_status}`)  \n"
            f"**Subject:** {draft.subject}\n\n"
            f"```text\n{draft.body_text}\n```"
        )
    email_preview_md = "\n\n---\n\n".join(draft_blocks) if draft_blocks else "No new emails generated."
    send_status = (
        f"Done ({chosen_mode})! Sent: `{outreach.dispatch_summary.sent_count}`, "
        f"Blocked Duplicates: `{outreach.dispatch_summary.blocked_duplicate_count}`, "
        f"Failed: `{outreach.dispatch_summary.failed_count}`."
    )

    metrics_md, board_df, cand_choices, audit_df, csv_path, detail_md = _build_preview_and_audit(
        config, job_id, min_score, max_count, reject_below
    )
    return send_status, email_preview_md, metrics_md, board_df, audit_df, csv_path


def action_inspect_candidate(job_id_val: Any, application_id_val: Any) -> str:
    config = _runtime_config()
    job_id = _parse_job_id(job_id_val)
    app_id = _parse_job_id(application_id_val)
    if job_id is None or app_id is None:
        return "Select a screened job and candidate to inspect detailed evidence."
    db = AutoHireDatabase(config.sqlite_db_path)
    try:
        for row in get_candidate_leaderboard(db, job_id):
            if int(row["application_id"]) == app_id:
                return _format_candidate_detail(row)
        return "Candidate scorecard not found."
    finally:
        db.close()


def create_demo() -> gr.Blocks:
    """Build and return the Gradio Blocks application."""
    config = _runtime_config()
    initial_choices = _job_choices(config)
    initial_job = initial_choices[0][1] if initial_choices else None
    default_llm = LLM_MODE_OPENAI if config.openai_api_key.strip() else LLM_MODE_OFFLINE

    with gr.Blocks(title="TalentLens AI — Automated Resume Screening") as demo:
        gr.HTML(
            """
            <div class="hero-box">
              <h1>🎯 TalentLens AI — Automated Resume Screening</h1>
              <p>Upload resumes &amp; job description → Screen with RAG Fusion → Pick score cutoff → Email qualifying candidates</p>
            </div>
            """
        )

        pool_status = gr.Markdown(_pool_status_markdown(config))

        with gr.Accordion("AI & Retrieval Settings", open=False):
            with gr.Row():
                llm_mode = gr.Radio(
                    choices=[LLM_MODE_OFFLINE, LLM_MODE_OPENAI],
                    value=default_llm,
                    label="LLM Mode",
                )
                rag_mode = gr.Dropdown(
                    choices=["RAG Fusion", "Generic RAG"],
                    value=config.rag_mode_default,
                    label="Retrieval Mode",
                )
                openai_key = gr.Textbox(
                    label="OpenAI API Key (optional if set in Space Secrets)",
                    type="password",
                    placeholder="sk-...",
                )
                openai_model = gr.Textbox(
                    label="OpenAI Model",
                    value=config.openai_model or "gpt-4o-mini",
                )

        with gr.Tabs():
            with gr.Tab("Auto-Screen & Score-Based Email"):
                gr.Markdown("### 1. Upload Resumes & Job Description")
                with gr.Row():
                    with gr.Column():
                        with gr.Row():
                            btn_demo_resumes = gr.Button("Load Demo Resumes (6 Candidates)")
                            btn_fullstack_resumes = gr.Button("Load 22 Full-Stack Resumes + JD")
                            btn_clear_pool = gr.Button("Clear Pool", variant="stop")
                        upload_files = gr.File(
                            label="Upload CSV (Google Form / ID+Resume) or PDF Resumes",
                            file_count="multiple",
                            file_types=[".csv", ".pdf"],
                            type="filepath",
                        )
                        default_role = gr.Textbox(label="Applied Role (optional for PDFs)", placeholder="e.g., Full-Stack Engineer")
                        btn_save_files = gr.Button("Save Uploaded Resumes")
                        ingest_status = gr.Markdown("")

                    with gr.Column():
                        btn_demo_jd = gr.Button("Load Demo Python Backend JD")
                        jd_textbox = gr.Textbox(
                            label="Job Description",
                            lines=11,
                            placeholder="Paste job requirements here (skills, years of experience, qualifications)...",
                        )

                btn_run_screen = gr.Button("Run Automated Screening & Scoring", variant="primary")
                screen_status = gr.Markdown("")

                gr.Markdown("### 2. Select Score Cutoff — Choose Who Receives Emails")
                with gr.Row():
                    active_job_dd = gr.Dropdown(
                        choices=initial_choices,
                        value=initial_job,
                        label="Active Screened Job",
                    )
                    min_score_slider = gr.Slider(
                        minimum=0,
                        maximum=100,
                        value=75,
                        step=1,
                        label="Minimum Score to Shortlist & Email",
                    )
                    max_count_num = gr.Number(
                        value=0,
                        precision=0,
                        minimum=0,
                        label="Max People (0 = All qualifying)",
                    )
                    reject_below_chk = gr.Checkbox(
                        value=False,
                        label="Also send rejection feedback below cutoff",
                    )

                metrics_md = gr.Markdown("")
                leaderboard_df = gr.Dataframe(interactive=False, wrap=True, label="Candidate Preview")

                gr.Markdown("### 3. Send Emails to Qualifying Candidates")
                with gr.Row():
                    delivery_mode = gr.Radio(
                        choices=["DRY_RUN (Simulated — Safe Default)", "SMTP (Live Gmail Delivery)"],
                        value="DRY_RUN (Simulated — Safe Default)",
                        label="Delivery Mode",
                    )
                    hr_confirm_chk = gr.Checkbox(
                        value=False,
                        label="I confirm generating and dispatching emails to the qualifying candidates above.",
                    )
                btn_send_emails = gr.Button("Send Emails to Qualifying Candidates", variant="primary")
                send_status = gr.Markdown("")
                with gr.Accordion("Generated Email Drafts Preview", open=False):
                    email_preview_md = gr.Markdown("Emails generated in Step 3 will appear here.")

            with gr.Tab("Candidate Scorecards & Delivery Audit"):
                candidate_dd = gr.Dropdown(choices=[], label="Inspect Screened Candidate")
                candidate_detail_md = gr.Markdown("Screen candidates first to inspect quotes and rubric breakdown.")
                gr.Markdown("### Delivery Audit Log")
                audit_df = gr.Dataframe(interactive=False, wrap=True, label="Dispatch History")
                audit_download = gr.DownloadButton(label="Download Delivery Audit CSV")

        # Event wiring
        btn_demo_resumes.click(
            action_load_demo_resumes,
            outputs=[ingest_status, pool_status],
        )
        btn_fullstack_resumes.click(
            action_load_fullstack_resumes,
            outputs=[ingest_status, pool_status, jd_textbox],
        )
        btn_clear_pool.click(
            action_clear_pool,
            outputs=[ingest_status, pool_status],
        )
        btn_save_files.click(
            action_ingest_files,
            inputs=[upload_files, default_role],
            outputs=[ingest_status, pool_status],
        )
        btn_demo_jd.click(lambda: load_python_backend_jd(), outputs=[jd_textbox])

        btn_run_screen.click(
            action_run_screening,
            inputs=[
                jd_textbox,
                llm_mode,
                openai_key,
                openai_model,
                rag_mode,
                min_score_slider,
                max_count_num,
                reject_below_chk,
            ],
            outputs=[
                screen_status,
                pool_status,
                active_job_dd,
                metrics_md,
                leaderboard_df,
                candidate_dd,
                candidate_detail_md,
                audit_df,
                audit_download,
            ],
        )

        for trigger in (active_job_dd.change, min_score_slider.change, max_count_num.change, reject_below_chk.change):
            trigger(
                action_refresh_job_or_cutoff,
                inputs=[active_job_dd, min_score_slider, max_count_num, reject_below_chk],
                outputs=[metrics_md, leaderboard_df, candidate_dd, candidate_detail_md, audit_df, audit_download],
            )

        btn_send_emails.click(
            action_send_emails,
            inputs=[
                active_job_dd,
                min_score_slider,
                max_count_num,
                reject_below_chk,
                delivery_mode,
                hr_confirm_chk,
                llm_mode,
                openai_key,
                openai_model,
            ],
            outputs=[send_status, email_preview_md, metrics_md, leaderboard_df, audit_df, audit_download],
        )

        candidate_dd.change(
            action_inspect_candidate,
            inputs=[active_job_dd, candidate_dd],
            outputs=[candidate_detail_md],
        )

    return demo


demo = create_demo()

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(), css=_CUSTOM_CSS)
