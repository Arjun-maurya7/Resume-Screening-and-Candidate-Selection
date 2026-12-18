"""Shared Streamlit session state, caching, styling, and backend adapters for AutoHire AI."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import streamlit as st

from autohire.config import AppConfig, load_config
from autohire.db import AutoHireDatabase
from autohire.demo_assets import (
    OfflineMockCommunicatorLLM,
    OfflineMockFusionLLM,
    OfflineMockRubricLLM,
    make_offline_screener_for_rubric,
)
from autohire.rag import get_embedding_model, load_faiss_index
from autohire.schemas import EmailDraftSchema, JDRubric, JDRubricRecord
from autohire.services import (
    get_candidate_leaderboard,
    get_decision_history,
    get_delivery_audit_logs,
)

NAV_AUTO_PIPELINE = "Auto-Screen & Email"
NAV_DETAILS_AUDIT = "Detailed Scorecards & Audit"

SIMPLE_NAV_SECTIONS: tuple[str, ...] = (
    NAV_AUTO_PIPELINE,
    NAV_DETAILS_AUDIT,
)

NAV_OVERVIEW = "Dashboard & Overview"
NAV_INGESTION = "Application Ingestion"
NAV_SCREENING = "Job Description & Screening"
NAV_LEADERBOARD = "Candidate Leaderboard"
NAV_COMMUNICATION = "Communication Center & Audit"

NAV_SECTIONS: tuple[str, ...] = (
    NAV_OVERVIEW,
    NAV_INGESTION,
    NAV_SCREENING,
    NAV_LEADERBOARD,
    NAV_COMMUNICATION,
)

LLM_MODE_OFFLINE = "Offline Demo Mode (Mocked LLMs)"
LLM_MODE_OPENAI = "Live OpenAI API Mode"
LLM_MODES: tuple[str, ...] = (LLM_MODE_OFFLINE, LLM_MODE_OPENAI)
RAG_MODES: tuple[str, ...] = ("RAG Fusion", "Generic RAG")

DRY_RUN_BADGE_TEXT = "DRY_RUN ONLY (Simulated Dispatch — No Real Emails Sent)"

UI_CSS = """
<style>
  .block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.2rem;
    max-width: 1280px;
  }
  .hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 58%, #0f766e 100%);
    color: #f8fafc;
    padding: 1.35rem 1.7rem;
    border-radius: 14px;
    margin-bottom: 0.9rem;
    border: 1px solid rgba(255, 255, 255, 0.08);
  }
  .hero-banner h1 {
    margin: 0;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
  }
  .hero-banner p {
    margin: 0.35rem 0 0 0;
    color: #cbd5e1;
    font-size: 0.95rem;
  }
  .status-card {
    background: rgba(148, 163, 184, 0.09);
    border: 1px solid rgba(148, 163, 184, 0.24);
    border-radius: 10px;
    padding: 0.7rem 0.95rem;
    margin-bottom: 0.75rem;
  }
  .status-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748b;
    margin-bottom: 0.15rem;
    font-weight: 600;
  }
  .status-value {
    font-size: 1.02rem;
    font-weight: 700;
  }
  .badge-pill {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.02em;
  }
  .badge-approved {
    background: #dcfce7;
    color: #16a34a;
    border: 1px solid #86efac;
  }
  .badge-rejected {
    background: #fee2e2;
    color: #dc2626;
    border: 1px solid #fca5a5;
  }
  .badge-warning {
    background: #fef3c7;
    color: #d97706;
    border: 1px solid #fcd34d;
  }
  .badge-dryrun {
    background: #e0f2fe;
    color: #0284c7;
    border: 1px solid #7dd3fc;
  }
  .badge-neutral {
    background: #f1f5f9;
    color: #475569;
    border: 1px solid #cbd5e1;
  }
  .quote-callout {
    border-left: 3px solid #0f766e;
    background: rgba(15, 118, 110, 0.07);
    padding: 0.5rem 0.85rem;
    border-radius: 0 8px 8px 0;
    margin-bottom: 0.45rem;
    font-size: 0.9rem;
  }
</style>
"""


class OfflineCommunicatorAdapter:
    """Adapt OfflineMockCommunicatorLLM to `communicator._invoke_communicator_llm`."""

    def __init__(self) -> None:
        self._inner = OfflineMockCommunicatorLLM()

    def __call__(self, payload: Any) -> EmailDraftSchema:
        # `generate_candidate_email` tries `llm(messages)` first and falls back to `llm(context)` on TypeError.
        if isinstance(payload, Mapping):
            return self._inner(payload)
        raise TypeError("OfflineMockCommunicatorLLM expects a candidate context mapping.")


@st.cache_resource(show_spinner="Loading sentence-transformer embedding model...")
def get_cached_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Any:
    """Cache the local CPU HuggingFace embedding model across Streamlit reruns."""
    return get_embedding_model(model_name)


def load_runtime_config() -> AppConfig:
    """Load fresh configuration so environment variable overrides apply immediately."""
    return load_config()


def get_db(config: AppConfig) -> AutoHireDatabase:
    """Return an initialized AutoHireDatabase keyed by configured SQLite path."""
    db_key = str(config.sqlite_db_path)
    cached_key = st.session_state.get("_autohire_db_path")
    cached_db: AutoHireDatabase | None = st.session_state.get("_autohire_db_instance")

    path_missing_on_disk = db_key != ":memory:" and not Path(db_key).exists()
    if (
        cached_db is not None
        and isinstance(cached_db, AutoHireDatabase)
        and hasattr(cached_db, "clear_applications")
        and cached_key == db_key
        and not path_missing_on_disk
    ):
        return cached_db

    if cached_db is not None:
        cached_db.close()

    db = AutoHireDatabase(config.sqlite_db_path)
    st.session_state["_autohire_db_path"] = db_key
    st.session_state["_autohire_db_instance"] = db
    return db


def faiss_index_exists(config: AppConfig) -> bool:
    """Return True if persisted FAISS index artifacts exist at `AUTOHIRE_FAISS_PATH`."""
    index_dir = config.autohire_faiss_path
    return (index_dir / "index.faiss").exists() and (index_dir / "index.pkl").exists()


def set_cached_vectorstore(config: AppConfig, vectorstore: Any) -> None:
    """Store an active FAISS vectorstore in session state keyed by its directory path."""
    st.session_state["_autohire_faiss_path"] = str(config.autohire_faiss_path)
    st.session_state["_autohire_vectorstore"] = vectorstore


def get_vectorstore(config: AppConfig, *, force_reload: bool = False) -> Any | None:
    """Load or return the cached FAISS vectorstore for `config.autohire_faiss_path`."""
    if not faiss_index_exists(config):
        st.session_state.pop("_autohire_vectorstore", None)
        st.session_state.pop("_autohire_faiss_path", None)
        return None

    target_key = str(config.autohire_faiss_path)
    cached_key = st.session_state.get("_autohire_faiss_path")
    cached_vs = st.session_state.get("_autohire_vectorstore")

    if not force_reload and cached_vs is not None and cached_key == target_key:
        return cached_vs

    emb_model = get_cached_embedding_model(config.embedding_model)
    vectorstore = load_faiss_index(config.autohire_faiss_path, emb_model)
    set_cached_vectorstore(config, vectorstore)
    return vectorstore


def init_session_state(config: AppConfig, db: AutoHireDatabase) -> None:
    """Initialize default UI session keys and reconcile active job state with SQLite."""
    db_key = str(config.sqlite_db_path)
    if st.session_state.get("_init_db_path") != db_key:
        for transient_key in (
            "active_job_id",
            "active_rubric_id",
            "last_ingestion_report",
            "last_screening_summary",
            "last_draft_summary",
            "last_dispatch_summary",
            "last_auto_outreach",
            "_auto_warnings",
            "_editor_loaded_rubric_id",
            "_saved_jd_title_hint",
            "_saved_jd_raw_text",
            "_autohire_vectorstore",
            "_autohire_faiss_path",
        ):
            st.session_state.pop(transient_key, None)
        st.session_state["_init_db_path"] = db_key

    if "active_section" not in st.session_state:
        st.session_state["active_section"] = NAV_AUTO_PIPELINE

    if "_nav_target" in st.session_state:
        target = st.session_state.pop("_nav_target")
        if target in SIMPLE_NAV_SECTIONS:
            st.session_state["active_section"] = target
        elif target in (NAV_INGESTION, NAV_SCREENING):
            st.session_state["active_section"] = NAV_AUTO_PIPELINE
        elif target in (NAV_OVERVIEW, NAV_LEADERBOARD, NAV_COMMUNICATION):
            st.session_state["active_section"] = NAV_DETAILS_AUDIT

    if "llm_mode" not in st.session_state:
        default_mode = LLM_MODE_OPENAI if config.openai_api_key.strip() else LLM_MODE_OFFLINE
        st.session_state["llm_mode"] = default_mode

    if "_saved_openai_api_key" not in st.session_state:
        st.session_state["_saved_openai_api_key"] = config.openai_api_key.strip()
    if "_saved_openai_model" not in st.session_state:
        st.session_state["_saved_openai_model"] = config.openai_model.strip() or "gpt-4o-mini"
    if "_saved_rag_mode" not in st.session_state:
        st.session_state["_saved_rag_mode"] = (
            config.rag_mode_default if config.rag_mode_default in RAG_MODES else "RAG Fusion"
        )

    jobs = db.list_job_descriptions()
    job_ids = {int(j["id"]) for j in jobs}
    current_job_id = st.session_state.get("active_job_id")
    if current_job_id not in job_ids:
        st.session_state["active_job_id"] = int(jobs[0]["id"]) if jobs else None
        st.session_state["active_rubric_id"] = None


def request_navigation(section_name: str) -> None:
    """Schedule a safe section switch before the sidebar radio widget instantiates."""
    if section_name in SIMPLE_NAV_SECTIONS or section_name in NAV_SECTIONS:
        st.session_state["_nav_target"] = section_name


def is_offline_mode() -> bool:
    """Return True when Offline Demo Mode (Mocked LLMs) is active."""
    return st.session_state.get("llm_mode", LLM_MODE_OFFLINE) == LLM_MODE_OFFLINE


def get_effective_openai_creds() -> tuple[str, str]:
    """Return current OpenAI API key and model name from session state."""
    api_key = str(st.session_state.get("_saved_openai_api_key") or "").strip()
    model = str(st.session_state.get("_saved_openai_model") or "gpt-4o-mini").strip() or "gpt-4o-mini"
    return api_key, model


def validate_live_creds_or_error() -> tuple[str, str] | None:
    """Lazily check that Live OpenAI API Mode has a non-empty API key before an LLM call."""
    api_key, model = get_effective_openai_creds()
    if not api_key:
        st.error(
            "OpenAI API key is required in Live OpenAI API Mode. "
            "Enter your key in the sidebar or switch to Offline Demo Mode (Mocked LLMs)."
        )
        return None
    return api_key, model


def resolve_rubric_llm() -> tuple[Any | None, str | None, str]:
    """Return (llm_override, api_key, model_name) for Agent 1 JD Rubric extraction."""
    if is_offline_mode():
        return OfflineMockRubricLLM(), None, "offline-mock"
    creds = validate_live_creds_or_error()
    if creds is None:
        raise ValueError("Missing OpenAI API key")
    api_key, model_name = creds
    return None, api_key, model_name


def resolve_screening_llms(
    approved_rubric: JDRubric,
) -> tuple[Any | None, Any | None, str | None, str]:
    """Return (screener_llm, fusion_llm, api_key, model_name) for Agent 2 screening."""
    if is_offline_mode():
        return (
            make_offline_screener_for_rubric(approved_rubric),
            OfflineMockFusionLLM(),
            None,
            "offline-mock",
        )
    creds = validate_live_creds_or_error()
    if creds is None:
        raise ValueError("Missing OpenAI API key")
    api_key, model_name = creds
    return None, None, api_key, model_name


def resolve_communicator_llm() -> tuple[Any | None, str | None, str]:
    """Return (communicator_llm, api_key, model_name) for Agent 3 email drafting."""
    if is_offline_mode():
        return OfflineCommunicatorAdapter(), None, "offline-mock"
    creds = validate_live_creds_or_error()
    if creds is None:
        raise ValueError("Missing OpenAI API key")
    api_key, model_name = creds
    return None, api_key, model_name


def get_current_rubric_for_job(db: AutoHireDatabase, job_id: int | None) -> JDRubricRecord | None:
    """Resolve the active draft or approved rubric for `job_id` using existing DB methods."""
    if job_id is None:
        return None

    active_rubric_id = st.session_state.get("active_rubric_id")
    if active_rubric_id is not None:
        rubric = db.get_jd_rubric(int(active_rubric_id))
        if rubric is not None and rubric.job_id == job_id:
            return rubric

    approved = db.get_active_approved_rubric(job_id)
    if approved is not None:
        st.session_state["active_rubric_id"] = approved.id
        return approved
    return None


def render_badge(label: str, variant: str = "neutral") -> str:
    """Return an HTML pill badge string matching the DESIGN.md token palette."""
    css_class = {
        "approved": "badge-approved",
        "rejected": "badge-rejected",
        "warning": "badge-warning",
        "dryrun": "badge-dryrun",
        "neutral": "badge-neutral",
    }.get(variant, "badge-neutral")
    return f'<span class="badge-pill {css_class}">{label}</span>'


def status_badge_variant(status: str) -> str:
    """Map domain statuses to badge color variants."""
    norm = str(status or "").upper()
    if norm in {"ACCEPTED", "APPROVED", "SIMULATED_SENT", "SENT", "STRONG_FIT"}:
        return "approved"
    if norm in {"REJECTED", "FAILED", "SIMULATED_FAILED", "LOW_EVIDENCE_FIT"}:
        return "rejected"
    if norm in {"ON_HOLD", "DRAFT", "BLOCKED_DUPLICATE", "POTENTIAL_FIT", "MODERATE_FIT"}:
        return "warning"
    if norm in {"DRY_RUN"}:
        return "dryrun"
    return "neutral"


def build_job_options(jobs: list[dict[str, Any]]) -> tuple[list[int], dict[int, str]]:
    """Build ordered job IDs and display labels for job selector widgets."""
    job_ids = [int(j["id"]) for j in jobs]
    labels = {int(j["id"]): f"#{j['id']} — {j['title']}" for j in jobs}
    return job_ids, labels


def build_pipeline_snapshot(db: AutoHireDatabase, active_job_id: int | None) -> dict[str, Any]:
    """Compute overview KPIs exclusively from existing DB/service calls."""
    applications = db.list_applications()
    total_apps = len(applications)
    indexed_apps = sum(1 for row in applications if int(row.get("faiss_indexed") or 0) == 1)
    jobs = db.list_job_descriptions()

    current_rubric = get_current_rubric_for_job(db, active_job_id)
    approved_rubric = db.get_active_approved_rubric(active_job_id) if active_job_id is not None else None
    leaderboard = get_candidate_leaderboard(db, active_job_id) if active_job_id is not None else []

    accepted = sum(1 for row in leaderboard if row.get("hr_status") == "ACCEPTED")
    rejected = sum(1 for row in leaderboard if row.get("hr_status") == "REJECTED")
    on_hold = sum(1 for row in leaderboard if row.get("hr_status") == "ON_HOLD")
    pending = sum(1 for row in leaderboard if row.get("hr_status") == "PENDING_REVIEW")

    scores = [float(row["total_score"]) for row in leaderboard]
    avg_score = round(sum(scores) / len(scores), 2) if scores else 0.0

    decisions = get_decision_history(db)
    dispatch_logs = get_delivery_audit_logs(db)

    return {
        "applications": applications,
        "total_applications": total_apps,
        "indexed_applications": indexed_apps,
        "jobs": jobs,
        "current_rubric": current_rubric,
        "approved_rubric": approved_rubric,
        "leaderboard": leaderboard,
        "screened_count": len(leaderboard),
        "pending_count": pending,
        "accepted_count": accepted,
        "rejected_count": rejected,
        "on_hold_count": on_hold,
        "avg_score": avg_score,
        "decisions": decisions,
        "dispatch_logs": dispatch_logs,
    }
