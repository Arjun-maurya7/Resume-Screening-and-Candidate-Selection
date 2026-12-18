"""Typed logical service layer for AutoHire AI."""

from autohire.services.audit_service import export_delivery_audit_csv, get_delivery_audit_logs
from autohire.services.automation_service import (
    AutoScreenRunSummary,
    ScoreBasedOutreachSummary,
    automate_score_based_outreach,
    run_automated_screening_pipeline,
    select_candidates_by_score,
)
from autohire.services.communication_service import (
    DraftGenerationSummary,
    approve_email_draft,
    discard_email_draft,
    edit_email_draft,
    generate_drafts_for_decided_candidates,
    list_job_email_drafts,
)
from autohire.services.decision_service import (
    VALID_HR_DECISIONS,
    get_active_candidate_decision,
    get_candidate_leaderboard,
    get_decision_history,
    record_candidate_decision,
)
from autohire.services.rubric_service import (
    RubricNotApprovedError,
    approve_jd_rubric,
    create_and_extract_rubric,
    require_approved_rubric,
)
from autohire.services.screening_service import ScreeningBatchSummary, run_candidate_screening

__all__ = [
    "AutoScreenRunSummary",
    "DraftGenerationSummary",
    "RubricNotApprovedError",
    "ScoreBasedOutreachSummary",
    "ScreeningBatchSummary",
    "VALID_HR_DECISIONS",
    "approve_email_draft",
    "approve_jd_rubric",
    "automate_score_based_outreach",
    "create_and_extract_rubric",
    "discard_email_draft",
    "edit_email_draft",
    "export_delivery_audit_csv",
    "generate_drafts_for_decided_candidates",
    "get_active_candidate_decision",
    "get_candidate_leaderboard",
    "get_decision_history",
    "get_delivery_audit_logs",
    "list_job_email_drafts",
    "record_candidate_decision",
    "require_approved_rubric",
    "run_automated_screening_pipeline",
    "run_candidate_screening",
    "select_candidates_by_score",
]
