"""Pydantic v2 domain schemas and shared constants for AutoHire AI."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SourceType = Literal["CSV", "PDF_BULK", "GOOGLE_SHEETS"]
RAGMode = Literal["Generic RAG", "RAG Fusion"]
RubricApprovalStatus = Literal["DRAFT", "APPROVED", "SUPERSEDED"]
CandidateStatus = Literal["PENDING_REVIEW", "ACCEPTED", "REJECTED", "ON_HOLD"]
HRDecisionStatus = Literal["ACCEPTED", "REJECTED", "ON_HOLD"]
ExperienceRating = Literal["NONE", "LOW", "MODERATE", "HIGH", "EXCEEDS"]
ProjectRating = Literal["NONE", "LOW", "MODERATE", "HIGH"]
EducationRating = Literal["UNVERIFIED", "PARTIAL", "MEETS", "EXCEEDS"]
ReviewRecommendation = Literal["STRONG_FIT", "MODERATE_FIT", "POTENTIAL_FIT", "LOW_EVIDENCE_FIT"]
EmailType = Literal["OFFER_NEXT_STEPS", "REJECTION_FEEDBACK"]
DraftApprovalStatus = Literal["DRAFT", "APPROVED", "DISCARDED", "SUPERSEDED"]
DeliveryMode = Literal["DRY_RUN", "SMTP"]
DispatchStatus = Literal["SIMULATED_SENT", "SIMULATED_FAILED", "SENT", "FAILED", "BLOCKED_DUPLICATE"]
WorkflowStatus = Literal["IN_PROGRESS", "AWAITING_HUMAN", "COMPLETED", "FAILED"]

_EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted in ISO-8601 without microseconds."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def compute_sha256(text: str) -> str:
    """Compute SHA-256 hex digest of normalized resume text."""
    normalized = " ".join(text.split()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def is_valid_email(email: str | None) -> bool:
    """Validate basic email syntax without raising exceptions."""
    if not email:
        return False
    return bool(_EMAIL_REGEX.match(email.strip()))


def _clean_string_list(items: list[str]) -> list[str]:
    """Strip whitespace, remove empties, and deduplicate case-insensitively."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in items:
        item = str(raw).strip()
        if not item:
            continue
        key = item.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(item)
    return cleaned


class ApplicantRecord(BaseModel):
    """Normalized application record produced by Stage 1 ingestion."""

    external_applicant_id: str = Field(..., min_length=1)
    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    applied_role: str | None = None
    source_type: SourceType = "CSV"
    source_ref: str | None = None
    resume_text: str = Field(..., min_length=1)
    resume_sha256: str = ""
    resume_metadata: dict[str, Any] = Field(default_factory=dict)
    candidate_id: int | None = None
    application_id: int | None = None

    @field_validator("external_applicant_id", "resume_text")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank")
        return stripped

    @field_validator("full_name", "phone", "applied_role", "source_ref")
    @classmethod
    def _strip_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("email")
    @classmethod
    def _normalize_email(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip().lower()
        return stripped or None

    @model_validator(mode="after")
    def _populate_sha256(self) -> ApplicantRecord:
        if not self.resume_sha256:
            self.resume_sha256 = compute_sha256(self.resume_text)
        return self

    @property
    def has_valid_email(self) -> bool:
        return is_valid_email(self.email)


class IngestionReport(BaseModel):
    """Summary returned after CSV, bulk PDF, or Google Sheets ingestion."""

    total_rows: int = Field(ge=0)
    ingested_count: int = Field(ge=0)
    skipped_duplicates: int = Field(default=0, ge=0)
    missing_email_count: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)
    records: list[ApplicantRecord] = Field(default_factory=list)


class JDRubric(BaseModel):
    """Structured job description evaluation rubric extracted by Agent 1."""

    job_title: str = Field(..., min_length=1)
    must_have_skills: list[str] = Field(..., min_length=1)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    min_years_experience: float = Field(default=0.0, ge=0.0)
    required_qualifications: list[str] = Field(default_factory=list)
    evaluation_criteria: list[str] = Field(default_factory=list)

    @field_validator("job_title")
    @classmethod
    def _strip_title(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("job_title cannot be blank")
        return stripped

    @field_validator("must_have_skills")
    @classmethod
    def _validate_must_have(cls, value: list[str]) -> list[str]:
        cleaned = _clean_string_list(value)
        if not cleaned:
            raise ValueError("must_have_skills must contain at least one skill")
        return cleaned

    @field_validator("nice_to_have_skills", "required_qualifications", "evaluation_criteria")
    @classmethod
    def _clean_optional_lists(cls, value: list[str]) -> list[str]:
        return _clean_string_list(value)

    @model_validator(mode="after")
    def _dedup_nice_against_must(self) -> JDRubric:
        must_lower = {skill.lower() for skill in self.must_have_skills}
        self.nice_to_have_skills = [
            skill for skill in self.nice_to_have_skills if skill.lower() not in must_lower
        ]
        return self


class JDRubricRecord(JDRubric):
    """Persisted rubric record linked to a job description."""

    id: int
    job_id: int
    version: int = Field(default=1, ge=1)
    approval_status: RubricApprovalStatus = "DRAFT"
    approved_by: str | None = None
    approved_at: str | None = None
    created_at: str


class SkillEvidence(BaseModel):
    """Skill match claim paired with a verbatim resume excerpt."""

    skill: str = Field(..., min_length=1)
    category: Literal["MUST_HAVE", "NICE_TO_HAVE"] = "MUST_HAVE"
    verbatim_quote: str = ""


class CandidateEvidenceAssessment(BaseModel):
    """Structured evidence assessment returned by Agent 2 (no numeric scores)."""

    model_config = ConfigDict(extra="forbid")

    applicant_id: str = Field(..., min_length=1)
    matched_skills: list[SkillEvidence] = Field(default_factory=list)
    unverified_or_missing_skills: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    estimated_relevant_years: float | None = Field(default=None, ge=0.0)
    experience_rating: ExperienceRating = "NONE"
    experience_assessment: str = Field(..., min_length=1)
    project_rating: ProjectRating = "NONE"
    project_evidence_quote: str = ""
    project_relevance: str = Field(..., min_length=1)
    education_rating: EducationRating = "UNVERIFIED"
    education_assessment: str = Field(..., min_length=1)
    evaluation_explanation: str = Field(..., min_length=1)
    review_recommendation: ReviewRecommendation


class CandidateScorecard(BaseModel):
    """Final persisted candidate scorecard with deterministic Python 50/25/15/10 scores."""

    application_id: int
    external_applicant_id: str
    job_id: int
    rubric_id: int
    rag_mode: RAGMode
    retrieval_rrf_score: float | None = None
    total_score: float = Field(..., ge=0.0, le=100.0)
    skill_score: float = Field(..., ge=0.0, le=50.0)
    experience_score: float = Field(..., ge=0.0, le=25.0)
    project_score: float = Field(..., ge=0.0, le=15.0)
    education_score: float = Field(..., ge=0.0, le=10.0)
    matched_skills: list[SkillEvidence] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    experience_assessment: str
    project_relevance: str
    education_assessment: str
    evaluation_explanation: str
    review_recommendation: ReviewRecommendation
    llm_model: str
    screened_at: str | None = None


class CandidateDecisionInput(BaseModel):
    """Human-in-the-loop hiring decision payload."""

    application_id: int
    job_id: int
    decision_status: HRDecisionStatus
    decision_reason: str | None = None
    decided_by: str = Field(default="hr_recruiter", min_length=1)


class CandidateDecisionRecord(CandidateDecisionInput):
    """Persisted auditable HR decision row."""

    id: int
    previous_status: CandidateStatus = "PENDING_REVIEW"
    is_active: bool = True
    decided_at: str


class EmailDraftSchema(BaseModel):
    """Structured draft output generated by Agent 3 (Personalized Communication Agent)."""

    email_type: EmailType
    subject: str = Field(..., min_length=1)
    body_text: str = Field(..., min_length=1)


class EmailDraftRecord(EmailDraftSchema):
    """Persisted email draft with HR edit and approval tracking."""

    id: int
    application_id: int
    job_id: int
    decision_id: int
    recipient_email: str
    is_edited: bool = False
    approval_status: DraftApprovalStatus = "DRAFT"
    approved_by: str | None = None
    approved_at: str | None = None
    created_at: str
    updated_at: str


class DispatchResult(BaseModel):
    """Audit record for a single simulated or live SMTP dispatch attempt."""

    draft_id: int
    application_id: int
    job_id: int
    recipient_email: str
    email_type: EmailType
    delivery_mode: DeliveryMode
    dispatch_status: DispatchStatus
    smtp_response: str | None = None
    error_message: str | None = None
    dispatched_by: str = "hr_recruiter"
    dispatched_at: str = Field(default_factory=utc_now_iso)


class RetrievedChunk(BaseModel):
    """Single retrieved resume chunk with FAISS cosine distance and similarity."""

    chunk_text: str
    distance_score: float
    similarity_score: float
    subquery: str = ""


class CandidateEvidenceBundle(BaseModel):
    """Aggregated Small-to-Big resume and top retrieved chunks for one applicant."""

    external_applicant_id: str
    application_id: int | None = None
    full_name: str | None = None
    email: str | None = None
    applied_role: str | None = None
    full_resume_text: str
    rrf_score: float = Field(default=0.0, ge=0.0)
    best_distance_score: float | None = None
    rank: int = Field(..., ge=1)
    matched_chunks: list[RetrievedChunk] = Field(default_factory=list)


class RetrievalBatchResult(BaseModel):
    """Pool-wide RAG / RAG Fusion retrieval output across all target applicants."""

    rag_mode: RAGMode
    queries_used: list[str] = Field(default_factory=list)
    total_pool_size: int = Field(ge=0)
    candidates: list[CandidateEvidenceBundle] = Field(default_factory=list)
