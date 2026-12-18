"""Deterministic Python candidate scoring engine (50% skills, 25% exp, 15% projects, 10% edu)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from autohire.schemas import (
    CandidateEvidenceAssessment,
    CandidateScorecard,
    EducationRating,
    ExperienceRating,
    JDRubric,
    ProjectRating,
    RAGMode,
    SkillEvidence,
    utc_now_iso,
)

SKILL_MAX_POINTS = 50.0
EXPERIENCE_MAX_POINTS = 25.0
PROJECT_MAX_POINTS = 15.0
EDUCATION_MAX_POINTS = 10.0

_EXPERIENCE_TIER_POINTS: dict[ExperienceRating, float] = {
    "NONE": 0.0,
    "LOW": 3.0,
    "MODERATE": 6.0,
    "HIGH": 9.0,
    "EXCEEDS": 10.0,
}

_EXPERIENCE_FALLBACK_RATIOS: dict[ExperienceRating, float] = {
    "NONE": 0.0,
    "LOW": 0.4,
    "MODERATE": 0.7,
    "HIGH": 0.9,
    "EXCEEDS": 1.0,
}

_PROJECT_TIER_POINTS: dict[ProjectRating, float] = {
    "NONE": 0.0,
    "LOW": 5.0,
    "MODERATE": 10.0,
    "HIGH": 15.0,
}

_EDUCATION_TIER_POINTS: dict[EducationRating, float] = {
    "UNVERIFIED": 0.0,
    "PARTIAL": 5.0,
    "MEETS": 8.5,
    "EXCEEDS": 10.0,
}


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split()).strip().lower()


def verify_quote_in_resume(quote: str | None, resume_text: str) -> bool:
    """Verify that a verbatim quote exists inside the candidate's full resume text."""
    if not quote or not resume_text:
        return False
    norm_quote = _normalize_whitespace(quote)
    if len(norm_quote) < 4:
        return False
    return norm_quote in _normalize_whitespace(resume_text)


class ScoringResult(BaseModel):
    """Deterministic scorecard paired with per-criterion explanations and verified skill sets."""

    scorecard: CandidateScorecard
    criterion_explanations: dict[str, str] = Field(default_factory=dict)
    verified_must_have: list[str] = Field(default_factory=list)
    verified_nice_to_have: list[str] = Field(default_factory=list)
    unverified_skills: list[str] = Field(default_factory=list)


def calculate_candidate_score(
    rubric: JDRubric,
    assessment: CandidateEvidenceAssessment,
    resume_text: str,
    *,
    application_id: int,
    job_id: int,
    rubric_id: int,
    rag_mode: RAGMode,
    llm_model: str,
    external_applicant_id: str | None = None,
    retrieval_rrf_score: float | None = None,
) -> ScoringResult:
    """Compute a deterministic 0-100 CandidateScorecard strictly in Python from verified evidence."""
    must_lookup = {skill.lower(): skill for skill in rubric.must_have_skills}
    nice_lookup = {skill.lower(): skill for skill in rubric.nice_to_have_skills}

    verified_must_map: dict[str, SkillEvidence] = {}
    verified_nice_map: dict[str, SkillEvidence] = {}

    for item in assessment.matched_skills:
        skill_key = item.skill.strip().lower()
        if not skill_key or not verify_quote_in_resume(item.verbatim_quote, resume_text):
            continue
        if skill_key in must_lookup and skill_key not in verified_must_map:
            canonical = must_lookup[skill_key]
            verified_must_map[skill_key] = SkillEvidence(
                skill=canonical,
                category="MUST_HAVE",
                verbatim_quote=item.verbatim_quote.strip(),
            )
        elif skill_key in nice_lookup and skill_key not in verified_nice_map:
            canonical = nice_lookup[skill_key]
            verified_nice_map[skill_key] = SkillEvidence(
                skill=canonical,
                category="NICE_TO_HAVE",
                verbatim_quote=item.verbatim_quote.strip(),
            )

    verified_must_list = [must_lookup[s.lower()] for s in rubric.must_have_skills if s.lower() in verified_must_map]
    verified_nice_list = [nice_lookup[s.lower()] for s in rubric.nice_to_have_skills if s.lower() in verified_nice_map]

    unverified_must = [s for s in rubric.must_have_skills if s.lower() not in verified_must_map]
    unverified_nice = [s for s in rubric.nice_to_have_skills if s.lower() not in verified_nice_map]
    unverified_raw = unverified_must + unverified_nice
    missing_labels = [f"{skill} (Unverified in Resume)" for skill in unverified_raw]

    # 1. Technical Skills (50% max)
    must_total = len(rubric.must_have_skills)
    nice_total = len(rubric.nice_to_have_skills)
    if nice_total > 0:
        must_weight = 40.0
        nice_weight = 10.0
        skill_score = (
            must_weight * (len(verified_must_list) / must_total)
            + nice_weight * (len(verified_nice_list) / nice_total)
        )
    else:
        skill_score = SKILL_MAX_POINTS * (len(verified_must_list) / must_total)
    skill_score = round(min(SKILL_MAX_POINTS, max(0.0, skill_score)), 2)

    skill_explanation = (
        f"Verified {len(verified_must_list)}/{must_total} must-have skills and "
        f"{len(verified_nice_list)}/{nice_total} nice-to-have skills from resume quotes."
    )

    # 2. Relevant Experience (25% max)
    if assessment.experience_rating == "NONE":
        experience_score = 0.0
        exp_note = "No relevant experience verified in resume."
    else:
        tier_pts = _EXPERIENCE_TIER_POINTS[assessment.experience_rating]
        if rubric.min_years_experience <= 0.0:
            years_pts = 15.0
            exp_note = f"No minimum years mandated; rating={assessment.experience_rating}."
        elif assessment.estimated_relevant_years is not None:
            ratio = min(1.0, max(0.0, assessment.estimated_relevant_years / rubric.min_years_experience))
            years_pts = 15.0 * ratio
            exp_note = (
                f"Estimated {assessment.estimated_relevant_years:.1f} yrs vs "
                f"{rubric.min_years_experience:.1f} yrs required; rating={assessment.experience_rating}."
            )
        else:
            # Duration omitted in resume: use conservative tier ratio rather than penalizing to zero.
            years_pts = 15.0 * _EXPERIENCE_FALLBACK_RATIOS[assessment.experience_rating]
            exp_note = (
                f"Years not explicitly quantified in resume; weighted via rating={assessment.experience_rating}."
            )
        experience_score = round(min(EXPERIENCE_MAX_POINTS, max(0.0, tier_pts + years_pts)), 2)

    # 3. Project Relevance (15% max)
    project_quote_ok = verify_quote_in_resume(assessment.project_evidence_quote, resume_text)
    if assessment.project_rating == "NONE" or not project_quote_ok:
        project_score = 0.0
        project_note = (
            "No verified project evidence quote found in resume."
            if assessment.project_rating != "NONE" and not project_quote_ok
            else "No relevant project evidence reported."
        )
    else:
        project_score = round(_PROJECT_TIER_POINTS[assessment.project_rating], 2)
        project_note = f"Project relevance rated {assessment.project_rating} with verified quote."

    # 4. Education & Qualifications (10% max)
    if not rubric.required_qualifications and assessment.education_rating == "UNVERIFIED":
        # Do not penalize candidates when the JD specifies no mandatory degree/certification.
        education_score = EDUCATION_MAX_POINTS
        edu_note = "No formal qualifications mandated in rubric; full credit awarded."
    else:
        education_score = round(_EDUCATION_TIER_POINTS[assessment.education_rating], 2)
        edu_note = f"Education & qualifications rated {assessment.education_rating}."

    total_score = round(
        min(100.0, max(0.0, skill_score + experience_score + project_score + education_score)),
        2,
    )

    verified_evidence_quotes: list[str] = []
    seen_quotes: set[str] = set()
    candidate_quotes = [
        *(item.verbatim_quote for item in verified_must_map.values()),
        *(item.verbatim_quote for item in verified_nice_map.values()),
        *([assessment.project_evidence_quote] if project_quote_ok else []),
        *assessment.supporting_evidence,
    ]
    for raw_quote in candidate_quotes:
        stripped = raw_quote.strip()
        if not stripped or not verify_quote_in_resume(stripped, resume_text):
            continue
        key = _normalize_whitespace(stripped)
        if key not in seen_quotes:
            seen_quotes.add(key)
            verified_evidence_quotes.append(stripped)

    matched_skills = [*verified_must_map.values(), *verified_nice_map.values()]
    scorecard = CandidateScorecard(
        application_id=application_id,
        external_applicant_id=(external_applicant_id or assessment.applicant_id).strip(),
        job_id=job_id,
        rubric_id=rubric_id,
        rag_mode=rag_mode,
        retrieval_rrf_score=retrieval_rrf_score,
        total_score=total_score,
        skill_score=skill_score,
        experience_score=experience_score,
        project_score=project_score,
        education_score=education_score,
        matched_skills=matched_skills,
        missing_skills=missing_labels,
        supporting_evidence=verified_evidence_quotes,
        experience_assessment=assessment.experience_assessment,
        project_relevance=assessment.project_relevance,
        education_assessment=assessment.education_assessment,
        evaluation_explanation=assessment.evaluation_explanation,
        review_recommendation=assessment.review_recommendation,
        llm_model=llm_model,
        screened_at=utc_now_iso(),
    )

    return ScoringResult(
        scorecard=scorecard,
        criterion_explanations={
            "technical_skills": skill_explanation,
            "relevant_experience": exp_note,
            "project_relevance": project_note,
            "education_qualifications": edu_note,
        },
        verified_must_have=verified_must_list,
        verified_nice_to_have=verified_nice_list,
        unverified_skills=unverified_raw,
    )
