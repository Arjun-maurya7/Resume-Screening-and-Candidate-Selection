"""Deterministic offline mock LLMs grounded strictly in resume & JD text for demo reliability."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from autohire.schemas import (
    CandidateEvidenceAssessment,
    CandidateEvidenceBundle,
    EducationRating,
    EmailDraftSchema,
    ExperienceRating,
    JDRubric,
    ProjectRating,
    ReviewRecommendation,
    SkillEvidence,
)

DEMO_ASSETS_DIR = Path(__file__).resolve().parent
SYNTHETIC_CSV_PATH = DEMO_ASSETS_DIR / "synthetic_candidates.csv"
PYTHON_BACKEND_JD_PATH = DEMO_ASSETS_DIR / "python_backend_jd.txt"

_YEARS_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*years?", re.IGNORECASE)


def load_synthetic_csv_bytes() -> bytes:
    """Return raw UTF-8 bytes of the synthetic 6-candidate demo dataset."""
    return SYNTHETIC_CSV_PATH.read_bytes()


def load_python_backend_jd() -> str:
    """Return the deterministic Python Backend Developer demo job description."""
    return PYTHON_BACKEND_JD_PATH.read_text(encoding="utf-8")


def _extract_jd_text(messages: Any) -> str:
    if isinstance(messages, str):
        return messages
    if isinstance(messages, list) and messages:
        last = messages[-1]
        return str(getattr(last, "content", last))
    return str(messages)


class OfflineMockRubricLLM:
    """Deterministic Agent 1 mock extracting structured `JDRubric` from JD text."""

    def with_structured_output(self, _schema: Any) -> OfflineMockRubricLLM:
        return self

    def invoke(self, messages: Any) -> JDRubric:
        text = _extract_jd_text(messages)
        lower = text.lower()

        # Detect title from first non-empty line or known phrasing
        job_title = "Python Backend Developer"
        for line in text.splitlines():
            clean = line.strip()
            if clean and not clean.lower().startswith(("target role", "extract a structured", "role overview")):
                if len(clean) <= 60 and ":" not in clean:
                    job_title = clean
                    break

        candidate_skills = [
            "Python",
            "FastAPI",
            "Django",
            "Flask",
            "SQL",
            "REST APIs",
            "PostgreSQL",
            "Docker",
            "AWS",
            "Kubernetes",
            "React",
            "TypeScript",
            "PyTorch",
            "Machine Learning",
        ]
        found = [s for s in candidate_skills if re.search(rf"(?<!\w){re.escape(s.lower())}(?!\w)", lower)]

        must_have: list[str] = []
        nice_to_have: list[str] = []
        nice_marker_idx = lower.find("nice-to-have")
        if nice_marker_idx == -1:
            nice_marker_idx = lower.find("preferred")

        for skill in found:
            pos = lower.find(skill.lower())
            if nice_marker_idx != -1 and pos > nice_marker_idx:
                nice_to_have.append(skill)
            else:
                must_have.append(skill)

        if not must_have:
            must_have = ["Python", "FastAPI", "SQL", "REST APIs"]

        years_match = _YEARS_PATTERN.search(text)
        min_years = float(years_match.group(1)) if years_match else 0.0

        qualifications: list[str] = []
        if "computer science" in lower or "software engineering" in lower or "b.s." in lower or "bachelor" in lower:
            qualifications.append("B.S. in Computer Science, Software Engineering, or equivalent")

        criteria = [
            "Production backend architecture and API reliability",
            "Database schema design and query optimization",
            "End-to-end engineering ownership and testing",
        ]

        return JDRubric(
            job_title=job_title,
            must_have_skills=must_have,
            nice_to_have_skills=nice_to_have,
            min_years_experience=min_years,
            required_qualifications=qualifications,
            evaluation_criteria=criteria,
        )


class OfflineMockFusionLLM:
    """Deterministic RAG Fusion query-decomposition mock."""

    def generate_subquestions(self, query: str) -> list[str]:
        return [
            f"1. Core programming languages and backend API frameworks: {query[:120]}",
            "2. Relational databases, SQL query optimization, and data modeling",
            "3. Production backend projects, Docker containers, cloud deployment, and education",
        ]


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.strip() for part in parts if part.strip()]


def _find_matching_sentence(sentences: list[str], term: str) -> str | None:
    pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
    for sent in sentences:
        if pattern.search(sent):
            return sent
    return None


class OfflineMockScreenerLLM:
    """Deterministic Agent 2 mock extracting verbatim quotes directly from candidate resumes."""

    def __call__(self, bundle: CandidateEvidenceBundle) -> CandidateEvidenceAssessment:
        return self.screen_bundle(bundle)

    def screen_bundle(
        self,
        bundle: CandidateEvidenceBundle,
        *,
        rubric_skills_must: list[str] | None = None,
        rubric_skills_nice: list[str] | None = None,
    ) -> CandidateEvidenceAssessment:
        resume = bundle.full_resume_text
        sentences = _split_sentences(resume)
        lower = resume.lower()

        must_skills = rubric_skills_must or ["Python", "FastAPI", "SQL", "REST APIs"]
        nice_skills = rubric_skills_nice or ["Docker", "PostgreSQL", "AWS"]

        matched: list[SkillEvidence] = []
        missing: list[str] = []
        supporting: list[str] = []

        for skill in must_skills:
            quote = _find_matching_sentence(sentences, skill)
            if quote:
                matched.append(SkillEvidence(skill=skill, category="MUST_HAVE", verbatim_quote=quote))
                if quote not in supporting:
                    supporting.append(quote)
            else:
                missing.append(skill)

        for skill in nice_skills:
            quote = _find_matching_sentence(sentences, skill)
            if quote:
                matched.append(SkillEvidence(skill=skill, category="NICE_TO_HAVE", verbatim_quote=quote))
                if quote not in supporting:
                    supporting.append(quote)
            else:
                missing.append(skill)

        must_matched_count = sum(1 for item in matched if item.category == "MUST_HAVE")

        # Parse explicit years only if relevant technical experience exists
        years_match = _YEARS_PATTERN.search(resume)
        parsed_years = float(years_match.group(1)) if years_match else None

        exp_rating: ExperienceRating
        if must_matched_count == 0 and not matched:
            exp_rating = "NONE"
            est_years = 0.0
            exp_text = "No relevant backend engineering experience verified in resume."
        elif parsed_years is not None:
            est_years = parsed_years
            if parsed_years >= 4.0 and must_matched_count >= 3:
                exp_rating = "EXCEEDS"
            elif parsed_years >= 2.5 and must_matched_count >= 3:
                exp_rating = "HIGH"
            elif parsed_years >= 1.5 and must_matched_count >= 2:
                exp_rating = "MODERATE"
            else:
                exp_rating = "LOW"
            exp_text = f"Verified {parsed_years:.1f} years of stated experience with {must_matched_count} core technical skills."
        else:
            est_years = None
            exp_rating = "LOW" if matched else "NONE"
            exp_text = (
                "Introductory skill familiarity mentioned without quantified professional experience years."
                if matched
                else "No relevant experience verified."
            )

        # Project relevance based on action-verb sentences citing matched backend skills
        project_quote = ""
        project_rating: ProjectRating = "NONE"
        project_text = "No relevant backend engineering project evidence found in resume."
        project_verbs = re.compile(r"\b(built|designed|implemented|created|architected|developed|optimized|deployed)\b", re.I)

        for sent in sentences:
            if project_verbs.search(sent):
                hits_in_sent = sum(
                    1 for item in matched if re.search(rf"(?<!\w){re.escape(item.skill)}(?!\w)", sent, re.I)
                )
                if hits_in_sent >= 3:
                    project_quote = sent
                    project_rating = "HIGH"
                    project_text = "Production-scale backend API and data system project verified."
                    break
                if hits_in_sent >= 1 and not project_quote:
                    project_quote = sent
                    project_rating = "MODERATE"
                    project_text = "Relevant technical implementation project verified."
                elif not project_quote and must_matched_count == 0:
                    project_quote = sent
                    project_rating = "LOW"
                    project_text = "Project experience verified in a non-backend domain."

        # Education assessment
        edu_rating: EducationRating = "UNVERIFIED"
        edu_text = "Formal education degree details are not verified in the resume."
        if "b.s. in computer science" in lower or "b.s. in software engineering" in lower:
            edu_rating = "MEETS"
            edu_text = "Relevant B.S. degree in Computer Science / Software Engineering verified."
        elif "master" in lower or "m.s." in lower or "ph.d" in lower:
            edu_rating = "EXCEEDS"
            edu_text = "Advanced technical degree verified."
        elif "b.s." in lower or "b.a." in lower or "coursework" in lower:
            edu_rating = "PARTIAL"
            edu_text = "Degree or coursework in an adjacent or unspecified discipline noted."

        if must_matched_count == len(must_skills) and exp_rating in ("HIGH", "EXCEEDS"):
            rec: ReviewRecommendation = "STRONG_FIT"
        elif must_matched_count >= max(2, len(must_skills) // 2):
            rec = "MODERATE_FIT"
        elif len(matched) >= 1:
            rec = "POTENTIAL_FIT"
        else:
            rec = "LOW_EVIDENCE_FIT"

        explanation = (
            f"Verified {len(matched)} rubric skills ({must_matched_count}/{len(must_skills)} must-have). "
            f"{len(missing)} rubric skills remain unverified in the provided resume text."
        )

        return CandidateEvidenceAssessment(
            applicant_id=bundle.external_applicant_id,
            matched_skills=matched,
            unverified_or_missing_skills=missing,
            supporting_evidence=supporting,
            estimated_relevant_years=est_years,
            experience_rating=exp_rating,
            experience_assessment=exp_text,
            project_rating=project_rating,
            project_evidence_quote=project_quote,
            project_relevance=project_text,
            education_rating=edu_rating,
            education_assessment=edu_text,
            evaluation_explanation=explanation,
            review_recommendation=rec,
        )


def make_offline_screener_for_rubric(rubric: JDRubric) -> Any:
    """Bind an approved JDRubric so `OfflineMockScreenerLLM` evaluates the exact HR-approved skill lists."""
    helper = OfflineMockScreenerLLM()

    def _bound_screener(bundle: CandidateEvidenceBundle) -> CandidateEvidenceAssessment:
        return helper.screen_bundle(
            bundle,
            rubric_skills_must=rubric.must_have_skills,
            rubric_skills_nice=rubric.nice_to_have_skills,
        )

    return _bound_screener


class OfflineMockCommunicatorLLM:
    """Deterministic Agent 3 mock drafting grounded offer/next-steps or rejection emails."""

    def __call__(self, ctx: Mapping[str, Any]) -> EmailDraftSchema:
        name = str(ctx.get("candidate_name") or "Candidate")
        role = str(ctx.get("job_title") or "the open role")
        decision = str(ctx.get("decision_status") or "").upper()
        strengths = [str(s) for s in (ctx.get("verified_strengths") or []) if str(s).strip()]
        gaps = [str(g) for g in (ctx.get("identified_skill_gaps") or []) if str(g).strip()]

        if decision == "ACCEPTED":
            strengths_text = ", ".join(strengths[:4]) if strengths else "technical alignment"
            return EmailDraftSchema(
                email_type="OFFER_NEXT_STEPS",
                subject=f"[DEMO DRAFT] Next Steps for {role} — AutoHire AI",
                body_text=(
                    f"Dear {name},\n\n"
                    f"Thank you for applying for the {role} position. Our hiring team has reviewed your "
                    f"profile and would like to invite you to the next interview stage.\n\n"
                    f"In particular, your verified background in {strengths_text} aligned closely with our rubric. "
                    "Our recruiting coordinator will follow up with scheduling options—no formal compensation or "
                    "start-date terms are issued in this preliminary message.\n\n"
                    "Best regards,\nAutoHire AI Recruiting Team"
                ),
            )

        gaps_text = ", ".join(gaps[:3]) if gaps else "core backend API frameworks"
        return EmailDraftSchema(
            email_type="REJECTION_FEEDBACK",
            subject=f"[DEMO DRAFT] Application Update — {role}",
            body_text=(
                f"Dear {name},\n\n"
                f"Thank you for taking the time to apply for the {role} position. After reviewing your "
                "application against our role criteria, we will not be advancing your candidacy for this opening.\n\n"
                f"Constructive feedback: your resume did not verify hands-on experience in {gaps_text}, which are "
                "primary requirements for this cohort. Highlighting concrete projects or production metrics in those "
                "areas would strengthen future applications.\n\n"
                "We appreciate your interest and encourage you to apply again.\n\n"
                "Best regards,\nAutoHire AI Recruiting Team"
            ),
        )
