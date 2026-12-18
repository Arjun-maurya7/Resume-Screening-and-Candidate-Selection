"""Agent 2 (RAGCandidateScreener): Evidence-grounded candidate assessment against an approved JD rubric."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Mapping
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from autohire.config import load_config
from autohire.schemas import (
    CandidateEvidenceAssessment,
    CandidateEvidenceBundle,
    JDRubric,
)
from autohire.scoring import verify_quote_in_resume

SCREENER_SYSTEM_PROMPT = """You are Agent 2 (RAGCandidateScreener), an objective technical recruiter evaluating a candidate solely on retrieved resume evidence against an approved job description rubric.

Mandatory rules:
1. Ground every skill match and project claim in an EXACT verbatim substring quote copied directly from the candidate's resume text.
2. NEVER invent numerical scores (0-100) or extrapolate skills/experience not present in the resume.
3. If a rubric skill is not clearly supported by resume text, treat it as unverified (list it in `unverified_or_missing_skills`) — do NOT assume missing evidence proves the candidate lacks the skill in real life.
4. Provide:
   - `applicant_id`: Exact external applicant ID provided.
   - `matched_skills`: Only skills with verbatim quotes (`MUST_HAVE` or `NICE_TO_HAVE`).
   - `unverified_or_missing_skills`: Skills from the rubric not verified in the resume.
   - `supporting_evidence`: Key verbatim excerpts from the resume backing your evaluation.
   - `estimated_relevant_years` & `experience_rating` (`NONE`, `LOW`, `MODERATE`, `HIGH`, `EXCEEDS`) + `experience_assessment`.
   - `project_rating` (`NONE`, `LOW`, `MODERATE`, `HIGH`), `project_evidence_quote` (exact quote), and `project_relevance`.
   - `education_rating` (`UNVERIFIED`, `PARTIAL`, `MEETS`, `EXCEEDS`) and `education_assessment`.
   - `evaluation_explanation` and advisory `review_recommendation` (`STRONG_FIT`, `MODERATE_FIT`, `POTENTIAL_FIT`, `LOW_EVIDENCE_FIT`).
"""


class CandidateScreeningError(RuntimeError):
    """Raised when Agent 2 fails to produce a valid structured assessment."""


def _extract_json_payload(raw_text: str) -> Any:
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


def _coerce_assessment(raw_result: Any) -> CandidateEvidenceAssessment:
    if isinstance(raw_result, CandidateEvidenceAssessment):
        return CandidateEvidenceAssessment.model_validate(raw_result.model_dump())

    if isinstance(raw_result, BaseMessage) or (
        hasattr(raw_result, "content") and not hasattr(raw_result, "experience_assessment")
    ):
        content = raw_result.content
        if isinstance(content, str):
            return CandidateEvidenceAssessment.model_validate(_extract_json_payload(content))
        if isinstance(content, Mapping):
            return CandidateEvidenceAssessment.model_validate(dict(content))
        raise CandidateScreeningError(f"Unsupported message content type: {type(content).__name__}")

    if hasattr(raw_result, "model_dump") and callable(raw_result.model_dump):
        return CandidateEvidenceAssessment.model_validate(raw_result.model_dump())

    if isinstance(raw_result, Mapping):
        return CandidateEvidenceAssessment.model_validate(dict(raw_result))

    if isinstance(raw_result, str):
        return CandidateEvidenceAssessment.model_validate(_extract_json_payload(raw_result))

    raise CandidateScreeningError(f"Unsupported LLM output type: {type(raw_result).__name__}")


def _invoke_screener_llm(
    llm: Any,
    messages: list[SystemMessage | HumanMessage],
    bundle: CandidateEvidenceBundle,
) -> Any:
    if hasattr(llm, "with_structured_output") and callable(llm.with_structured_output):
        structured = llm.with_structured_output(CandidateEvidenceAssessment)
        if hasattr(structured, "invoke") and callable(structured.invoke):
            return structured.invoke(messages)
        if callable(structured):
            return structured(messages)
        raise CandidateScreeningError("Object returned by with_structured_output is not invokable.")

    if hasattr(llm, "invoke") and callable(llm.invoke):
        return llm.invoke(messages)

    if callable(llm):
        params = list(inspect.signature(llm).parameters.values())
        if params and params[0].name in ("bundle", "candidate_bundle"):
            return llm(bundle)
        try:
            return llm(messages)
        except (TypeError, AttributeError):
            return llm(bundle)

    raise CandidateScreeningError(f"Unsupported screener llm object: {type(llm).__name__}")


def _build_screening_messages(
    rubric: JDRubric,
    bundle: CandidateEvidenceBundle,
) -> list[SystemMessage | HumanMessage]:
    chunk_block = "\n\n".join(
        f"[Retrieved Chunk {idx + 1} | similarity={chunk.similarity_score:.3f} | query={chunk.subquery}]\n"
        f"{chunk.chunk_text}"
        for idx, chunk in enumerate(bundle.matched_chunks)
    ) or "(No vector chunks exceeded retrieval threshold; inspect full resume text below.)"

    rubric_payload = rubric.model_dump(
        include={
            "job_title",
            "must_have_skills",
            "nice_to_have_skills",
            "min_years_experience",
            "required_qualifications",
            "evaluation_criteria",
        }
    )

    human_prompt = (
        f"Applicant ID: {bundle.external_applicant_id}\n"
        f"Approved JD Rubric:\n{json.dumps(rubric_payload, indent=2)}\n\n"
        f"Top Retrieved Evidence Chunks:\n{chunk_block}\n\n"
        f"Full Candidate Resume Text (Small-to-Big Context):\n{bundle.full_resume_text}"
    )
    return [
        SystemMessage(content=SCREENER_SYSTEM_PROMPT),
        HumanMessage(content=human_prompt),
    ]


def screen_candidate_evidence(
    rubric: JDRubric,
    bundle: CandidateEvidenceBundle,
    *,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float = 0.1,
    llm: Any | None = None,
) -> CandidateEvidenceAssessment:
    """Run Agent 2 against a single candidate's RAG bundle and verify verbatim quotes."""
    messages = _build_screening_messages(rubric, bundle)

    client = llm
    if client is None:
        config = load_config()
        resolved_key = (api_key if api_key is not None else config.openai_api_key).strip()
        if not resolved_key:
            raise CandidateScreeningError("OpenAI API key is required for candidate screening.")
        resolved_model = (model or config.openai_model).strip() or "gpt-4o-mini"
        client = ChatOpenAI(
            model=resolved_model,
            api_key=resolved_key,
            temperature=temperature,
        )

    try:
        raw_result = _invoke_screener_llm(client, messages, bundle)
        assessment = _coerce_assessment(raw_result)
    except CandidateScreeningError:
        raise
    except (ValidationError, json.JSONDecodeError) as exc:
        raise CandidateScreeningError(
            f"Agent 2 returned invalid CandidateEvidenceAssessment for {bundle.external_applicant_id}: {exc}"
        ) from exc
    except Exception as exc:
        raise CandidateScreeningError(
            f"Candidate screening failed for {bundle.external_applicant_id}: {exc}"
        ) from exc

    # Enforce exact applicant_id association and quote grounding against full_resume_text
    verified_skills = [
        item
        for item in assessment.matched_skills
        if verify_quote_in_resume(item.verbatim_quote, bundle.full_resume_text)
    ]
    verified_supporting = [
        quote.strip()
        for quote in assessment.supporting_evidence
        if verify_quote_in_resume(quote, bundle.full_resume_text)
    ]
    verified_project_quote = (
        assessment.project_evidence_quote.strip()
        if verify_quote_in_resume(assessment.project_evidence_quote, bundle.full_resume_text)
        else ""
    )

    verified_skill_keys = {item.skill.strip().lower() for item in verified_skills}
    all_rubric_skills = [*rubric.must_have_skills, *rubric.nice_to_have_skills]
    unverified_skills = [
        skill for skill in all_rubric_skills if skill.strip().lower() not in verified_skill_keys
    ]

    return assessment.model_copy(
        update={
            "applicant_id": bundle.external_applicant_id,
            "matched_skills": verified_skills,
            "unverified_or_missing_skills": unverified_skills,
            "supporting_evidence": verified_supporting,
            "project_evidence_quote": verified_project_quote,
        }
    )


class RAGCandidateScreener:
    """Agent 2 wrapper coordinating evidence-grounded assessment over RAG bundles."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.1,
        llm: Any | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.llm = llm

    def screen(self, rubric: JDRubric, bundle: CandidateEvidenceBundle) -> CandidateEvidenceAssessment:
        """Evaluate one candidate evidence bundle against an approved JD rubric."""
        return screen_candidate_evidence(
            rubric,
            bundle,
            api_key=self.api_key,
            model=self.model,
            temperature=self.temperature,
            llm=self.llm,
        )
