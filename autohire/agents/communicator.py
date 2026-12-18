"""Agent 3 (PersonalizedCommunicator): Drafts recruitment emails strictly for ACCEPTED/REJECTED candidates."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from autohire.config import load_config
from autohire.schemas import EmailDraftSchema, EmailType, JDRubric, SkillEvidence

COMMUNICATOR_SYSTEM_PROMPT = """You are Agent 3 (PersonalizedCommunicator), a professional HR communications specialist.
You generate personalized recruitment email DRAFTS ONLY (never sent directly) based on an explicit HR decision.

Strict rules:
1. If decision is ACCEPTED (`email_type` = "OFFER_NEXT_STEPS"):
   - Congratulate the candidate warmly and outline next steps for interview/offer review.
   - Reference specific verified technical strengths from their scorecard.
   - NEVER invent salary figures, compensation packages, joining dates, or legally binding offer terms.
2. If decision is REJECTED (`email_type` = "REJECTION_FEEDBACK"):
   - Thank the candidate respectfully for applying.
   - Provide constructive, encouraging feedback referencing verified skill gaps without harsh language.
   - Encourage applying to future roles that align with their background.
3. Return valid `EmailDraftSchema` (`email_type`, `subject`, `body_text`).
"""


class CommunicationEligibilityError(ValueError):
    """Raised when attempting to generate offer/rejection emails for ON_HOLD or PENDING_REVIEW."""


class CommunicationGenerationError(RuntimeError):
    """Raised when Agent 3 fails to generate a valid EmailDraftSchema."""


def _extract_json_payload(raw_text: str) -> Any:
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


def _coerce_draft(raw_result: Any, expected_type: EmailType) -> EmailDraftSchema:
    if isinstance(raw_result, EmailDraftSchema):
        draft = EmailDraftSchema.model_validate(raw_result.model_dump())
    elif isinstance(raw_result, BaseMessage) or (
        hasattr(raw_result, "content") and not hasattr(raw_result, "subject")
    ):
        content = raw_result.content
        if isinstance(content, str):
            draft = EmailDraftSchema.model_validate(_extract_json_payload(content))
        elif isinstance(content, Mapping):
            draft = EmailDraftSchema.model_validate(dict(content))
        else:
            raise CommunicationGenerationError(f"Unsupported message content type: {type(content).__name__}")
    elif hasattr(raw_result, "model_dump") and callable(raw_result.model_dump):
        draft = EmailDraftSchema.model_validate(raw_result.model_dump())
    elif isinstance(raw_result, Mapping):
        draft = EmailDraftSchema.model_validate(dict(raw_result))
    elif isinstance(raw_result, str):
        draft = EmailDraftSchema.model_validate(_extract_json_payload(raw_result))
    else:
        raise CommunicationGenerationError(f"Unsupported LLM output type: {type(raw_result).__name__}")

    if draft.email_type != expected_type:
        draft = draft.model_copy(update={"email_type": expected_type})
    return draft


def _invoke_communicator_llm(
    llm: Any,
    messages: list[SystemMessage | HumanMessage],
    context: Mapping[str, Any],
) -> Any:
    if hasattr(llm, "with_structured_output") and callable(llm.with_structured_output):
        structured = llm.with_structured_output(EmailDraftSchema)
        if hasattr(structured, "invoke") and callable(structured.invoke):
            return structured.invoke(messages)
        if callable(structured):
            return structured(messages)
        raise CommunicationGenerationError("Object returned by with_structured_output is not invokable.")

    if hasattr(llm, "invoke") and callable(llm.invoke):
        return llm.invoke(messages)

    if callable(llm):
        try:
            return llm(messages)
        except TypeError:
            return llm(context)

    raise CommunicationGenerationError(f"Unsupported communicator llm object: {type(llm).__name__}")


def _extract_skill_names(matched_skills: list[Any]) -> list[str]:
    names: list[str] = []
    for item in matched_skills:
        if isinstance(item, SkillEvidence):
            names.append(item.skill)
        elif isinstance(item, Mapping) and item.get("skill"):
            names.append(str(item["skill"]))
        elif isinstance(item, str) and item.strip():
            names.append(item.strip())
    return names


def _clean_gap_labels(missing_skills: list[Any]) -> list[str]:
    cleaned: list[str] = []
    for item in missing_skills:
        text = str(item).replace("(Unverified in Resume)", "").strip()
        if text:
            cleaned.append(text)
    return cleaned


def generate_candidate_email(
    rubric: JDRubric,
    candidate_row: Mapping[str, Any],
    decision_status: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float = 0.2,
    llm: Any | None = None,
) -> EmailDraftSchema:
    """Draft an offer/next-steps or rejection email strictly for ACCEPTED or REJECTED decisions."""
    normalized_status = str(decision_status).strip().upper()
    if normalized_status not in ("ACCEPTED", "REJECTED"):
        raise CommunicationEligibilityError(
            f"Candidate status '{decision_status}' is not eligible for email generation. "
            "ON_HOLD and PENDING_REVIEW candidates must never receive offer or rejection drafts."
        )

    expected_type: EmailType = (
        "OFFER_NEXT_STEPS" if normalized_status == "ACCEPTED" else "REJECTION_FEEDBACK"
    )
    candidate_name = str(candidate_row.get("full_name") or "Candidate").strip()
    applicant_id = str(candidate_row.get("external_applicant_id") or "").strip()
    matched_names = _extract_skill_names(list(candidate_row.get("matched_skills") or []))
    gap_names = _clean_gap_labels(list(candidate_row.get("missing_skills") or []))
    explanation = str(candidate_row.get("evaluation_explanation") or "").strip()

    context_payload = {
        "applicant_id": applicant_id,
        "candidate_name": candidate_name,
        "job_title": rubric.job_title,
        "decision_status": normalized_status,
        "expected_email_type": expected_type,
        "verified_strengths": matched_names,
        "identified_skill_gaps": gap_names,
        "evaluation_summary": explanation,
    }

    messages = [
        SystemMessage(content=COMMUNICATOR_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Generate a personalized recruitment email draft based strictly on the following JSON context:\n"
                f"{json.dumps(context_payload, indent=2)}"
            )
        ),
    ]

    client = llm
    if client is None:
        config = load_config()
        resolved_key = (api_key if api_key is not None else config.openai_api_key).strip()
        if not resolved_key:
            raise CommunicationGenerationError("OpenAI API key is required to generate email drafts.")
        resolved_model = (model or config.openai_model).strip() or "gpt-4o-mini"
        client = ChatOpenAI(
            model=resolved_model,
            api_key=resolved_key,
            temperature=temperature,
        )

    try:
        raw_result = _invoke_communicator_llm(client, messages, context_payload)
        return _coerce_draft(raw_result, expected_type)
    except (CommunicationEligibilityError, CommunicationGenerationError):
        raise
    except (ValidationError, json.JSONDecodeError) as exc:
        raise CommunicationGenerationError(f"Agent 3 returned invalid EmailDraftSchema: {exc}") from exc
    except Exception as exc:
        raise CommunicationGenerationError(f"Email draft generation failed: {exc}") from exc


class PersonalizedCommunicator:
    """Agent 3 wrapper generating personalized HR outreach drafts."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        llm: Any | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.llm = llm

    def draft_email(
        self,
        rubric: JDRubric,
        candidate_row: Mapping[str, Any],
        decision_status: str,
    ) -> EmailDraftSchema:
        """Draft a single personalized email for an ACCEPTED or REJECTED candidate."""
        return generate_candidate_email(
            rubric,
            candidate_row,
            decision_status,
            api_key=self.api_key,
            model=self.model,
            temperature=self.temperature,
            llm=self.llm,
        )
