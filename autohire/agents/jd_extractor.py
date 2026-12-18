"""Agent 1 (JDRubricExtractor): LLM-backed structured job description rubric extractor."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from autohire.config import load_config
from autohire.schemas import JDRubric

MIN_JD_DESCRIPTION_CHARS = 20

JD_EXTRACTOR_SYSTEM_PROMPT = """You are Agent 1 (JDRubricExtractor), an expert talent-acquisition specialist.
Your task is to convert a raw job description into a structured, verifiable hiring rubric (`JDRubric`).

Strict grounding rules:
1. Extract ONLY requirements explicitly supported by the provided job description text.
2. NEVER invent, extrapolate, or assume unstated skills, years of experience, degrees, or certifications.
3. Populate every `JDRubric` field accurately:
   - `job_title`: Concise role title stated in the JD (or guided by the provided title hint if the JD omits one).
   - `must_have_skills`: Concrete required technical, domain, or core functional skills explicitly mandated in the JD (non-empty list).
   - `nice_to_have_skills`: Preferred, bonus, or optional skills explicitly marked as nice-to-have / preferred / a plus.
   - `min_years_experience`: Numeric minimum years of relevant experience stated in the JD (use 0.0 if no minimum is specified).
   - `required_qualifications`: Explicit degrees, certifications, licenses, or formal education requirements.
   - `evaluation_criteria`: Concrete screening dimensions grounded in the responsibilities and expectations described in the JD.
"""


class JDExtractionError(RuntimeError):
    """Raised when Agent 1 fails to extract or validate a structured JD rubric."""


def _build_extraction_messages(
    raw_description: str,
    *,
    job_title_hint: str | None = None,
) -> list[SystemMessage | HumanMessage]:
    clean_description = raw_description.strip()
    clean_hint = (job_title_hint or "").strip()
    hint_section = f"Target Role / Job Title Hint: {clean_hint}\n\n" if clean_hint else ""
    human_prompt = (
        f"{hint_section}"
        "Extract a structured `JDRubric` grounded strictly in the following job description:\n\n"
        f"{clean_description}"
    )
    return [
        SystemMessage(content=JD_EXTRACTOR_SYSTEM_PROMPT),
        HumanMessage(content=human_prompt),
    ]


def _extract_json_payload(raw_text: str) -> Any:
    """Parse JSON from plain text or a fenced markdown code block."""
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


def _coerce_rubric(raw_result: Any) -> JDRubric:
    """Validate and coerce an LLM response into a `JDRubric` instance."""
    if isinstance(raw_result, JDRubric):
        return JDRubric.model_validate(raw_result.model_dump())

    if isinstance(raw_result, BaseMessage) or (
        hasattr(raw_result, "content") and not hasattr(raw_result, "job_title")
    ):
        content = raw_result.content
        if isinstance(content, str):
            return JDRubric.model_validate(_extract_json_payload(content))
        if isinstance(content, Mapping):
            return JDRubric.model_validate(dict(content))
        raise JDExtractionError(
            f"Unsupported message content type returned by LLM: {type(content).__name__}"
        )

    if hasattr(raw_result, "model_dump") and callable(raw_result.model_dump):
        return JDRubric.model_validate(raw_result.model_dump())

    if isinstance(raw_result, Mapping):
        return JDRubric.model_validate(dict(raw_result))

    if isinstance(raw_result, str):
        return JDRubric.model_validate(_extract_json_payload(raw_result))

    raise JDExtractionError(
        f"Unsupported structured output type returned by LLM: {type(raw_result).__name__}"
    )


def _invoke_llm(llm: Any, messages: list[SystemMessage | HumanMessage]) -> Any:
    """Invoke either a `.with_structured_output` client, a runnable, or a callable."""
    if hasattr(llm, "with_structured_output") and callable(llm.with_structured_output):
        structured = llm.with_structured_output(JDRubric)
        if hasattr(structured, "invoke") and callable(structured.invoke):
            return structured.invoke(messages)
        if callable(structured):
            return structured(messages)
        raise JDExtractionError(
            f"Object returned by with_structured_output is not invokable: {type(structured).__name__}"
        )

    if hasattr(llm, "invoke") and callable(llm.invoke):
        return llm.invoke(messages)

    if callable(llm):
        return llm(messages)

    raise JDExtractionError(f"Unsupported llm object provided to extract_jd_rubric: {type(llm).__name__}")


def extract_jd_rubric(
    raw_description: str,
    *,
    job_title_hint: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float = 0.1,
    llm: Any | None = None,
) -> JDRubric:
    """Extract a Pydantic-validated `JDRubric` from a raw job description."""
    if not isinstance(raw_description, str) or len(raw_description.strip()) < MIN_JD_DESCRIPTION_CHARS:
        raise ValueError(
            f"Job description must contain at least {MIN_JD_DESCRIPTION_CHARS} non-whitespace characters."
        )

    messages = _build_extraction_messages(raw_description, job_title_hint=job_title_hint)

    client = llm
    if client is None:
        config = load_config()
        resolved_key = (api_key if api_key is not None else config.openai_api_key).strip()
        if not resolved_key:
            raise JDExtractionError("OpenAI API key is required to extract a JD rubric.")
        resolved_model = (model or config.openai_model).strip() or "gpt-4o-mini"
        client = ChatOpenAI(
            model=resolved_model,
            api_key=resolved_key,
            temperature=temperature,
        )

    try:
        raw_result = _invoke_llm(client, messages)
        return _coerce_rubric(raw_result)
    except JDExtractionError:
        raise
    except (ValidationError, json.JSONDecodeError) as exc:
        raise JDExtractionError(f"Agent 1 returned invalid JDRubric output: {exc}") from exc
    except Exception as exc:
        raise JDExtractionError(f"JD rubric extraction failed: {exc}") from exc


class JDRubricExtractor:
    """Convenience wrapper around `extract_jd_rubric` for Agent 1 orchestration."""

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

    def extract(self, raw_description: str, *, job_title_hint: str | None = None) -> JDRubric:
        """Extract a validated `JDRubric` from raw job description text."""
        return extract_jd_rubric(
            raw_description,
            job_title_hint=job_title_hint,
            api_key=self.api_key,
            model=self.model,
            temperature=self.temperature,
            llm=self.llm,
        )
