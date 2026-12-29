"""Adapt the existing safe RAG contract and output guards without extra calls."""
import re

from backend.api import ai_services
from backend.api.service_routes import input_is_blocked


class UnsafeReviewText(Exception):
    pass


class NoDraftAvailable(Exception):
    pass


def screen_output(text):
    from backend.services.security_guardrails import inspect_generated_response

    decision = inspect_generated_response(text)
    if not isinstance(decision, dict) or type(decision.get("blocked")) is not bool:
        raise ValueError("Invalid output security decision.")
    if decision["blocked"]:
        raise UnsafeReviewText()


def validate_review_text(text):
    # Also check for credential-like sensitive data and instruction attacks.
    if input_is_blocked(text):
        raise UnsafeReviewText()
    screen_output(text)


def generate_draft_payload(query):
    if input_is_blocked(query):
        raise UnsafeReviewText()
    result = ai_services.run_support_pipeline(query)
    if not isinstance(result, dict):
        raise ValueError("Invalid pipeline result.")
    if (result.get("requires_human_review") is not True
            or result.get("automatic_response_allowed") is not False):
        raise ValueError("Manual-review policy mismatch.")
    if result.get("status") == "security_blocked":
        raise UnsafeReviewText()
    if result.get("status") == "fallback":
        raise NoDraftAvailable()
    if result.get("status") != "draft_generated":
        raise ValueError("Unknown pipeline status.")
    view = ai_services.customer_view(result)
    if (not isinstance(view, dict) or view.get("approved") is not False
            or view.get("citations") != []):
        raise ValueError("Unsafe customer view.")
    security = result.get("security", {})
    if not isinstance(security, dict) or security.get("blocked") is not False:
        raise ValueError("Missing successful security check.")
    response = result["response"]
    validation = result["validation"]
    answer = response["answer"]
    if not isinstance(answer, str) or not 1 <= len(answer.strip()) <= 10000:
        raise ValueError("Invalid draft answer.")
    if response.get("requires_human_review") is not True:
        raise ValueError("Draft does not require review.")
    screen_output(answer)
    if (validation.get("response_schema") != "passed"
            or validation.get("citation_membership") != "passed"):
        raise ValueError("Invalid draft citation contract.")
    citations = response["citations"]
    sources = result["cited_sources"]
    if not isinstance(citations, list) or len(citations) > 20:
        raise ValueError("Invalid citations.")
    if any(not isinstance(c, str) or not re.fullmatch(r"S[1-9][0-9]{0,3}", c)
           for c in citations) or len(set(citations)) != len(citations):
        raise ValueError("Invalid citation IDs.")
    if not isinstance(sources, list) or len(sources) != len(citations):
        raise ValueError("Missing source references.")
    references = []
    for citation, source in zip(citations, sources):
        if not isinstance(source, dict) or source.get("citation_id") != citation:
            raise ValueError("Citation source mismatch.")
        chunk, version = source.get("chunk_id"), source.get("document_version")
        for value in (chunk, version):
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,256}", value):
                raise ValueError("Invalid source reference.")
        references.append(f"{citation} | {chunk} | version {version}")
    grounding = validation["grounding_status"]
    if not isinstance(grounding, str) or not re.fullmatch(r"[a-z_]{1,32}", grounding):
        raise ValueError("Invalid grounding status.")
    evidence = response["evidence_sufficient"]
    if type(evidence) is not bool:
        raise ValueError("Invalid evidence flag.")
    return dict(answer=answer.strip(), citations=references,
                evidence_sufficient=bool(evidence and grounding == "grounded" and references),
                grounding_status=grounding)
