
import logging
import random

from time import sleep, perf_counter

from backend.services.llm_client import (
    generate_structured,
    LLMConfigurationError,
    LLMRequestError,
    LLMResponseError
)

from backend.services.llm_config import (
    DEFAULT_GENERATION_CONFIG
)

from backend.services.llm_service_config import (
    DEFAULT_LLM_SERVICE_CONFIG
)

from backend.services.prompt_templates import (
    build_support_prompt,
    SUPPORT_SYSTEM_INSTRUCTION,
    PROMPT_VERSION
)

from backend.services.response_schema import (
    SupportResponse
)

from backend.services.token_budget import (
    evaluate_token_budget
)


logger = logging.getLogger(__name__)


def calculate_retry_delay(
    failed_attempt,
    config=DEFAULT_LLM_SERVICE_CONFIG
):

    if (
        type(failed_attempt) is not int
        or failed_attempt <= 0
    ):

        raise ValueError(
            "Failed attempt must be positive."
        )

    delay = (
        config.base_retry_delay
        * (2 ** (failed_attempt - 1))
    )

    jitter = random.uniform(
        0,
        config.jitter_seconds
    )

    return min(
        config.max_retry_delay,
        delay + jitter
    )


def build_failure_result(
    reason,
    attempts,
    start,
    token_budget=None
):

    return {
        "status": "fallback",
        "response": {
            "answer": (
                "I am unable to provide a reliable "
                "answer at the moment. "
                "This request requires assistance "
                "from our support team."
            ),
            "citations": [],
            "evidence_sufficient": False,
            "requires_human_review": True,
            "escalation_reason": reason
        },
        "requires_human_review": True,
        "review_reasons": [reason],
        "automatic_response_allowed": False,
        "attempts": attempts,
        "provider": "gemini",
        "model": None,
        "usage": None,
        "token_budget": token_budget,
        "prompt_version": PROMPT_VERSION,
        "total_latency_ms": round(
            (perf_counter() - start) * 1000,
            4
        )
    }


def generate_support_draft(
    query,
    evidence,
    mandatory_human_review=False,
    service_config=DEFAULT_LLM_SERVICE_CONFIG,
    generation_config=DEFAULT_GENERATION_CONFIG,
    client=None,
    model=None
):

    start = perf_counter()

    if not isinstance(evidence, list):

        raise TypeError(
            "Evidence must be a list."
        )

    if type(mandatory_human_review) is not bool:

        raise TypeError(
            "Mandatory review must be boolean."
        )

    # Validate and construct the prompt.

    selected_evidence = evidence[
        :service_config.max_evidence_chunks
    ]

    prompt = build_support_prompt(
        query=query,
        evidence=selected_evidence,
        mandatory_human_review=mandatory_human_review
    )

    # Avoid an API request without policy evidence.

    if not selected_evidence:

        return build_failure_result(
            reason="no_policy_evidence",
            attempts=0,
            start=start
        )

    token_budget = evaluate_token_budget(
        prompt=prompt,
        system_instruction=SUPPORT_SYSTEM_INSTRUCTION,
        max_output_tokens=(
            generation_config.max_output_tokens
        ),
        config=service_config
    )

    if not token_budget["within_budget"]:

        logger.warning(
            "LLM request rejected: token budget exceeded."
        )

        return build_failure_result(
            reason="token_budget_exceeded",
            attempts=0,
            start=start,
            token_budget=token_budget
        )

    allowed_citations = {
        item["citation_id"]
        for item in selected_evidence
    }

    for attempt in range(
        1,
        service_config.max_attempts + 1
    ):

        try:

            result = generate_structured(
                prompt=prompt,
                response_schema=SupportResponse,
                system_instruction=(
                    SUPPORT_SYSTEM_INSTRUCTION
                ),
                generation_config=generation_config,
                client=client,
                model=model
            )

        except LLMConfigurationError:

            logger.error(
                "LLM configuration unavailable."
            )

            return build_failure_result(
                reason="llm_configuration_error",
                attempts=attempt,
                start=start,
                token_budget=token_budget
            )

        except LLMResponseError:

            logger.warning(
                "LLM returned an invalid response."
            )

            return build_failure_result(
                reason="invalid_llm_response",
                attempts=attempt,
                start=start,
                token_budget=token_budget
            )

        except LLMRequestError as exc:

            logger.warning(
                "LLM request failed: attempt=%s "
                "status=%s retryable=%s",
                attempt,
                exc.status_code,
                exc.retryable
            )

            if (
                not exc.retryable
                or attempt >= service_config.max_attempts
            ):

                reason = (
                    "llm_retry_exhausted"
                    if exc.retryable
                    else "llm_request_failed"
                )

                return build_failure_result(
                    reason=reason,
                    attempts=attempt,
                    start=start,
                    token_budget=token_budget
                )

            delay = calculate_retry_delay(
                failed_attempt=attempt,
                config=service_config
            )

            sleep(delay)

            continue

        response = result["response"]

        citations = set(
            response["citations"]
        )

        # Citation IDs must belong to supplied evidence.

        if not citations.issubset(
            allowed_citations
        ):

            return build_failure_result(
                reason="invalid_citation_ids",
                attempts=attempt,
                start=start,
                token_budget=token_budget
            )

        review_reasons = []

        if mandatory_human_review:

            review_reasons.append(
                "upstream_review_required"
            )

        if response["requires_human_review"]:

            review_reasons.append(
                "model_review_requested"
            )

        if not response["evidence_sufficient"]:

            review_reasons.append(
                "model_reported_insufficient_evidence"
            )

        effective_review = bool(
            review_reasons
        )

        # The model cannot override upstream review.

        if effective_review:

            response = {
                **response,
                "requires_human_review": True,
                "escalation_reason": (
                    response["escalation_reason"]
                    or "Human review is required."
                )
            }

        total_latency_ms = round(
            (perf_counter() - start) * 1000,
            4
        )

        logger.info(
            "LLM draft generated: model=%s "
            "attempts=%s latency_ms=%.2f "
            "review=%s",
            result["model"],
            attempt,
            total_latency_ms,
            effective_review
        )

        return {
            "status": "ok",
            "response": response,
            "provider": result["provider"],
            "model": result["model"],
            "finish_reason": result["finish_reason"],
            "usage": result["usage"],
            "generation_latency_ms": (
                result["latency_ms"]
            ),
            "total_latency_ms": total_latency_ms,
            "attempts": attempt,
            "token_budget": token_budget,
            "prompt_version": PROMPT_VERSION,
            "requires_human_review": effective_review,
            "review_reasons": review_reasons,
            "automatic_response_allowed": False
        }
