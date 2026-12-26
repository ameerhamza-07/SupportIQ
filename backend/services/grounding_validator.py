
import logging

from dataclasses import dataclass
from math import isfinite
from time import perf_counter

from backend.services.claim_extraction import (
    extract_claims
)

from backend.services.nli_model import (
    predict_nli
)

from backend.services.response_schema import (
    SupportResponse
)


logger = logging.getLogger(__name__)

GROUNDING_VERSION = "1.0.0"


@dataclass(frozen=True)
class GroundingConfig:

    min_entailment: float = 0.80

    contradiction_threshold: float = 0.70

    max_supported_contradiction: float = 0.10

    max_claims: int = 12

    max_cited_chunks: int = 10

    def __post_init__(self):

        for field in (
            "min_entailment",
            "contradiction_threshold",
            "max_supported_contradiction"
        ):

            value = getattr(self, field)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or not 0 <= value <= 1
            ):

                raise ValueError(
                    f"Invalid threshold: {field}"
                )

        if (
            self.max_supported_contradiction
            >= self.contradiction_threshold
        ):

            raise ValueError(
                "Contradiction thresholds overlap."
            )

        for field in (
            "max_claims",
            "max_cited_chunks"
        ):

            value = getattr(self, field)

            if type(value) is not int or value <= 0:

                raise ValueError(
                    f"Invalid limit: {field}"
                )


DEFAULT_GROUNDING_CONFIG = GroundingConfig()


def select_cited_evidence(
    citations,
    evidence
):

    evidence_map = {}

    for item in evidence:

        citation_id = item["citation_id"]

        if citation_id in evidence_map:

            raise ValueError(
                "Duplicate evidence citation ID."
            )

        text = item["text"]

        if not isinstance(text, str) or not text.strip():

            raise ValueError(
                "Evidence text is missing."
            )

        evidence_map[citation_id] = item

    selected = []

    for citation_id in citations:

        if citation_id not in evidence_map:

            raise ValueError(
                "Citation does not exist in evidence."
            )

        selected.append(
            evidence_map[citation_id]
        )

    return selected


def classify_claim(
    pair_results,
    config=DEFAULT_GROUNDING_CONFIG
):

    if not pair_results:

        return "unsupported"

    for item in pair_results:

        for label in (
            "entailment",
            "neutral",
            "contradiction"
        ):

            score = item[label]

            if (
                not isfinite(score)
                or not 0 <= score <= 1
            ):

                raise ValueError(
                    "Invalid NLI probability."
                )

        probability_sum = sum(
            item[label]

            for label in (
                "entailment",
                "neutral",
                "contradiction"
            )
        )

        if abs(probability_sum - 1.0) > 0.001:

            raise ValueError(
                "Invalid NLI probability distribution."
            )

    supported = any(

        item["entailment"] >= config.min_entailment

        and item["contradiction"]
        <= config.max_supported_contradiction

        for item in pair_results
    )

    contradicted = any(

        item["contradiction"]
        >= config.contradiction_threshold

        for item in pair_results
    )

    if supported and contradicted:

        return "conflicting_evidence"

    if contradicted:

        return "contradicted"

    if supported:

        return "supported"

    return "unsupported"


def build_grounding_result(
    status,
    reasons,
    start,
    claim_results=None,
    citation_status="not_evaluated"
):

    claim_results = claim_results or []

    total_claims = len(claim_results)

    supported_claims = sum(
        item["status"] == "supported"

        for item in claim_results
    )

    contradicted_claims = sum(
        item["status"] == "contradicted"

        for item in claim_results
    )

    unsupported_claims = sum(
        item["status"] == "unsupported"

        for item in claim_results
    )

    conflicting_claims = sum(
        item["status"] == "conflicting_evidence"

        for item in claim_results
    )

    grounding_score = (
        supported_claims / total_claims
        if total_claims
        else None
    )

    return {
        "grounding_version": GROUNDING_VERSION,

        "grounding_status": status,

        "citation_integrity": citation_status,

        "total_claims": total_claims,

        "supported_claims": supported_claims,

        "contradicted_claims": contradicted_claims,

        "unsupported_claims": unsupported_claims,

        "conflicting_claims": conflicting_claims,

        "grounding_score": grounding_score,

        "claim_results": claim_results,

        "evidence_sufficiency": (
            "claim_support_passed"
            if status == "grounded"
            else "not_established"
        ),

        # Claim support does not prove that the
        # entire customer question was answered.

        "question_coverage": "not_evaluated",

        "requires_human_review": True,

        "review_reasons": list(
            dict.fromkeys(
                reasons
                + ["question_coverage_not_evaluated"]
            )
        ),

        "automatic_response_allowed": False,

        "latency_ms": round(
            (perf_counter() - start) * 1000,
            4
        )
    }


def validate_grounding(
    response,
    evidence,
    config=DEFAULT_GROUNDING_CONFIG,
    predictor=None
):

    start = perf_counter()

    predictor = (
        predict_nli
        if predictor is None
        else predictor
    )

    validated = SupportResponse.model_validate(
        response
    )

    if not validated.evidence_sufficient:

        return build_grounding_result(
            status="not_evaluated",
            reasons=[
                "model_reported_insufficient_evidence"
            ],
            start=start
        )

    try:

        selected = select_cited_evidence(
            validated.citations,
            evidence
        )

        if not selected:

            raise ValueError(
                "No cited evidence."
            )

        if len(selected) > config.max_cited_chunks:

            raise ValueError(
                "Too many cited chunks."
            )

    except (ValueError, KeyError, TypeError):

        return build_grounding_result(
            status="failed",
            reasons=["citation_integrity_failed"],
            start=start,
            citation_status="failed"
        )

    try:

        claims = extract_claims(
            validated.answer,
            max_claims=config.max_claims
        )

        if not claims:

            raise ValueError(
                "No claim candidates extracted."
            )

        premises = []

        hypotheses = []

        # Evaluate each claim against each cited
        # policy chunk, not against similar tickets.

        for claim in claims:

            for item in selected:

                premises.append(
                    item["text"]
                )

                hypotheses.append(
                    claim
                )

        predictions = predictor(
            premises,
            hypotheses
        )

        if len(predictions) != len(premises):

            raise ValueError(
                "NLI prediction count mismatch."
            )

        claim_results = []

        number_of_sources = len(selected)

        for index, claim in enumerate(claims):

            offset = index * number_of_sources

            pair_results = []

            for source_index, item in enumerate(
                selected
            ):

                prediction = predictions[
                    offset + source_index
                ]

                pair_results.append({
                    "citation_id": item["citation_id"],
                    "entailment": prediction["entailment"],
                    "neutral": prediction["neutral"],
                    "contradiction": (
                        prediction["contradiction"]
                    )
                })

            status = classify_claim(
                pair_results,
                config
            )

            supporting_citations = [

                item["citation_id"]

                for item in pair_results

                if (
                    item["entailment"]
                    >= config.min_entailment

                    and item["contradiction"]
                    <= config.max_supported_contradiction
                )
            ]

            claim_results.append({
                "claim_id": f"C{index + 1}",
                "claim": claim,
                "status": status,
                "supporting_citations": (
                    supporting_citations
                ),
                "pair_results": pair_results
            })

    except Exception:

        # Fail closed if model loading, tokenization,
        # inference or claim extraction fails.

        logger.warning(
            "Grounding validation unavailable."
        )

        return build_grounding_result(
            status="unavailable",
            reasons=[
                "grounding_validation_unavailable"
            ],
            start=start,
            citation_status="passed"
        )

    statuses = {
        item["status"]

        for item in claim_results
    }

    reasons = []

    if "contradicted" in statuses:

        reasons.append(
            "contradicted_claim_detected"
        )

    if "unsupported" in statuses:

        reasons.append(
            "unsupported_claim_detected"
        )

    if "conflicting_evidence" in statuses:

        reasons.append(
            "conflicting_policy_evidence"
        )

    final_status = (
        "grounded"
        if statuses == {"supported"}
        else "not_grounded"
    )

    return build_grounding_result(
        status=final_status,
        reasons=reasons,
        start=start,
        claim_results=claim_results,
        citation_status="passed"
    )

def apply_grounding_validation(
    rag_result,
    config=DEFAULT_GROUNDING_CONFIG,
    predictor=None
):

    from copy import deepcopy

    result = deepcopy(rag_result)

    start = perf_counter()

    if result["status"] == "draft_generated":

        grounding = validate_grounding(
            response=result["response"],
            evidence=result["retrieval"]["evidence"],
            config=config,
            predictor=predictor
        )

    else:

        grounding = build_grounding_result(
            status="not_evaluated",
            reasons=["no_generated_draft"],
            start=start
        )

    result["grounding"] = grounding

    result["validation"]["grounding_status"] = (
        grounding["grounding_status"]
    )

    result["validation"]["evidence_sufficiency"] = (
        grounding["evidence_sufficiency"]
    )

    result["validation"]["question_coverage"] = (
        grounding["question_coverage"]
    )

    result["review_reasons"] = list(
        dict.fromkeys(
            result["review_reasons"]
            + grounding["review_reasons"]
        )
    )

    effective_review = (
        result["requires_human_review"]
        or grounding["requires_human_review"]
    )

    result["requires_human_review"] = (
        effective_review
    )

    result["response"]["requires_human_review"] = (
        effective_review
    )

    if effective_review:

        result["response"]["escalation_reason"] = (
            result["response"]["escalation_reason"]
            or "Independent evidence review is required."
        )

    # Independent validation can downgrade the
    # model's sufficiency assessment, never upgrade it.

    if grounding["grounding_status"] != "grounded":

        result["response"]["evidence_sufficient"] = (
            False
        )

    result["automatic_response_allowed"] = False

    if result["status"] == "draft_generated":

        result["response_status"] = (
            "grounded_draft_pending_review"
            if grounding["grounding_status"] == "grounded"
            else "grounding_review_required"
        )

    result["response"] = (
        SupportResponse.model_validate(
            result["response"]
        ).model_dump(mode="json")
    )

    validation_latency = round(
        (perf_counter() - start) * 1000,
        4
    )

    result["latency_ms"]["grounding"] = (
        validation_latency
    )

    result["latency_ms"]["total"] = round(
        result["latency_ms"]["total"]
        + validation_latency,
        4
    )

    return result
