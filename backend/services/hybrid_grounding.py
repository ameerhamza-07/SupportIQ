
import logging

from time import perf_counter

from backend.services.claim_extraction import (
    extract_claims
)

from backend.services.nli_model import (
    predict_nli
)

from backend.services.grounding_validator import (
    DEFAULT_GROUNDING_CONFIG,
    select_cited_evidence,
    classify_claim,
    build_grounding_result
)

from backend.services.policy_consistency import (
    split_policy_sentences,
    is_exact_statement,
    check_policy_consistency
)

from backend.services.response_schema import (
    SupportResponse
)


logger = logging.getLogger(__name__)

HYBRID_GROUNDING_VERSION = "1.0.0"

MAX_POLICY_SENTENCES = 60

MAX_NLI_PAIRS = 256


def validate_hybrid_grounding(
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

        if (
            not selected
            or len(selected) > config.max_cited_chunks
        ):

            raise ValueError(
                "Invalid cited evidence count."
            )

    except (ValueError, TypeError, KeyError):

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

        sentences = []

        for item in selected:

            for sentence in split_policy_sentences(
                item["text"]
            ):

                sentences.append({
                    "citation_id": item["citation_id"],
                    "sentence": sentence
                })

        if (
            not claims
            or not sentences
            or len(sentences) > MAX_POLICY_SENTENCES
        ):

            raise ValueError(
                "Invalid grounding input size."
            )

        if (
            len(claims) * len(sentences)
            > MAX_NLI_PAIRS
        ):

            raise ValueError(
                "Grounding pair limit exceeded."
            )

        claim_results = []

        for index, claim in enumerate(claims):

            exact_matches = []

            remaining = []

            for item in sentences:

                if is_exact_statement(
                    claim,
                    item["sentence"]
                ):

                    exact_matches.append(item)

                else:

                    remaining.append(item)

            # Exact matches provide deterministic
            # support. Check other cited sentences
            # for possible contradictions as well.

            pair_results = []

            if remaining:

                predictions = predictor(
                    [
                        item["sentence"]
                        for item in remaining
                    ],
                    [
                        claim
                        for item in remaining
                    ]
                )

                if len(predictions) != len(remaining):

                    raise ValueError(
                        "Prediction count mismatch."
                    )

                for item, prediction in zip(
                    remaining,
                    predictions
                ):

                    consistency = (
                        check_policy_consistency(
                            claim,
                            item["sentence"]
                        )
                    )

                    nli_status = classify_claim(
                        [prediction],
                        config
                    )

                    accepted = (
                        nli_status == "supported"
                        and consistency["consistent"]
                    )

                    pair_results.append({
                        "citation_id": (
                            item["citation_id"]
                        ),

                        "premise": item["sentence"],

                        "method": "sentence_nli",

                        "entailment": (
                            prediction["entailment"]
                        ),

                        "neutral": (
                            prediction["neutral"]
                        ),

                        "contradiction": (
                            prediction["contradiction"]
                        ),

                        "nli_status": nli_status,

                        "consistency": consistency,

                        "accepted_support": accepted
                    })

            supporting_citations = {

                item["citation_id"]

                for item in exact_matches
            }

            supporting_citations.update(

                item["citation_id"]

                for item in pair_results

                if item["accepted_support"]
            )

            contradicted = any(

                item["nli_status"] == "contradicted"

                for item in pair_results
            )

            supported = bool(
                supporting_citations
            )

            if supported and contradicted:

                status = "conflicting_evidence"

            elif contradicted:

                status = "contradicted"

            elif supported:

                status = "supported"

            else:

                status = "unsupported"

            method = (

                "exact_sentence"

                if exact_matches

                else "sentence_nli"
            )

            claim_results.append({
                "claim_id": f"C{index + 1}",

                "claim": claim,

                "status": status,

                "method": method,

                "exact_matches": exact_matches,

                "supporting_citations": sorted(
                    supporting_citations
                ),

                "pair_results": pair_results
            })

    except Exception as exc:

        logger.warning(
            "Hybrid grounding unavailable: %s",
            type(exc).__name__
        )

        return build_grounding_result(
            status="unavailable",
            reasons=[
                "hybrid_grounding_unavailable"
            ],
            start=start,
            citation_status="passed"
        )

    statuses = {
        item["status"]
        for item in claim_results
    }

    reasons = []

    if "unsupported" in statuses:

        reasons.append(
            "unsupported_claim_detected"
        )

    if "contradicted" in statuses:

        reasons.append(
            "contradicted_claim_detected"
        )

    if "conflicting_evidence" in statuses:

        reasons.append(
            "conflicting_policy_evidence"
        )

    result = build_grounding_result(
        status=(
            "grounded"

            if statuses == {"supported"}

            else "not_grounded"
        ),

        reasons=reasons,

        start=start,

        claim_results=claim_results,

        citation_status="passed"
    )

    result["hybrid_grounding_version"] = (
        HYBRID_GROUNDING_VERSION
    )

    result["grounding_method"] = "hybrid"

    result["exact_match_claims"] = sum(

        bool(item["exact_matches"])

        for item in claim_results
    )

    return result
