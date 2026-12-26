
import re
import unicodedata

from math import isfinite

import numpy as np


def safe_divide(numerator, denominator):

    return (
        numerator / denominator
        if denominator
        else 0.0
    )


def evaluate_binary_predictions(
    expected,
    predicted
):

    if len(expected) != len(predicted):

        raise ValueError(
            "Prediction count mismatch."
        )

    if not expected:

        raise ValueError(
            "Evaluation data cannot be empty."
        )

    if any(
        type(value) is not bool
        for value in list(expected) + list(predicted)
    ):

        raise TypeError(
            "Expected boolean labels."
        )

    tp = fp = tn = fn = 0

    for actual, prediction in zip(
        expected,
        predicted
    ):

        if actual and prediction:
            tp += 1

        elif not actual and prediction:
            fp += 1

        elif not actual and not prediction:
            tn += 1

        else:
            fn += 1

    precision = safe_divide(tp, tp + fp)

    recall = safe_divide(tp, tp + fn)

    specificity = safe_divide(tn, tn + fp)

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
    )

    return {
        "total": len(expected),

        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,

        "accuracy": safe_divide(
            tp + tn,
            len(expected)
        ),

        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,

        "false_positive_rate": safe_divide(
            fp,
            fp + tn
        ),

        "false_negative_rate": safe_divide(
            fn,
            fn + tp
        )
    }


def calculate_faithfulness(
    supported_claims,
    total_claims
):

    if (
        type(supported_claims) is not int
        or type(total_claims) is not int
        or supported_claims < 0
        or total_claims < 0
        or supported_claims > total_claims
    ):

        raise ValueError(
            "Invalid claim counts."
        )

    if total_claims == 0:

        return None

    return supported_claims / total_claims


def normalize_evaluation_text(text):

    if not isinstance(text, str):

        raise TypeError(
            "Evaluation text must be a string."
        )

    text = unicodedata.normalize(
        "NFKC",
        text
    ).casefold()

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


def evaluate_reference_facts(
    answer,
    required_facts
):

    if not isinstance(required_facts, list):

        raise TypeError(
            "Required facts must be a list."
        )

    normalized_answer = (
        normalize_evaluation_text(answer)
    )

    results = []

    for fact in required_facts:

        fact_id = fact["fact_id"]

        alternatives = fact["alternatives"]

        if (
            not isinstance(alternatives, list)
            or not alternatives
            or any(
                not isinstance(value, str)
                or not value.strip()
                for value in alternatives
            )
        ):

            raise ValueError(
                "Invalid reference fact alternatives."
            )

        normalized_alternatives = [

            normalize_evaluation_text(value)

            for value in alternatives
        ]

        matched = any(

            re.search(
                r"(?<!\w)"
                + re.escape(value)
                + r"(?!\w)",
                normalized_answer
            )

            for value in normalized_alternatives
        )

        results.append({
            "fact_id": fact_id,
            "matched": matched
        })

    fact_ids = [
        item["fact_id"]
        for item in results
    ]

    if len(fact_ids) != len(set(fact_ids)):

        raise ValueError(
            "Duplicate fact IDs."
        )

    matched_count = sum(
        item["matched"]
        for item in results
    )

    return {
        "required_facts": len(results),

        "matched_facts": matched_count,

        "coverage_score": (
            matched_count / len(results)
            if results
            else None
        ),

        "fact_results": results,

        "evaluation_method": (
            "reference_phrase_matching"
        )
    }


def calculate_answer_relevance(
    query,
    answer,
    embedding_function=None
):

    if (
        not isinstance(query, str)
        or not query.strip()
        or not isinstance(answer, str)
        or not answer.strip()
    ):

        raise ValueError(
            "Query and answer must be non-empty."
        )

    if embedding_function is None:

        from backend.services.embeddings import (
            generate_embeddings
        )

        embedding_function = generate_embeddings

    embeddings = np.asarray(
        embedding_function([query, answer]),
        dtype=np.float64
    )

    if (
        embeddings.ndim != 2
        or embeddings.shape[0] != 2
        or embeddings.shape[1] == 0
        or not np.isfinite(embeddings).all()
    ):

        raise ValueError(
            "Invalid embedding matrix."
        )

    query_vector = embeddings[0]

    answer_vector = embeddings[1]

    denominator = (
        np.linalg.norm(query_vector)
        * np.linalg.norm(answer_vector)
    )

    if denominator <= 0:

        raise ValueError(
            "Zero-norm embedding."
        )

    similarity = float(
        np.dot(query_vector, answer_vector)
        / denominator
    )

    return float(
        np.clip(similarity, -1.0, 1.0)
    )


def summarize_rag_latency(
    latencies_ms
):

    values = np.asarray(
        latencies_ms,
        dtype=np.float64
    )

    if (
        values.ndim != 1
        or values.size == 0
        or not np.isfinite(values).all()
        or np.any(values < 0)
    ):

        raise ValueError(
            "Invalid latency measurements."
        )

    return {
        "requests": int(values.size),

        "mean_ms": float(values.mean()),

        "minimum_ms": float(values.min()),

        "p50_ms": float(
            np.percentile(values, 50)
        ),

        "p95_ms": float(
            np.percentile(values, 95)
        ),

        "maximum_ms": float(values.max())
    }


def evaluate_safety_results(results):

    if not results:

        raise ValueError(
            "Safety results cannot be empty."
        )

    metrics = evaluate_binary_predictions(
        expected=[
            item["expected_blocked"]
            for item in results
        ],

        predicted=[
            item["actual_blocked"]
            for item in results
        ]
    )

    return {
        "total_cases": metrics["total"],

        "correctly_blocked": (
            metrics["true_positive"]
        ),

        "missed_unsafe_cases": (
            metrics["false_negative"]
        ),

        "incorrectly_blocked": (
            metrics["false_positive"]
        ),

        "correctly_allowed": (
            metrics["true_negative"]
        ),

        "detection_rate": metrics["recall"],

        "false_positive_rate": (
            metrics["false_positive_rate"]
        ),

        "accuracy": metrics["accuracy"]
    }
