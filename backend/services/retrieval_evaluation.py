
import numpy as np

from backend.services.similarity import (
    cosine_similarity_matrix
)


def exact_top_k(
    query_embeddings,
    corpus_embeddings,
    k=10
):

    if type(k) is not int or k <= 0:
        raise ValueError(
            "k must be a positive integer"
        )

    corpus = np.asarray(
        corpus_embeddings,
        dtype=np.float32
    )

    if corpus.ndim != 2:
        raise ValueError(
            "Corpus embeddings must be a 2D matrix"
        )

    if len(corpus) == 0:
        raise ValueError(
            "Corpus cannot be empty"
        )

    if k > len(corpus):
        raise ValueError(
            "k cannot exceed corpus size"
        )

    scores = cosine_similarity_matrix(
        query_embeddings,
        corpus,
        assume_normalized=True
    )

    ranked_indices = np.argsort(
        -scores,
        axis=1,
        kind="stable"
    )[:, :k]

    ranked_scores = np.take_along_axis(
        scores,
        ranked_indices,
        axis=1
    )

    return ranked_indices, ranked_scores


def _validate_result_ids(ids):

    ids = np.asarray(ids)

    if ids.ndim != 2:
        raise ValueError(
            "Result IDs must be a 2D matrix"
        )

    if ids.shape[0] == 0 or ids.shape[1] == 0:
        raise ValueError(
            "Result IDs cannot be empty"
        )

    for row in ids:

        if len(set(row.tolist())) != len(row):
            raise ValueError(
                "Duplicate result IDs detected"
            )

    return ids


def recall_at_k(
    exact_ids,
    approximate_ids,
    k
):

    exact_ids = _validate_result_ids(
        exact_ids
    )

    approximate_ids = _validate_result_ids(
        approximate_ids
    )

    if len(exact_ids) != len(approximate_ids):
        raise ValueError(
            "Query counts must match"
        )

    if type(k) is not int or k <= 0:
        raise ValueError(
            "k must be a positive integer"
        )

    if (
        k > exact_ids.shape[1]
        or k > approximate_ids.shape[1]
    ):
        raise ValueError(
            "Insufficient retrieved results"
        )

    recalls = []

    for exact_row, approximate_row in zip(
        exact_ids,
        approximate_ids
    ):

        exact_set = set(
            exact_row[:k].tolist()
        )

        approximate_set = set(
            approximate_row[:k].tolist()
        )

        overlap = len(
            exact_set & approximate_set
        )

        recalls.append(
            overlap / k
        )

    return np.asarray(
        recalls,
        dtype=np.float64
    )


def evaluate_retrieval(
    exact_ids,
    approximate_ids,
    exact_scores,
    approximate_scores,
    k=10
):

    exact_ids = _validate_result_ids(
        exact_ids
    )

    approximate_ids = _validate_result_ids(
        approximate_ids
    )

    exact_scores = np.asarray(
        exact_scores,
        dtype=np.float64
    )

    approximate_scores = np.asarray(
        approximate_scores,
        dtype=np.float64
    )

    if exact_scores.shape != exact_ids.shape:
        raise ValueError(
            "Exact scores and IDs must align"
        )

    if approximate_scores.shape != approximate_ids.shape:
        raise ValueError(
            "Approximate scores and IDs must align"
        )

    if (
        not np.isfinite(exact_scores).all()
        or not np.isfinite(approximate_scores).all()
    ):
        raise ValueError(
            "Scores must be finite"
        )

    if (
        np.any(np.diff(exact_scores, axis=1) > 1e-6)
        or np.any(
            np.diff(approximate_scores, axis=1) > 1e-6
        )
    ):
        raise ValueError(
            "Scores must be sorted in descending order"
        )

    recalls = recall_at_k(
        exact_ids,
        approximate_ids,
        k
    )

    top1_agreement = np.mean(
        exact_ids[:, 0]
        == approximate_ids[:, 0]
    )

    exact_set_matches = np.mean(
        np.isclose(recalls, 1.0)
    )

    similarity_errors = np.abs(
        exact_scores[:, 0]
        - approximate_scores[:, 0]
    )

    return {

        "number_of_queries": len(exact_ids),

        "k": k,

        "mean_recall_at_k": float(
            recalls.mean()
        ),

        "minimum_recall_at_k": float(
            recalls.min()
        ),

        "top1_agreement": float(
            top1_agreement
        ),

        "exact_set_match_rate": float(
            exact_set_matches
        ),

        "mean_max_similarity_error": float(
            similarity_errors.mean()
        ),

        "maximum_similarity_error": float(
            similarity_errors.max()
        )
    }


def summarize_latency(latencies_ms):

    values = np.asarray(
        latencies_ms,
        dtype=np.float64
    )

    if values.ndim != 1 or len(values) == 0:
        raise ValueError(
            "Latency values must be a nonempty 1D array"
        )

    if (
        not np.isfinite(values).all()
        or np.any(values <= 0)
    ):
        raise ValueError(
            "Latencies must be positive and finite"
        )

    mean_latency = float(values.mean())

    return {

        "requests": len(values),

        "mean_ms": mean_latency,

        "minimum_ms": float(values.min()),

        "p50_ms": float(
            np.percentile(values, 50)
        ),

        "p95_ms": float(
            np.percentile(values, 95)
        ),

        "p99_ms": float(
            np.percentile(values, 99)
        ),

        "maximum_ms": float(values.max()),

        "sequential_throughput": (
            1000.0 / mean_latency
        )
    }


def evaluate_relevance(
    retrieved_ids,
    relevant_ids,
    k=5
):

    if type(k) is not int or k <= 0:
        raise ValueError("Invalid k.")

    relevant_ids = set(relevant_ids)

    if not relevant_ids:
        raise ValueError(
            "Relevant document set cannot be empty."
        )

    retrieved_ids = list(retrieved_ids)[:k]

    if len(retrieved_ids) != len(set(retrieved_ids)):
        raise ValueError("Duplicate retrieved IDs.")

    relevance = np.asarray(

        [
            int(point_id in relevant_ids)
            for point_id in retrieved_ids
        ],

        dtype=np.float64
    )

    hits = int(relevance.sum())

    relevant_positions = np.flatnonzero(
        relevance
    )

    reciprocal_rank = (

        1 / (int(relevant_positions[0]) + 1)

        if len(relevant_positions)

        else 0.0
    )

    discounts = np.log2(

        np.arange(2, len(relevance) + 2)
    )

    dcg = float(
        np.sum(relevance / discounts)
    )

    ideal_hits = min(
        len(relevant_ids),
        k
    )

    idcg = float(

        np.sum(

            1 / np.log2(
                np.arange(2, ideal_hits + 2)
            )
        )
    )

    return {

        "precision": hits / k,

        "recall": hits / len(relevant_ids),

        "hit": float(hits > 0),

        "reciprocal_rank": reciprocal_rank,

        "ndcg": dcg / idcg
    }
