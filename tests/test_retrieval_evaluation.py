
import numpy as np
import pytest

from backend.services.retrieval_evaluation import (

    exact_top_k,

    recall_at_k,

    evaluate_retrieval,

    summarize_latency
)


@pytest.fixture
def sample_embeddings():

    corpus = np.array([

        [1.0, 0.0],

        [0.0, 1.0],

        [0.8, 0.6],

        [-1.0, 0.0]

    ], dtype=np.float32)

    query = np.array(

        [0.6, 0.8],

        dtype=np.float32
    )

    return query, corpus


def test_exact_top_k(sample_embeddings):

    query, corpus = sample_embeddings

    ids, scores = exact_top_k(
        query,
        corpus,
        k=3
    )

    assert ids.tolist() == [[2, 1, 0]]

    assert np.allclose(
        scores,
        [[0.96, 0.8, 0.6]]
    )


def test_batch_queries(sample_embeddings):

    query, corpus = sample_embeddings

    queries = np.vstack([
        query,
        query
    ])

    ids, scores = exact_top_k(
        queries,
        corpus,
        k=2
    )

    assert ids.shape == (2, 2)

    assert scores.shape == (2, 2)


@pytest.mark.parametrize(
    "k",
    [0, -1, 1.5, True, 5]
)
def test_invalid_k(
    sample_embeddings,
    k
):

    query, corpus = sample_embeddings

    with pytest.raises(ValueError):

        exact_top_k(
            query,
            corpus,
            k=k
        )


def test_empty_corpus():

    with pytest.raises(ValueError):

        exact_top_k(

            np.array([1.0, 0.0]),

            np.empty((0, 2)),

            k=1
        )


def test_stable_tie_order():

    query = np.array([1.0, 0.0])

    corpus = np.array([

        [1.0, 0.0],

        [1.0, 0.0],

        [0.0, 1.0]
    ])

    ids, _ = exact_top_k(
        query,
        corpus,
        k=2
    )

    assert ids.tolist() == [[0, 1]]


def test_perfect_recall():

    ids = np.array([
        [1, 2, 3]
    ])

    result = recall_at_k(
        ids,
        ids,
        k=3
    )

    assert result[0] == 1.0


def test_partial_recall():

    exact = np.array([
        [12, 18, 25, 40, 51]
    ])

    approximate = np.array([
        [12, 25, 40, 51, 67]
    ])

    result = recall_at_k(
        exact,
        approximate,
        k=5
    )

    assert result[0] == pytest.approx(
        0.8
    )


def test_zero_recall():

    result = recall_at_k(

        [[1, 2]],

        [[3, 4]],

        k=2
    )

    assert result[0] == 0.0


def test_recall_ignores_order():

    result = recall_at_k(

        [[1, 2, 3]],

        [[3, 2, 1]],

        k=3
    )

    assert result[0] == 1.0


def test_duplicate_ids():

    with pytest.raises(ValueError):

        recall_at_k(

            [[1, 2, 3]],

            [[1, 1, 2]],

            k=3
        )


def test_mismatched_query_counts():

    with pytest.raises(ValueError):

        recall_at_k(

            [[1, 2], [3, 4]],

            [[1, 2]],

            k=2
        )


def test_insufficient_results():

    with pytest.raises(ValueError):

        recall_at_k(

            [[1, 2, 3]],

            [[1, 2]],

            k=3
        )


def test_perfect_evaluation():

    ids = [[1, 2, 3]]

    scores = [[0.9, 0.8, 0.7]]

    metrics = evaluate_retrieval(

        ids,

        ids,

        scores,

        scores,

        k=3
    )

    assert metrics["mean_recall_at_k"] == 1.0

    assert metrics["top1_agreement"] == 1.0

    assert metrics[
        "mean_max_similarity_error"
    ] == 0.0


def test_similarity_error():

    metrics = evaluate_retrieval(

        [[1, 2]],

        [[2, 3]],

        [[0.9, 0.8]],

        [[0.8, 0.7]],

        k=2
    )

    assert metrics[
        "mean_recall_at_k"
    ] == 0.5

    assert metrics[
        "top1_agreement"
    ] == 0.0

    assert metrics[
        "mean_max_similarity_error"
    ] == pytest.approx(0.1)


def test_unsorted_scores():

    with pytest.raises(ValueError):

        evaluate_retrieval(

            [[1, 2]],

            [[1, 2]],

            [[0.9, 0.8]],

            [[0.8, 0.9]],

            k=2
        )


def test_latency_summary():

    metrics = summarize_latency(
        [1, 2, 3, 4, 5]
    )

    assert metrics["requests"] == 5

    assert metrics["mean_ms"] == 3.0

    assert metrics["p50_ms"] == 3.0

    assert metrics[
        "sequential_throughput"
    ] == pytest.approx(1000 / 3)


@pytest.mark.parametrize(
    "latencies",
    [[], [-1, 2], [0, 1], [np.nan]]
)
def test_invalid_latencies(latencies):

    with pytest.raises(ValueError):

        summarize_latency(latencies)
