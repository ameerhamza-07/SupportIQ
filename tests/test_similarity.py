import numpy as np
import pytest

from backend.services.similarity import (
    normalize_vectors,
    cosine_similarity,
    cosine_similarity_matrix
)


def test_normalization():

    vector = np.array([3.0, 4.0])

    result = normalize_vectors(vector)

    assert np.allclose(
        result,
        [[0.6, 0.8]]
    )


def test_identical_vectors():

    vector = np.array([1.0, 2.0, 3.0])

    assert np.isclose(
        cosine_similarity(vector, vector),
        1.0
    )


def test_orthogonal_vectors():

    a = np.array([1.0, 0.0])

    b = np.array([0.0, 1.0])

    assert np.isclose(
        cosine_similarity(a, b),
        0.0
    )


def test_opposite_vectors():

    a = np.array([1.0, 0.0])

    b = np.array([-1.0, 0.0])

    assert np.isclose(
        cosine_similarity(a, b),
        -1.0
    )


def test_magnitude_invariance():

    a = np.array([1.0, 2.0])

    b = np.array([10.0, 20.0])

    assert np.isclose(
        cosine_similarity(a, b),
        1.0
    )


def test_similarity_matrix():

    embeddings = np.eye(
        3,
        dtype=np.float32
    )

    result = cosine_similarity_matrix(
        embeddings,
        embeddings,
        assume_normalized=True
    )

    assert result.shape == (3, 3)

    assert np.allclose(
        result,
        np.eye(3)
    )


def test_query_corpus_shape():

    query = np.array([1.0, 0.0])

    corpus = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0]
    ])

    result = cosine_similarity_matrix(
        query,
        corpus
    )

    assert result.shape == (1, 3)

    assert np.allclose(
        result,
        [[1.0, 0.0, -1.0]]
    )


def test_zero_vector():

    with pytest.raises(ValueError):

        normalize_vectors(
            np.array([0.0, 0.0])
        )


def test_dimension_mismatch():

    with pytest.raises(ValueError):

        cosine_similarity(
            np.array([1.0, 2.0]),
            np.array([1.0, 2.0, 3.0])
        )


def test_nonfinite_values():

    with pytest.raises(ValueError):

        normalize_vectors(
            np.array([1.0, np.nan])
        )