
import numpy as np
import pytest

from backend.services.embedding_classifier import (
    predict_knn,
    build_class_centroids,
    predict_centroid
)


def test_single_nearest_neighbor():

    scores = np.array([
        [0.2, 0.9, 0.5]
    ])

    labels = ["A", "B", "A"]

    predictions, shares = predict_knn(
        scores,
        labels,
        k=1
    )

    assert predictions[0] == "B"

    assert shares[0] == 1.0


def test_knn_majority_voting():

    scores = np.array([
        [0.95, 0.90, 0.85]
    ])

    labels = ["A", "B", "B"]

    predictions, shares = predict_knn(
        scores,
        labels,
        k=3
    )

    assert predictions[0] == "B"

    assert np.isclose(
        shares[0],
        2 / 3
    )


def test_weighted_knn():

    scores = np.array([
        [0.95, 0.90, 0.65, 0.60, 0.55]
    ])

    labels = ["A", "A", "B", "B", "B"]

    predictions, shares = predict_knn(

        scores,

        labels,

        k=5,

        weighted=True
    )

    assert predictions[0] == "A"

    assert 0.5 < shares[0] <= 1.0


def test_batch_prediction():

    scores = np.array([

        [0.9, 0.2],

        [0.1, 0.8]
    ])

    predictions, _ = predict_knn(

        scores,

        ["A", "B"],

        k=1
    )

    assert predictions.tolist() == [
        "A", "B"
    ]


def test_nonpositive_weight_fallback():

    predictions, shares = predict_knn(

        np.array([[-0.1, -0.2, -0.3]]),

        ["A", "A", "B"],

        k=3,

        weighted=True
    )

    assert predictions[0] == "A"

    assert np.isfinite(shares).all()


@pytest.mark.parametrize(
    "k",
    [0, -1, 4, 2.5, True]
)
def test_invalid_k(k):

    with pytest.raises(ValueError):

        predict_knn(

            np.array([[0.8, 0.6, 0.4]]),

            ["A", "B", "C"],

            k=k
        )


def test_centroid_shape():

    embeddings = np.array([

        [1.0, 0.0],

        [0.8, 0.6],

        [0.0, 1.0],

        [0.6, 0.8]
    ])

    centroids, classes = (
        build_class_centroids(

            embeddings,

            ["A", "A", "B", "B"]
        )
    )

    assert centroids.shape == (2, 2)

    assert classes.tolist() == ["A", "B"]

    assert np.allclose(

        np.linalg.norm(centroids, axis=1),

        1.0
    )


def test_centroid_prediction():

    centroids = np.eye(
        2,
        dtype=np.float32
    )

    queries = np.array([

        [0.9, 0.1],

        [0.1, 0.9]
    ])

    predictions, scores = predict_centroid(

        queries,

        centroids,

        ["A", "B"]
    )

    assert predictions.tolist() == [
        "A", "B"
    ]

    assert np.all(scores > 0.9)


def test_label_alignment():

    with pytest.raises(ValueError):

        build_class_centroids(

            np.eye(3),

            ["A", "B"]
        )


def test_knn_label_alignment():

    with pytest.raises(ValueError):

        predict_knn(

            np.array([[0.9, 0.8, 0.7]]),

            ["A", "B"],

            k=1
        )
