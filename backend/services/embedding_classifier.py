
import numpy as np

from backend.services.similarity import (
    normalize_vectors
)


def predict_knn(
    similarity_scores,
    corpus_labels,
    k=5,
    weighted=False,
    power=2.0
):
    scores = np.asarray(
        similarity_scores,
        dtype=np.float32
    )

    labels = np.asarray(corpus_labels)

    if scores.ndim == 1:
        scores = scores.reshape(1, -1)

    if scores.ndim != 2:
        raise ValueError(
            "Scores must be a 2D matrix"
        )

    if scores.shape[1] != len(labels):
        raise ValueError(
            "Scores and labels must align"
        )

    if not np.isfinite(scores).all():
        raise ValueError("Invalid similarity scores")

    if type(k) is not int or not 1 <= k <= len(labels):
        raise ValueError("Invalid number of neighbors")

    if power <= 0:
        raise ValueError("Power must be positive")

    classes, encoded_labels = np.unique(
        labels,
        return_inverse=True
    )

    ranked_indices = np.argsort(
        -scores,
        axis=1,
        kind="stable"
    )[:, :k]

    predictions = []
    vote_shares = []

    for row, indices in enumerate(ranked_indices):

        neighbor_labels = encoded_labels[indices]

        neighbor_scores = scores[row, indices]

        if weighted:
            weights = np.maximum(
                neighbor_scores,
                0.0
            ) ** power

            if weights.sum() == 0:
                weights = np.ones(k)

        else:
            weights = np.ones(k)

        votes = np.bincount(
            neighbor_labels,
            weights=weights,
            minlength=len(classes)
        )

        winner = np.argmax(votes)

        predictions.append(classes[winner])

        vote_shares.append(
            votes[winner] / votes.sum()
        )

    return (
        np.asarray(predictions),
        np.asarray(vote_shares)
    )


def build_class_centroids(
    embeddings,
    labels
):
    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    labels = np.asarray(labels)

    if embeddings.ndim != 2:
        raise ValueError("Expected 2D embeddings")

    if len(embeddings) != len(labels):
        raise ValueError(
            "Embeddings and labels must align"
        )

    if len(labels) == 0:
        raise ValueError("Empty training dataset")

    classes = np.unique(labels)

    centroids = np.vstack([

        embeddings[labels == label].mean(axis=0)

        for label in classes

    ])

    centroids = normalize_vectors(centroids)

    return centroids, classes


def predict_centroid(
    query_embeddings,
    centroids,
    classes
):
    queries = normalize_vectors(
        query_embeddings
    )

    centroids = normalize_vectors(
        centroids
    )

    classes = np.asarray(classes)

    if len(centroids) != len(classes):
        raise ValueError(
            "Centroids and classes must align"
        )

    scores = np.clip(
        queries @ centroids.T,
        -1.0,
        1.0
    )

    best_indices = np.argmax(
        scores,
        axis=1
    )

    predictions = classes[best_indices]

    best_scores = scores[
        np.arange(len(queries)),
        best_indices
    ]

    return predictions, best_scores
