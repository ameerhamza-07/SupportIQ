import numpy as np


def _validate_embeddings(
    embeddings: np.ndarray
) -> np.ndarray:

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)

    if embeddings.ndim != 2:
        raise ValueError(
            "Embeddings must be one or two dimensional"
        )

    if embeddings.shape[1] == 0:
        raise ValueError(
            "Embedding dimension cannot be zero"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Embeddings must contain finite values"
        )

    return embeddings


def normalize_vectors(
    embeddings: np.ndarray
) -> np.ndarray:

    embeddings = _validate_embeddings(
        embeddings
    )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True
    )

    if np.any(norms == 0):
        raise ValueError(
            "Zero vectors cannot be normalized"
        )

    return embeddings / norms


def cosine_similarity_matrix(
    query_embeddings: np.ndarray,
    corpus_embeddings: np.ndarray,
    assume_normalized: bool = False
) -> np.ndarray:

    queries = _validate_embeddings(
        query_embeddings
    )

    corpus = _validate_embeddings(
        corpus_embeddings
    )

    if queries.shape[1] != corpus.shape[1]:
        raise ValueError(
            "Embedding dimensions must match"
        )

    if not assume_normalized:

        queries = normalize_vectors(queries)

        corpus = normalize_vectors(corpus)

    similarities = queries @ corpus.T

    return np.clip(
        similarities,
        -1.0,
        1.0
    )


def cosine_similarity(
    vector_a: np.ndarray,
    vector_b: np.ndarray
) -> float:

    if np.ndim(vector_a) != 1 or np.ndim(vector_b) != 1:
        raise ValueError(
            "Expected two individual vectors"
        )

    similarity = cosine_similarity_matrix(
        vector_a,
        vector_b
    )

    return float(similarity[0, 0])