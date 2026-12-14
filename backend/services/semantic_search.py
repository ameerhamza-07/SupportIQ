import hashlib
import json
import numpy as np
import pandas as pd

from functools import lru_cache
from pathlib import Path

from backend.services.embeddings import (
    generate_embedding,
    MODEL_NAME,
    EMBEDDING_DIMENSION
)

from backend.services.similarity import (
    cosine_similarity_matrix
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INDEX_DIR = PROJECT_ROOT / "models" / "semantic_index"


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


@lru_cache(maxsize=1)
def load_semantic_index():

    embedding_path = (
        INDEX_DIR / "train_embeddings.npy"
    )

    metadata_path = (
        INDEX_DIR / "ticket_metadata.csv"
    )

    with open(
        INDEX_DIR / "index_manifest.json",
        "r",
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    if manifest["embedding_model"] != MODEL_NAME:

        raise ValueError(
            "Embedding model mismatch"
        )

    if (
        file_hash(embedding_path)
        != manifest["embeddings_sha256"]
    ):

        raise ValueError(
            "Embedding file integrity check failed"
        )

    if (
        file_hash(metadata_path)
        != manifest["metadata_sha256"]
    ):

        raise ValueError(
            "Metadata file integrity check failed"
        )

    embeddings = np.load(
        embedding_path,
        allow_pickle=False
    )

    metadata = pd.read_csv(
        metadata_path
    )

    expected_shape = (
        len(metadata),
        EMBEDDING_DIMENSION
    )

    if embeddings.shape != expected_shape:

        raise ValueError(
            "Embedding and metadata shape mismatch"
        )

    if len(metadata) != manifest["number_of_tickets"]:

        raise ValueError(
            "Ticket count mismatch"
        )

    if embeddings.dtype != np.float32:

        raise ValueError(
            "Unexpected embedding data type"
        )

    if not np.isfinite(embeddings).all():

        raise ValueError(
            "Invalid embedding values"
        )

    if not np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
        atol=1e-5
    ):

        raise ValueError(
            "Embeddings are not normalized"
        )

    if not np.array_equal(
        metadata["ticket_id"].to_numpy(),
        np.arange(len(metadata))
    ):

        raise ValueError(
            "Metadata row alignment mismatch"
        )

    return embeddings, metadata, manifest


def search_similar_tickets(
    query: str,
    top_k: int = 5
) -> list[dict]:

    if not isinstance(query, str) or not query.strip():

        raise ValueError(
            "Query must be a non-empty string"
        )

    if type(top_k) is not int or top_k <= 0:

        raise ValueError(
            "top_k must be a positive integer"
        )

    embeddings, metadata, _ = load_semantic_index()

    query_embedding = generate_embedding(query)

    scores = cosine_similarity_matrix(
        query_embedding,
        embeddings,
        assume_normalized=True
    )[0]

    ranked_indices = np.argsort(
        -scores,
        kind="stable"
    )[:top_k]

    results = []

    for rank, index in enumerate(
        ranked_indices,
        start=1
    ):

        row = metadata.iloc[index]

        results.append({

            "rank": rank,

            "ticket_id": int(row["ticket_id"]),

            "instruction": str(row["instruction"]),

            "intent": str(row["intent"]),

            "category": str(row["category"]),

            "similarity": round(
                float(scores[index]),
                6
            )
        })

    return results