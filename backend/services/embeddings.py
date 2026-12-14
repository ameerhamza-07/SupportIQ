from functools import lru_cache

import numpy as np

from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDING_DIMENSION = 384

BATCH_SIZE = 32


@lru_cache(maxsize=1)
def load_embedding_model():

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    return model


def generate_embeddings(
    texts: list[str],
    batch_size: int = BATCH_SIZE,
    show_progress: bool = False
) -> np.ndarray:

    if not isinstance(texts, list):
        raise TypeError("texts must be a list of strings")

    if not texts:
        return np.empty(
            (0, EMBEDDING_DIMENSION),
            dtype=np.float32
        )

    if any(
        not isinstance(text, str) or not text.strip()
        for text in texts
    ):
        raise ValueError(
            "All input texts must be non-empty strings"
        )

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=show_progress
    )

    return np.asarray(
        embeddings,
        dtype=np.float32
    )


def generate_embedding(text: str) -> np.ndarray:

    return generate_embeddings([text])[0]