import numpy as np
import pytest

from backend.services.embeddings import (
    generate_embedding,
    generate_embeddings,
    load_embedding_model,
    EMBEDDING_DIMENSION
)


def test_single_embedding():

    embedding = generate_embedding(
        "Where is my order?"
    )

    assert embedding.shape == (
        EMBEDDING_DIMENSION,
    )

    assert embedding.dtype == np.float32

    assert np.isfinite(embedding).all()


def test_batch_embeddings():

    texts = [
        "Track my order.",
        "I want a refund.",
        "Reset my password."
    ]

    embeddings = generate_embeddings(texts)

    assert embeddings.shape == (
        3,
        EMBEDDING_DIMENSION
    )


def test_embedding_normalization():

    embedding = generate_embedding(
        "Please cancel my order."
    )

    assert np.isclose(
        np.linalg.norm(embedding),
        1.0,
        atol=1e-5
    )


def test_empty_batch():

    embeddings = generate_embeddings([])

    assert embeddings.shape == (
        0,
        EMBEDDING_DIMENSION
    )


@pytest.mark.parametrize(
    "text",
    ["", "   ", None]
)
def test_invalid_input(text):

    with pytest.raises(ValueError):

        generate_embedding(text)


def test_invalid_batch_type():

    with pytest.raises(TypeError):

        generate_embeddings("Track my order")


def test_model_caching():

    model1 = load_embedding_model()

    model2 = load_embedding_model()

    assert model1 is model2