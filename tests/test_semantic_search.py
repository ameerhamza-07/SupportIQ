import numpy as np
import pytest

from backend.services.semantic_search import (
    load_semantic_index,
    search_similar_tickets
)


def test_index_loading():

    embeddings, metadata, manifest = (
        load_semantic_index()
    )

    assert embeddings.shape == (
        len(metadata),
        384
    )

    assert len(metadata) == 16879

    assert metadata["intent"].nunique() == 27

    assert manifest["normalized"] is True


def test_search_result_count():

    results = search_similar_tickets(
        "Where is my order?",
        top_k=5
    )

    assert len(results) == 5


def test_result_fields():

    result = search_similar_tickets(
        "I want a refund.",
        top_k=1
    )[0]

    required_fields = {

        "rank",
        "ticket_id",
        "instruction",
        "intent",
        "category",
        "similarity"
    }

    assert required_fields.issubset(result)


def test_similarity_order():

    results = search_similar_tickets(
        "Reset my password.",
        top_k=5
    )

    scores = [
        result["similarity"]
        for result in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )

    assert all(
        -1 <= score <= 1
        for score in scores
    )


def test_unique_ticket_ids():

    results = search_similar_tickets(
        "Track my parcel.",
        top_k=10
    )

    ids = [
        result["ticket_id"]
        for result in results
    ]

    assert len(ids) == len(set(ids))


@pytest.mark.parametrize(
    "query",
    ["", "   ", None]
)
def test_invalid_query(query):

    with pytest.raises(ValueError):

        search_similar_tickets(query)


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 2.5, True]
)
def test_invalid_top_k(top_k):

    with pytest.raises(ValueError):

        search_similar_tickets(
            "Track my order.",
            top_k=top_k
        )


def test_index_caching():

    first = load_semantic_index()

    second = load_semantic_index()

    assert first is second