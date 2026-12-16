
import numpy as np
import pytest

from qdrant_client import QdrantClient
from qdrant_client import models

from backend.services.vector_schema import (
    TICKET_COLLECTION
)

from backend.services.vector_collections import (
    validate_collection,
    CollectionCompatibilityError
)

from backend.services.vector_store import (
    validate_vector,
    build_filter,
    upsert_points,
    retrieve_points,
    query_vectors,
    count_points,
    delete_points
)


COLLECTION = TICKET_COLLECTION.name


@pytest.fixture
def local_client():

    client = QdrantClient(":memory:")

    client.create_collection(

        collection_name=COLLECTION,

        vectors_config=models.VectorParams(

            size=384,

            distance=models.Distance.COSINE
        )
    )

    yield client

    client.close()


@pytest.fixture
def sample_vector():

    vector = np.zeros(
        384,
        dtype=np.float32
    )

    vector[0] = 1.0

    return vector


@pytest.fixture
def sample_point(sample_vector):

    return {

        "id": 1,

        "vector": sample_vector.tolist(),

        "payload": {

            "instruction": "Track my order",

            "intent": "track_order",

            "category": "ORDER",

            "source": "test"
        }
    }


def test_collection_compatibility(local_client):

    info = validate_collection(
        local_client,
        TICKET_COLLECTION
    )

    assert info.config.params.vectors.size == 384


def test_incompatible_collection():

    client = QdrantClient(":memory:")

    try:

        client.create_collection(

            collection_name=COLLECTION,

            vectors_config=models.VectorParams(
                size=128,
                distance=models.Distance.COSINE
            )
        )

        with pytest.raises(
            CollectionCompatibilityError
        ):

            validate_collection(
                client,
                TICKET_COLLECTION
            )

    finally:

        client.close()


def test_valid_vector(sample_vector):

    result = validate_vector(
        sample_vector,
        384
    )

    assert len(result) == 384


def test_invalid_dimension():

    with pytest.raises(ValueError):

        validate_vector(
            np.ones(128),
            384
        )


def test_non_normalized_vector():

    with pytest.raises(ValueError):

        validate_vector(
            np.ones(384),
            384
        )


def test_non_finite_vector(sample_vector):

    sample_vector[0] = np.nan

    with pytest.raises(ValueError):

        validate_vector(
            sample_vector,
            384
        )


def test_empty_filter():

    assert build_filter({}) is None


def test_multiple_filters():

    result = build_filter({

        "category": "ORDER",

        "intent": "track_order"
    })

    assert len(result.must) == 2


def test_invalid_filter():

    with pytest.raises(ValueError):

        build_filter({
            "category": ""
        })


def test_upsert(local_client, sample_point):

    result = upsert_points(

        COLLECTION,

        [sample_point],

        client=local_client
    )

    assert result["status"] == "completed"

    assert count_points(
        COLLECTION,
        client=local_client
    ) == 1


def test_idempotent_upsert(
    local_client,
    sample_point
):

    for _ in range(2):

        upsert_points(

            COLLECTION,

            [sample_point],

            client=local_client
        )

    assert count_points(

        COLLECTION,

        client=local_client

    ) == 1


def test_duplicate_batch_ids(
    local_client,
    sample_point
):

    with pytest.raises(ValueError):

        upsert_points(

            COLLECTION,

            [sample_point, sample_point],

            client=local_client
        )


def test_invalid_payload(
    local_client,
    sample_point
):

    del sample_point["payload"]["intent"]

    with pytest.raises(ValueError):

        upsert_points(

            COLLECTION,

            [sample_point],

            client=local_client
        )


def test_retrieve(
    local_client,
    sample_point
):

    upsert_points(

        COLLECTION,

        [sample_point],

        client=local_client
    )

    records = retrieve_points(

        COLLECTION,

        [1],

        with_vectors=True,

        client=local_client
    )

    assert len(records) == 1

    assert records[0]["id"] == 1

    assert len(records[0]["vector"]) == 384


def test_exact_query(
    local_client,
    sample_point,
    sample_vector
):

    upsert_points(

        COLLECTION,

        [sample_point],

        client=local_client
    )

    results = query_vectors(

        COLLECTION,

        sample_vector,

        exact=True,

        client=local_client
    )

    assert results[0]["id"] == 1

    assert results[0]["score"] == pytest.approx(
        1.0,
        abs=1e-6
    )


def test_filtered_query(
    local_client,
    sample_point,
    sample_vector
):

    upsert_points(

        COLLECTION,

        [sample_point],

        client=local_client
    )

    results = query_vectors(

        COLLECTION,

        sample_vector,

        filters={
            "category": "REFUND"
        },

        exact=True,

        client=local_client
    )

    assert results == []


def test_unsupported_filter(
    local_client,
    sample_vector
):

    with pytest.raises(ValueError):

        query_vectors(

            COLLECTION,

            sample_vector,

            filters={
                "unknown_field": "value"
            },

            client=local_client
        )


def test_score_threshold(
    local_client,
    sample_point,
    sample_vector
):

    upsert_points(

        COLLECTION,

        [sample_point],

        client=local_client
    )

    results = query_vectors(

        COLLECTION,

        -sample_vector,

        score_threshold=0.5,

        exact=True,

        client=local_client
    )

    assert results == []


def test_invalid_top_k(
    local_client,
    sample_vector
):

    with pytest.raises(ValueError):

        query_vectors(

            COLLECTION,

            sample_vector,

            top_k=0,

            client=local_client
        )


def test_filtered_count(
    local_client,
    sample_point
):

    upsert_points(

        COLLECTION,

        [sample_point],

        client=local_client
    )

    assert count_points(

        COLLECTION,

        filters={
            "category": "ORDER"
        },

        client=local_client

    ) == 1


def test_delete(
    local_client,
    sample_point
):

    upsert_points(

        COLLECTION,

        [sample_point],

        client=local_client
    )

    delete_points(

        COLLECTION,

        [1],

        client=local_client
    )

    assert count_points(

        COLLECTION,

        client=local_client

    ) == 0
