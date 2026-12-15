
import json
import pytest
import numpy as np
import pandas as pd

from backend.services.vector_schema import (

    TICKET_COLLECTION,

    KNOWLEDGE_COLLECTION,

    get_collection_schema,

    validate_payload,

    export_collection_schemas
)

from backend.services.vector_points import (

    build_ticket_point,

    iter_ticket_points
)


@pytest.fixture
def sample_vector():

    vector = np.ones(
        384,
        dtype=np.float32
    )

    return vector / np.linalg.norm(vector)


@pytest.fixture
def sample_metadata():

    return {

        "ticket_id": 0,

        "instruction": "Track my order",

        "intent": "track_order",

        "category": "ORDER"
    }


def test_ticket_collection():

    assert TICKET_COLLECTION.vector_size == 384

    assert TICKET_COLLECTION.distance == "Cosine"


def test_knowledge_collection():

    assert KNOWLEDGE_COLLECTION.vector_size == 384

    assert "text" in (
        KNOWLEDGE_COLLECTION.required_payload_fields
    )


def test_collection_lookup():

    schema = get_collection_schema(
        "supportiq_tickets"
    )

    assert schema == TICKET_COLLECTION


def test_invalid_collection():

    with pytest.raises(ValueError):

        get_collection_schema("unknown")


def test_schema_serialization():

    result = export_collection_schemas()

    assert isinstance(
        json.dumps(result),
        str
    )


def test_valid_ticket_point(
    sample_vector,
    sample_metadata
):

    point = build_ticket_point(

        sample_vector,

        sample_metadata
    )

    assert point["id"] == 0

    assert len(point["vector"]) == 384

    assert point["payload"]["intent"] == (
        "track_order"
    )


def test_point_serialization(
    sample_vector,
    sample_metadata
):

    point = build_ticket_point(

        sample_vector,

        sample_metadata
    )

    assert isinstance(

        json.dumps(
            point,
            allow_nan=False
        ),

        str
    )


def test_invalid_dimension(
    sample_metadata
):

    with pytest.raises(ValueError):

        build_ticket_point(

            np.ones(100),

            sample_metadata
        )


def test_non_finite_vector(
    sample_vector,
    sample_metadata
):

    sample_vector[0] = np.nan

    with pytest.raises(ValueError):

        build_ticket_point(

            sample_vector,

            sample_metadata
        )


def test_non_normalized_vector(
    sample_metadata
):

    with pytest.raises(ValueError):

        build_ticket_point(

            np.ones(384),

            sample_metadata
        )


def test_missing_payload_field():

    with pytest.raises(ValueError):

        validate_payload(

            {"instruction": "Track my order"},

            TICKET_COLLECTION
        )


def test_empty_payload_field(
    sample_vector,
    sample_metadata
):

    sample_metadata["instruction"] = ""

    with pytest.raises(ValueError):

        build_ticket_point(

            sample_vector,

            sample_metadata
        )


def test_point_generator(
    sample_vector,
    sample_metadata
):

    embeddings = np.vstack([

        sample_vector,

        sample_vector
    ])

    metadata = pd.DataFrame([

        sample_metadata,

        {
            **sample_metadata,
            "ticket_id": 1
        }
    ])

    points = list(

        iter_ticket_points(

            embeddings,

            metadata
        )
    )

    assert len(points) == 2

    assert points[1]["id"] == 1


def test_misaligned_data(
    sample_vector
):

    embeddings = np.vstack([

        sample_vector,

        sample_vector
    ])

    metadata = pd.DataFrame({

        "ticket_id": [0]
    })

    with pytest.raises(ValueError):

        list(

            iter_ticket_points(

                embeddings,

                metadata
            )
        )


def test_duplicate_point_ids(
    sample_vector,
    sample_metadata
):

    embeddings = np.vstack([

        sample_vector,

        sample_vector
    ])

    metadata = pd.DataFrame([

        sample_metadata,

        sample_metadata
    ])

    with pytest.raises(ValueError):

        list(

            iter_ticket_points(

                embeddings,

                metadata
            )
        )
