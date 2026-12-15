
import numpy as np

from backend.services.vector_schema import (

    TICKET_COLLECTION,

    validate_payload
)


def build_ticket_point(
    embedding,
    metadata_row
):

    vector = np.asarray(
        embedding,
        dtype=np.float32
    )

    if vector.shape != (
        TICKET_COLLECTION.vector_size,
    ):

        raise ValueError(
            "Invalid embedding dimension"
        )

    if not np.isfinite(vector).all():

        raise ValueError(
            "Embedding contains invalid values"
        )

    if not np.isclose(
        np.linalg.norm(vector),
        1.0,
        atol=1e-5
    ):

        raise ValueError(
            "Embedding must be normalized"
        )

    point_id = int(
        metadata_row["ticket_id"]
    )

    if point_id < 0 or point_id >= 2**64:

        raise ValueError(
            "Point ID must be an unsigned 64-bit integer"
        )

    payload = {

        "instruction": metadata_row["instruction"],

        "intent": metadata_row["intent"],

        "category": metadata_row["category"],

        "source": "bitext_training"
    }

    validate_payload(

        payload,

        TICKET_COLLECTION
    )

    if any(
        not isinstance(value, str)
        for value in payload.values()
    ):

        raise ValueError(
            "Ticket payload values must be strings"
        )

    return {

        "id": point_id,

        "vector": vector.tolist(),

        "payload": payload
    }


def iter_ticket_points(
    embeddings,
    metadata
):

    if len(embeddings) != len(metadata):

        raise ValueError(
            "Embeddings and metadata must align"
        )

    if not metadata["ticket_id"].is_unique:

        raise ValueError(
            "Duplicate point IDs detected"
        )

    for index in range(len(metadata)):

        yield build_ticket_point(

            embedding=embeddings[index],

            metadata_row=metadata.iloc[index]
        )
