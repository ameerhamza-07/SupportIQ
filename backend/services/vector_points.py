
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
    
from uuid import UUID

from backend.services.vector_schema import (
    KNOWLEDGE_COLLECTION
)


def build_knowledge_point(embedding, chunk):

    vector = np.asarray(
        embedding,
        dtype=np.float32
    )

    if vector.shape != (
        KNOWLEDGE_COLLECTION.vector_size,
    ):

        raise ValueError(
            "Invalid knowledge vector dimension."
        )

    if not np.isfinite(vector).all():

        raise ValueError(
            "Knowledge vector contains invalid values."
        )

    if not np.isclose(
        np.linalg.norm(vector),
        1.0,
        atol=1e-5
    ):

        raise ValueError(
            "Knowledge vector must be normalized."
        )

    point_id = str(
        UUID(chunk["point_id"])
    )

    payload = {

        "document_id": chunk["document_id"],

        "chunk_id": chunk["chunk_id"],

        "title": chunk["title"],

        "section": chunk["section"],

        "text": chunk["text"],

        "embedding_text": chunk["embedding_text"],

        "category": chunk["category"],

        "document_version": (
            chunk["document_version"]
        ),

        "source": chunk["source"],

        "intents": chunk["intents"],

        "token_count": chunk["token_count"],

        "content_sha256": (
            chunk["content_sha256"]
        )
    }

    validate_payload(
        payload,
        KNOWLEDGE_COLLECTION
    )

    return {
        "id": point_id,
        "vector": vector.tolist(),
        "payload": payload
    }


def iter_knowledge_points(
    embeddings,
    chunks
):

    if len(embeddings) != len(chunks):

        raise ValueError(
            "Knowledge embeddings and chunks "
            "are not aligned."
        )

    for index, chunk in enumerate(chunks):

        yield build_knowledge_point(
            embeddings[index],
            chunk
        )
    
