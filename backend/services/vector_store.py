
import numpy as np

from qdrant_client import models

from backend.services.qdrant_client import (
    get_qdrant_client
)

from backend.services.vector_schema import (
    get_collection_schema,
    validate_payload
)

from backend.services.vector_collections import (
    HNSW_SEARCH_EF
)


def validate_vector(vector, dimension):

    array = np.asarray(
        vector,
        dtype=np.float32
    )

    if array.shape != (dimension,):
        raise ValueError(
            f"Expected vector shape ({dimension},)."
        )

    if not np.isfinite(array).all():
        raise ValueError(
            "Vector contains non-finite values."
        )

    if not np.isclose(
        np.linalg.norm(array),
        1.0,
        atol=1e-5
    ):
        raise ValueError(
            "Vector must be L2-normalized."
        )

    return array.tolist()


def build_filter(filters=None):

    if filters is None:
        return None

    if not isinstance(filters, dict):
        raise TypeError(
            "Filters must be a dictionary."
        )

    conditions = []

    for field, value in filters.items():

        if not isinstance(field, str) or not field.strip():
            raise ValueError(
                "Invalid filter field."
            )

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                "Filter values must be non-empty strings."
            )

        conditions.append(

            models.FieldCondition(

                key=field,

                match=models.MatchValue(
                    value=value
                )
            )
        )

    if not conditions:
        return None

    return models.Filter(
        must=conditions
    )


def upsert_points(
    collection_name,
    points,
    client=None
):

    schema = get_collection_schema(
        collection_name
    )

    if client is None:
        client = get_qdrant_client()

    if not points:
        raise ValueError(
            "At least one point is required."
        )

    validated_points = []

    seen_ids = set()

    for point in points:

        point_id = point["id"]

        if type(point_id) is int:

            if not 0 <= point_id < 2**64:
                raise ValueError(
                    "Invalid integer point ID."
                )

        elif isinstance(point_id, str):

            from uuid import UUID

            point_id = str(UUID(point_id))

        else:
            raise ValueError(
                "Point ID must be an integer or UUID."
            )

        if point_id in seen_ids:
            raise ValueError(
                "Duplicate point ID in batch."
            )

        seen_ids.add(point_id)

        vector = validate_vector(
            point["vector"],
            schema.vector_size
        )

        payload = point["payload"]

        validate_payload(
            payload,
            schema
        )

        for field in schema.required_payload_fields:

            if not isinstance(payload[field], str):
                raise ValueError(
                    f"Payload field {field} must be a string."
                )

        validated_points.append(

            models.PointStruct(
                id=point_id,
                vector=vector,
                payload=payload
            )
        )

    result = client.upsert(

        collection_name=collection_name,

        points=validated_points,

        wait=True
    )

    if result.status != models.UpdateStatus.COMPLETED:
        raise RuntimeError(
            f"Upsert not completed: {result.status}"
        )

    return {
        "collection": collection_name,
        "submitted_points": len(validated_points),
        "status": result.status.value
    }


def retrieve_points(
    collection_name,
    point_ids,
    with_vectors=False,
    client=None
):

    get_collection_schema(collection_name)

    if client is None:
        client = get_qdrant_client()

    records = client.retrieve(

        collection_name=collection_name,

        ids=point_ids,

        with_payload=True,

        with_vectors=with_vectors
    )

    return [
        {
            "id": record.id,
            "payload": record.payload,
            "vector": record.vector
        }
        for record in records
    ]


def query_vectors(
    collection_name,
    query_vector,
    top_k=5,
    filters=None,
    exact=False,
    hnsw_ef=HNSW_SEARCH_EF,
    score_threshold=None,
    client=None
):

    schema = get_collection_schema(
        collection_name
    )

    if type(top_k) is not int or top_k <= 0:
        raise ValueError(
            "top_k must be a positive integer."
        )

    if type(hnsw_ef) is not int or hnsw_ef < top_k:
        raise ValueError(
            "hnsw_ef must be an integer >= top_k."
        )

    if score_threshold is not None:

        if not -1 <= score_threshold <= 1:
            raise ValueError(
                "Cosine threshold must be in [-1, 1]."
            )

    vector = validate_vector(
        query_vector,
        schema.vector_size
    )

    if filters is not None:

        if not isinstance(filters, dict):
            raise TypeError(
                "Filters must be a dictionary."
            )

        unknown_fields = (
            set(filters)
            - set(schema.indexed_payload_fields)
        )

        if unknown_fields:
            raise ValueError(
                f"Unsupported filters: {unknown_fields}"
            )

    query_filter = build_filter(filters)

    if client is None:
        client = get_qdrant_client()

    response = client.query_points(

        collection_name=collection_name,

        query=vector,

        query_filter=query_filter,

        search_params=models.SearchParams(
            exact=exact,
            hnsw_ef=hnsw_ef
        ),

        limit=top_k,

        score_threshold=score_threshold,

        with_payload=True,

        with_vectors=False
    )

    return [

        {
            "rank": rank,
            "id": point.id,
            "score": float(point.score),
            "payload": point.payload
        }

        for rank, point in enumerate(
            response.points,
            start=1
        )
    ]


def count_points(
    collection_name,
    filters=None,
    client=None
):

    schema = get_collection_schema(
        collection_name
    )

    if filters is not None:

        if not isinstance(filters, dict):
            raise TypeError(
                "Filters must be a dictionary."
            )

        if set(filters) - set(schema.indexed_payload_fields):
            raise ValueError(
                "Unsupported filter fields."
            )

    if client is None:
        client = get_qdrant_client()

    result = client.count(

        collection_name=collection_name,

        count_filter=build_filter(filters),

        exact=True
    )

    return result.count


def delete_points(
    collection_name,
    point_ids,
    client=None
):

    get_collection_schema(collection_name)

    if not point_ids:
        raise ValueError(
            "Point IDs cannot be empty."
        )

    if client is None:
        client = get_qdrant_client()

    result = client.delete(

        collection_name=collection_name,

        points_selector=models.PointIdsList(
            points=point_ids
        ),

        wait=True
    )

    if result.status != models.UpdateStatus.COMPLETED:
        raise RuntimeError(
            "Point deletion was not completed."
        )

    return {
        "collection": collection_name,
        "submitted_ids": len(point_ids),
        "status": result.status.value
    }
