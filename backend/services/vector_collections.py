
from qdrant_client import models

from backend.services.qdrant_client import (
    get_qdrant_client
)

from backend.services.vector_schema import (
    COLLECTION_SCHEMAS
)


HNSW_M = 16
HNSW_EF_CONSTRUCT = 100
HNSW_SEARCH_EF = 128

FULL_SCAN_THRESHOLD = 10000
INDEXING_THRESHOLD = 10000


class CollectionCompatibilityError(RuntimeError):
    """Existing collection configuration is incompatible."""


def validate_collection(client, schema):

    info = client.get_collection(
        collection_name=schema.name
    )

    vector_config = info.config.params.vectors

    if not isinstance(
        vector_config,
        models.VectorParams
    ):
        raise CollectionCompatibilityError(
            f"{schema.name}: expected a single "
            "unnamed dense vector."
        )

    if vector_config.size != schema.vector_size:
        raise CollectionCompatibilityError(
            f"{schema.name}: incompatible vector size."
        )

    if vector_config.distance != models.Distance.COSINE:
        raise CollectionCompatibilityError(
            f"{schema.name}: incompatible distance metric."
        )

    return info


def ensure_payload_indexes(client, schema):

    info = validate_collection(
        client,
        schema
    )

    existing_indexes = info.payload_schema or {}

    created_indexes = []

    for field_name in schema.indexed_payload_fields:

        if field_name in existing_indexes:

            existing_type = (
                existing_indexes[field_name].data_type
            )

            if existing_type != models.PayloadSchemaType.KEYWORD:
                raise CollectionCompatibilityError(
                    f"{schema.name}: incompatible payload "
                    f"index type for {field_name}."
                )

            continue

        client.create_payload_index(
            collection_name=schema.name,
            field_name=field_name,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True
        )

        created_indexes.append(field_name)

    return created_indexes


def ensure_collection(schema, client=None):

    if client is None:
        client = get_qdrant_client()

    created = False

    if not client.collection_exists(
        collection_name=schema.name
    ):

        client.create_collection(

            collection_name=schema.name,

            vectors_config=models.VectorParams(
                size=schema.vector_size,
                distance=models.Distance.COSINE,
                on_disk=False
            ),

            hnsw_config=models.HnswConfigDiff(
                m=HNSW_M,
                ef_construct=HNSW_EF_CONSTRUCT,
                full_scan_threshold=FULL_SCAN_THRESHOLD,
                on_disk=False
            ),

            optimizers_config=models.OptimizersConfigDiff(
                indexing_threshold=INDEXING_THRESHOLD
            ),

            on_disk_payload=True
        )

        created = True

    validate_collection(client, schema)

    created_indexes = ensure_payload_indexes(
        client,
        schema
    )

    info = validate_collection(
        client,
        schema
    )

    return {
        "collection": schema.name,
        "created": created,
        "vector_size": schema.vector_size,
        "distance": schema.distance,
        "points_count": info.points_count,
        "created_payload_indexes": created_indexes,
        "payload_indexes": sorted(
            (info.payload_schema or {}).keys()
        ),
        "status": info.status.value
    }


def initialize_collections(client=None):

    if client is None:
        client = get_qdrant_client()

    results = []

    for schema in COLLECTION_SCHEMAS.values():

        result = ensure_collection(
            schema=schema,
            client=client
        )

        results.append(result)

    return results
