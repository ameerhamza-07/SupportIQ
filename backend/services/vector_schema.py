
from dataclasses import dataclass, asdict

from backend.services.embeddings import (
    MODEL_NAME,
    EMBEDDING_DIMENSION
)


@dataclass(frozen=True)
class CollectionSchema:

    name: str

    vector_size: int

    distance: str

    embedding_model: str

    schema_version: str

    required_payload_fields: tuple[str, ...]

    indexed_payload_fields: tuple[str, ...]


TICKET_COLLECTION = CollectionSchema(

    name="supportiq_tickets",

    vector_size=EMBEDDING_DIMENSION,

    distance="Cosine",

    embedding_model=MODEL_NAME,

    schema_version="1.0.0",

    required_payload_fields=(

        "instruction",

        "intent",

        "category",

        "source"
    ),

    indexed_payload_fields=(

        "intent",

        "category"
    )
)


KNOWLEDGE_COLLECTION = CollectionSchema(

    name="supportiq_knowledge_base",

    vector_size=EMBEDDING_DIMENSION,

    distance="Cosine",

    embedding_model=MODEL_NAME,

    schema_version="1.0.0",

    required_payload_fields=(

        "document_id",

        "chunk_id",

        "title",

        "text",

        "category",

        "document_version",

        "source"
    ),

    indexed_payload_fields=(

        "document_id",

        "category",

        "document_version"
    )
)


COLLECTION_SCHEMAS = {

    TICKET_COLLECTION.name: TICKET_COLLECTION,

    KNOWLEDGE_COLLECTION.name: KNOWLEDGE_COLLECTION
}


def get_collection_schema(name: str):

    if name not in COLLECTION_SCHEMAS:

        raise ValueError(
            f"Unknown collection: {name}"
        )

    return COLLECTION_SCHEMAS[name]


def validate_payload(
    payload: dict,
    schema: CollectionSchema
):

    if not isinstance(payload, dict):

        raise TypeError(
            "Payload must be a dictionary"
        )

    missing_fields = [

        field

        for field in schema.required_payload_fields

        if field not in payload
    ]

    if missing_fields:

        raise ValueError(
            f"Missing payload fields: {missing_fields}"
        )

    for field in schema.required_payload_fields:

        value = payload[field]

        if value is None:

            raise ValueError(
                f"Payload field cannot be None: {field}"
            )

        if isinstance(value, str) and not value.strip():

            raise ValueError(
                f"Empty payload field: {field}"
            )

    return True


def export_collection_schemas():

    return {

        name: asdict(schema)

        for name, schema in COLLECTION_SCHEMAS.items()
    }
