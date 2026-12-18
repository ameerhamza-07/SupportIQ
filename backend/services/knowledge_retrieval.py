
import json
import hashlib

from pathlib import Path
from functools import lru_cache

from backend.services.embeddings import (
    MODEL_NAME,
    generate_embedding
)

from backend.services.vector_schema import (
    KNOWLEDGE_COLLECTION
)

from backend.services.vector_store import (
    query_vectors
)

from backend.services.lexical_search import (
    BM25Index
)

from backend.services.rank_fusion import (
    reciprocal_rank_fusion
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INDEX_DIR = (
    PROJECT_ROOT / "models" / "knowledge_index"
)

DOCUMENT_VERSION = "1.0.0"

DEFAULT_TOP_K = 3

DEFAULT_CANDIDATE_K = 10

RRF_CONSTANT = 60

ALLOWED_FILTERS = {
    "document_id",
    "category",
    "document_version"
}


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


@lru_cache(maxsize=1)
def load_lexical_index():

    manifest_path = (
        INDEX_DIR / "index_manifest.json"
    )

    chunks_path = (
        INDEX_DIR / "knowledge_chunks.json"
    )

    source_manifest_path = (

        PROJECT_ROOT

        / "knowledge_base"

        / "manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if manifest["embedding_model"] != MODEL_NAME:

        raise ValueError(
            "Knowledge embedding model mismatch."
        )

    if file_hash(chunks_path) != (
        manifest["chunks_sha256"]
    ):

        raise ValueError(
            "Knowledge chunk fingerprint mismatch."
        )

    if file_hash(source_manifest_path) != (
        manifest["source_manifest_sha256"]
    ):

        raise ValueError(
            "Knowledge source manifest mismatch."
        )

    chunks = json.loads(
        chunks_path.read_text(
            encoding="utf-8"
        )
    )

    if len(chunks) != manifest["chunk_count"]:
        raise ValueError("Knowledge chunk count mismatch.")

    point_ids = [
        chunk["point_id"]
        for chunk in chunks
    ]

    if len(point_ids) != len(set(point_ids)):
        raise ValueError("Duplicate knowledge point IDs.")

    lexical_index = BM25Index(

        [
            chunk["embedding_text"]
            for chunk in chunks
        ],

        k1=1.5,

        b=0.75
    )

    return lexical_index, chunks, manifest


def prepare_filters(filters=None):

    if filters is not None and not isinstance(
        filters, dict
    ):
        raise TypeError("Filters must be a dictionary.")

    filters = dict(filters or {})

    for field, value in filters.items():

        if field not in ALLOWED_FILTERS:

            raise ValueError(
                f"Unsupported filter: {field}"
            )

        if not isinstance(value, str) or not value.strip():

            raise ValueError(
                f"Invalid filter value: {field}"
            )

    if filters.get(
        "document_version",
        DOCUMENT_VERSION
    ) != DOCUMENT_VERSION:

        raise ValueError(
            "Unsupported document version."
        )

    filters["document_version"] = DOCUMENT_VERSION

    return filters


def retrieve_lexical(
    query,
    top_k=5,
    filters=None
):

    filters = prepare_filters(filters)

    lexical_index, chunks, _ = (
        load_lexical_index()
    )

    eligible_indices = [

        index

        for index, chunk in enumerate(chunks)

        if all(

            chunk.get(field) == value

            for field, value in filters.items()
        )
    ]

    matches = lexical_index.search(

        query,

        top_k=top_k,

        eligible_indices=eligible_indices
    )

    results = []

    for match in matches:

        chunk = chunks[match["index"]]

        payload = {

            key: value

            for key, value in chunk.items()

            if key != "point_id"
        }

        results.append({

            "id": chunk["point_id"],

            "rank": match["rank"],

            "score": match["score"],

            "score_type": "bm25",

            "payload": payload
        })

    return results


def retrieve_dense(
    query,
    top_k=5,
    filters=None,
    query_embedding=None,
    client=None
):

    filters = prepare_filters(filters)

    if query_embedding is None:

        query_embedding = generate_embedding(
            query
        )

    results = query_vectors(

        collection_name=KNOWLEDGE_COLLECTION.name,

        query_vector=query_embedding,

        top_k=top_k,

        filters=filters,

        exact=True,

        client=client
    )

    return [

        {
            **result,
            "score_type": "cosine"
        }

        for result in results
    ]


def retrieve_knowledge(
    query,
    mode="dense",
    top_k=DEFAULT_TOP_K,
    candidate_k=DEFAULT_CANDIDATE_K,
    filters=None,
    query_embedding=None,
    client=None
):

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if mode not in {
        "dense",
        "lexical",
        "hybrid"
    }:

        raise ValueError("Invalid retrieval mode.")

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("Invalid top_k.")

    if type(candidate_k) is not int or candidate_k < top_k:
        raise ValueError("Invalid candidate_k.")

    filters = prepare_filters(filters)

    if mode == "dense":

        return retrieve_dense(

            query,

            top_k=top_k,

            filters=filters,

            query_embedding=query_embedding,

            client=client
        )

    if mode == "lexical":

        return retrieve_lexical(

            query,

            top_k=top_k,

            filters=filters
        )

    dense_results = retrieve_dense(

        query,

        top_k=candidate_k,

        filters=filters,

        query_embedding=query_embedding,

        client=client
    )

    lexical_results = retrieve_lexical(

        query,

        top_k=candidate_k,

        filters=filters
    )

    return reciprocal_rank_fusion(

        {
            "dense": dense_results,
            "lexical": lexical_results
        },

        top_k=top_k,

        rank_constant=RRF_CONSTANT
    )
