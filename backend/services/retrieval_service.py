
import logging

from time import perf_counter

from backend.services.embeddings import (
    generate_embedding
)

from backend.services.qdrant_client import (
    get_qdrant_client
)

from backend.services.vector_schema import (
    TICKET_COLLECTION,
    KNOWLEDGE_COLLECTION
)

from backend.services.vector_store import (
    query_vectors
)

from backend.services.vector_ingestion import (
    retry_operation
)

from backend.services.retrieval_config import (
    DEFAULT_RETRIEVAL_CONFIG
)

from backend.services.evidence import (
    format_knowledge_evidence,
    build_evidence_context,
    build_source_references
)


logger = logging.getLogger(__name__)


def validate_query(
    query,
    config=DEFAULT_RETRIEVAL_CONFIG
):

    if not isinstance(query, str):
        raise ValueError(
            "Query must be a string."
        )

    query = query.strip()

    if not query:
        raise ValueError(
            "Query cannot be empty."
        )

    if len(query) > config.max_query_characters:
        raise ValueError(
            "Query exceeds maximum length."
        )

    return query


def execute_vector_query(
    collection_name,
    query_embedding,
    top_k,
    filters,
    client,
    config
):

    return retry_operation(

        lambda: query_vectors(

            collection_name=collection_name,

            query_vector=query_embedding,

            top_k=top_k,

            filters=filters,

            exact=config.exact_search,

            client=client

        ),

        max_attempts=config.max_attempts,

        base_delay=config.base_retry_delay,

        max_delay=config.max_retry_delay

    )


def retrieve_policy_evidence(
    query_embedding,
    client,
    config=DEFAULT_RETRIEVAL_CONFIG
):

    results = execute_vector_query(

        collection_name=KNOWLEDGE_COLLECTION.name,

        query_embedding=query_embedding,

        top_k=config.candidate_pool_size,

        filters={
            "document_version":
                config.document_version
        },

        client=client,

        config=config

    )

    evidence = format_knowledge_evidence(

        results,

        active_version=config.document_version

    )

    selected = evidence[:config.context_size]

    return {

        "candidate_count": len(results),

        "context_count": len(selected),

        "maximum_similarity": (
            float(results[0]["score"])
            if results
            else None
        ),

        "evidence": selected,

        "context": build_evidence_context(
            selected
        ),

        "sources": build_source_references(
            selected
        )

    }


def retrieve_ticket_examples(
    query_embedding,
    client,
    filters=None,
    config=DEFAULT_RETRIEVAL_CONFIG
):

    results = execute_vector_query(

        collection_name=TICKET_COLLECTION.name,

        query_embedding=query_embedding,

        top_k=config.similar_ticket_count,

        filters=filters,

        client=client,

        config=config

    )

    examples = []

    for result in results:

        payload = result["payload"]

        examples.append({

            "rank": result["rank"],

            "ticket_id": result["id"],

            "instruction": payload["instruction"],

            "intent": payload["intent"],

            "category": payload["category"],

            "source": payload["source"],

            "similarity": round(
                float(result["score"]),
                6
            ),

            "authoritative_evidence": False

        })

    return examples


def retrieve_support_context(
    query,
    include_similar_tickets=True,
    ticket_filters=None,
    config=DEFAULT_RETRIEVAL_CONFIG,
    client=None
):

    query = validate_query(
        query,
        config
    )

    start = perf_counter()

    result = {

        "query": query,

        "status": "ok",

        "retrieval_mode": config.mode,

        "exact_search": config.exact_search,

        "document_version": (
            config.document_version
        ),

        "candidate_count": 0,

        "context_count": 0,

        "maximum_similarity": None,

        "evidence": [],

        "context": "",

        "sources": [],

        "similar_tickets": [],

        "knowledge_status": "pending",

        "ticket_status": (
            "pending"
            if include_similar_tickets
            else "skipped"
        ),

        "evidence_sufficiency": "not_evaluated",

        "requires_human_review": False,

        "review_reasons": [],

        "warnings": [],

        "latency_ms": {}

    }

    try:

        embedding_start = perf_counter()

        query_embedding = generate_embedding(
            query
        )

        result["latency_ms"]["embedding"] = round(

            (perf_counter() - embedding_start)
            * 1000,

            4

        )

    except Exception as error:

        logger.error(
            "Embedding service failed: %s",
            type(error).__name__
        )

        result["status"] = "unavailable"

        result["knowledge_status"] = "unavailable"

        if include_similar_tickets:
            result["ticket_status"] = "unavailable"

        result["requires_human_review"] = True

        result["review_reasons"].append(
            "embedding_service_error"
        )

        result["latency_ms"]["total"] = round(
            (perf_counter() - start) * 1000,
            4
        )

        return result

    try:

        if client is None:
            client = get_qdrant_client()

    except Exception as error:

        logger.error(
            "Vector client unavailable: %s",
            type(error).__name__
        )

        result["status"] = "unavailable"

        result["knowledge_status"] = "unavailable"

        if include_similar_tickets:
            result["ticket_status"] = "unavailable"

        result["requires_human_review"] = True

        result["review_reasons"].append(
            "vector_database_unavailable"
        )

        result["latency_ms"]["total"] = round(
            (perf_counter() - start) * 1000,
            4
        )

        return result

    knowledge_start = perf_counter()

    try:

        knowledge = retrieve_policy_evidence(

            query_embedding,

            client=client,

            config=config

        )

        result.update(knowledge)

        if result["context_count"] == 0:

            result["knowledge_status"] = "empty"

            result["requires_human_review"] = True

            result["review_reasons"].append(
                "no_policy_evidence"
            )

        else:

            result["knowledge_status"] = "retrieved"

    except Exception as error:

        logger.error(
            "Knowledge retrieval failed: %s",
            type(error).__name__
        )

        result["knowledge_status"] = "unavailable"

        result["requires_human_review"] = True

        result["review_reasons"].append(
            "knowledge_retrieval_error"
        )

    finally:

        result["latency_ms"]["knowledge"] = round(

            (perf_counter() - knowledge_start)
            * 1000,

            4

        )

    if include_similar_tickets:

        ticket_start = perf_counter()

        try:

            result["similar_tickets"] = (
                retrieve_ticket_examples(

                    query_embedding,

                    client=client,

                    filters=ticket_filters,

                    config=config

                )
            )

            result["ticket_status"] = (

                "retrieved"

                if result["similar_tickets"]

                else "empty"

            )

        except Exception as error:

            logger.error(
                "Ticket retrieval failed: %s",
                type(error).__name__
            )

            result["ticket_status"] = "unavailable"

            result["warnings"].append(
                "similar_ticket_retrieval_error"
            )

        finally:

            result["latency_ms"]["tickets"] = round(

                (perf_counter() - ticket_start)
                * 1000,

                4

            )

    if result["knowledge_status"] == "unavailable":

        result["status"] = (

            "partial"

            if result["similar_tickets"]

            else "unavailable"

        )

    elif result["knowledge_status"] == "empty":

        result["status"] = "no_evidence"

    elif result["ticket_status"] == "unavailable":

        result["status"] = "partial"

    result["latency_ms"]["total"] = round(

        (perf_counter() - start) * 1000,

        4

    )

    return result
