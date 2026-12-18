
import re
import hashlib

from uuid import uuid5, NAMESPACE_URL

from backend.services.embeddings import (
    load_embedding_model
)


MAX_BODY_TOKENS = 180

OVERLAP_TOKENS = 30


def get_tokenizer():

    return load_embedding_model().tokenizer


def count_tokens(
    text,
    tokenizer,
    add_special_tokens=False
):

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens,
            truncation=False,
            verbose=False
        )
    )


def build_embedding_text(title, heading, text):

    return f"{title}\n{heading}\n{text}"


def split_token_windows(
    text,
    tokenizer,
    max_tokens,
    overlap
):

    if not 0 <= overlap < max_tokens:
        raise ValueError("Invalid overlap.")

    encoding = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False
    )

    offsets = encoding["offset_mapping"]

    if not offsets:
        return []

    chunks = []

    start = 0

    while start < len(offsets):

        end = min(
            start + max_tokens,
            len(offsets)
        )

        while end > start:

            left = offsets[start][0]
            right = offsets[end - 1][1]

            chunk = text[left:right].strip()

            if count_tokens(
                chunk,
                tokenizer
            ) <= max_tokens:

                break

            end -= 1

        if end <= start:
            raise ValueError("Unable to split text.")

        chunks.append(chunk)

        if end == len(offsets):
            break

        start = max(
            start + 1,
            end - overlap
        )

    return chunks


def split_section(
    text,
    tokenizer,
    max_tokens=MAX_BODY_TOKENS,
    overlap=OVERLAP_TOKENS
):

    if not 0 <= overlap < max_tokens:
        raise ValueError("Invalid chunk configuration.")

    text = " ".join(text.split())

    if not text:
        return []

    if count_tokens(text, tokenizer) <= max_tokens:

        return [text]

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    chunks = []

    current = ""

    for sentence in sentences:

        sentence_tokens = count_tokens(
            sentence,
            tokenizer
        )

        if sentence_tokens > max_tokens:

            if current:

                chunks.append(current)
                current = ""

            chunks.extend(
                split_token_windows(
                    sentence,
                    tokenizer,
                    max_tokens,
                    overlap
                )
            )

            continue

        candidate = (
            f"{current} {sentence}".strip()
        )

        if count_tokens(
            candidate,
            tokenizer
        ) <= max_tokens:

            current = candidate

        else:

            if current:
                chunks.append(current)

            current = sentence

    if current:
        chunks.append(current)

    return chunks


def build_document_chunks(
    document,
    tokenizer=None,
    max_body_tokens=MAX_BODY_TOKENS,
    overlap=OVERLAP_TOKENS,
    max_sequence_length=256
):

    if tokenizer is None:
        tokenizer = get_tokenizer()

    chunks = []

    chunk_index = 0

    for section in document["sections"]:

        heading = section["heading"]

        prefix = build_embedding_text(
            document["title"],
            heading,
            ""
        )

        prefix_tokens = count_tokens(
            prefix,
            tokenizer,
            add_special_tokens=True
        )

        # Leave a small boundary-token safety margin.
        body_budget = min(
            max_body_tokens,
            max_sequence_length - prefix_tokens - 4
        )

        if body_budget <= 0:
            raise ValueError("Document heading is too long.")

        effective_overlap = min(
            overlap,
            body_budget - 1
        )

        bodies = split_section(
            section["text"],
            tokenizer,
            max_tokens=body_budget,
            overlap=effective_overlap
        )

        for body in bodies:

            embedding_text = build_embedding_text(
                document["title"],
                heading,
                body
            )

            token_count = count_tokens(
                embedding_text,
                tokenizer,
                add_special_tokens=True
            )

            if token_count > max_sequence_length:

                raise ValueError(
                    "Embedding input exceeds model limit."
                )

            chunk_id = (
                f"{document['document_id']}:"
                f"v{document['document_version']}:"
                f"{chunk_index:04d}"
            )

            content_hash = hashlib.sha256(
                embedding_text.encode("utf-8")
            ).hexdigest()

            point_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"supportiq:{chunk_id}:{content_hash}"
                )
            )

            chunks.append({

                "point_id": point_id,

                "document_id": document["document_id"],

                "chunk_id": chunk_id,

                "title": document["title"],

                "section": heading,

                "text": body,

                "embedding_text": embedding_text,

                "category": document["category"],

                "document_version": (
                    document["document_version"]
                ),

                "source": document["source"],

                "intents": document["intents"],

                "token_count": token_count,

                "content_sha256": content_hash
            })

            chunk_index += 1

    return chunks


def build_knowledge_chunks(documents):

    model = load_embedding_model()

    tokenizer = model.tokenizer

    chunks = []

    for document in documents:

        chunks.extend(
            build_document_chunks(
                document,
                tokenizer=tokenizer,
                max_sequence_length=(
                    model.max_seq_length
                )
            )
        )

    point_ids = [
        chunk["point_id"]
        for chunk in chunks
    ]

    if len(point_ids) != len(set(point_ids)):

        raise ValueError("Duplicate knowledge point IDs.")

    return chunks
