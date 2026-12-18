
import re
import math

from collections import Counter

import numpy as np


TOKEN_PATTERN = re.compile(r"\b\w+\b")


def tokenize(text):

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    return TOKEN_PATTERN.findall(
        text.lower()
    )


class BM25Index:

    def __init__(
        self,
        documents,
        k1=1.5,
        b=0.75
    ):

        if not documents:
            raise ValueError("Empty document corpus.")

        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Invalid BM25 parameters.")

        self.k1 = k1
        self.b = b

        self.documents = list(documents)

        self.tokenized_documents = [
            tokenize(document)
            for document in self.documents
        ]

        self.term_frequencies = [
            Counter(tokens)
            for tokens in self.tokenized_documents
        ]

        self.document_lengths = np.asarray(
            [
                len(tokens)
                for tokens in self.tokenized_documents
            ],
            dtype=np.float64
        )

        self.average_document_length = float(
            self.document_lengths.mean()
        )

        if self.average_document_length == 0:
            raise ValueError("Corpus has no valid tokens.")

        self.document_frequency = Counter()

        for tokens in self.tokenized_documents:

            self.document_frequency.update(
                set(tokens)
            )

        self.number_of_documents = len(
            self.documents
        )

        self.idf = {

            term: math.log(
                1 + (
                    self.number_of_documents
                    - frequency + 0.5
                ) / (frequency + 0.5)
            )

            for term, frequency in
            self.document_frequency.items()
        }

        self.length_normalization = (

            1 - self.b

            + self.b * (
                self.document_lengths
                / self.average_document_length
            )
        )

    def score(self, query):

        query_tokens = set(
            tokenize(query)
        )

        scores = np.zeros(
            self.number_of_documents,
            dtype=np.float64
        )

        for term in query_tokens:

            if term not in self.idf:
                continue

            frequencies = np.asarray(
                [
                    document.get(term, 0)
                    for document in
                    self.term_frequencies
                ],
                dtype=np.float64
            )

            numerator = (
                frequencies * (self.k1 + 1)
            )

            denominator = (

                frequencies

                + self.k1
                * self.length_normalization
            )

            scores += self.idf[term] * (

                numerator / denominator
            )

        return scores

    def search(
        self,
        query,
        top_k=5,
        eligible_indices=None
    ):

        if type(top_k) is not int or top_k <= 0:
            raise ValueError("Invalid top_k.")

        scores = self.score(query)

        if eligible_indices is None:

            indices = np.arange(
                self.number_of_documents
            )

        else:

            indices = np.asarray(
                eligible_indices,
                dtype=np.int64
            )

            if indices.ndim != 1:
                raise ValueError("Invalid candidate indices.")

            if np.any(indices < 0) or np.any(
                indices >= self.number_of_documents
            ):
                raise ValueError("Candidate index out of range.")

            indices = np.unique(indices)

        indices = indices[
            scores[indices] > 0
        ]

        ranked_indices = indices[
            np.argsort(
                -scores[indices],
                kind="stable"
            )
        ][:top_k]

        return [

            {
                "index": int(index),
                "rank": rank,
                "score": float(scores[index])
            }

            for rank, index in enumerate(
                ranked_indices,
                start=1
            )
        ]
