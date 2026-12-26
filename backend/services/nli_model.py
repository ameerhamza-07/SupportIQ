
from functools import lru_cache

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


NLI_MODEL_NAME = (
    "cross-encoder/nli-deberta-v3-small"
)

NLI_DEVICE = "cpu"

NLI_MAX_LENGTH = 512

NLI_BATCH_SIZE = 8

REQUIRED_LABELS = {
    "entailment",
    "neutral",
    "contradiction"
}


@lru_cache(maxsize=1)
def load_nli_model():

    tokenizer = AutoTokenizer.from_pretrained(
        NLI_MODEL_NAME
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(NLI_MODEL_NAME)
    )

    model.to(NLI_DEVICE)

    model.eval()

    label_mapping = {
        int(index): str(label).strip().lower()

        for index, label in
        model.config.id2label.items()
    }

    if set(label_mapping.values()) != REQUIRED_LABELS:

        raise RuntimeError(
            "Unexpected NLI model label mapping."
        )

    return tokenizer, model, label_mapping


def predict_nli(
    premises,
    hypotheses,
    batch_size=NLI_BATCH_SIZE
):

    if (
        not isinstance(premises, list)
        or not isinstance(hypotheses, list)
    ):

        raise TypeError(
            "Premises and hypotheses must be lists."
        )

    if len(premises) != len(hypotheses):

        raise ValueError(
            "Premise and hypothesis counts differ."
        )

    if type(batch_size) is not int or batch_size <= 0:

        raise ValueError(
            "Batch size must be positive."
        )

    if not premises:

        return []

    for text in premises + hypotheses:

        if not isinstance(text, str) or not text.strip():

            raise ValueError(
                "NLI inputs must be non-empty strings."
            )

    tokenizer, model, labels = load_nli_model()

    results = []

    for start in range(
        0,
        len(premises),
        batch_size
    ):

        batch_premises = premises[
            start:start + batch_size
        ]

        batch_hypotheses = hypotheses[
            start:start + batch_size
        ]

        encoded = tokenizer(
            batch_premises,
            batch_hypotheses,
            padding=True,
            truncation=False,
            return_tensors="pt"
        )

        # Never silently truncate evidence or claims.

        if (
            encoded["input_ids"].shape[1]
            > NLI_MAX_LENGTH
        ):

            raise ValueError(
                "NLI input exceeds sequence limit."
            )

        encoded = {
            key: value.to(NLI_DEVICE)

            for key, value in encoded.items()
        }

        with torch.inference_mode():

            logits = model(
                **encoded
            ).logits

            probabilities = torch.softmax(
                logits,
                dim=-1
            ).cpu().tolist()

        for row in probabilities:

            scores = {
                labels[index]: float(score)

                for index, score in enumerate(row)
            }

            predicted_label = max(
                scores,
                key=scores.get
            )

            results.append({
                "label": predicted_label,
                "entailment": scores["entailment"],
                "neutral": scores["neutral"],
                "contradiction": scores["contradiction"]
            })

    return results
