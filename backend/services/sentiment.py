from functools import lru_cache

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


MODEL_NAME = (
    "cardiffnlp/"
    "twitter-roberta-base-sentiment-latest"
)

MAX_LENGTH = 512


@lru_cache(maxsize=1)
def load_sentiment_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(MODEL_NAME)
    )

    model.to("cpu")

    model.eval()

    return tokenizer, model


def analyze_sentiment(text):

    if not isinstance(text, str) or not text.strip():

        return {
            "sentiment": "Unknown",
            "sentiment_confidence": None,
            "sentiment_scores": {}
        }

    tokenizer, model = load_sentiment_model()

    inputs = tokenizer(
        text.strip(),
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH
    )

    with torch.inference_mode():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

    scores = {}

    for index, probability in enumerate(probabilities):

        label = (
            model.config.id2label[index]
            .capitalize()
        )

        scores[label] = float(
            probability.item()
        )

    sentiment = max(
        scores,
        key=scores.get
    )

    return {
        "sentiment": sentiment,

        "sentiment_confidence":
            round(scores[sentiment], 4),

        "sentiment_scores": {
            label: round(score, 4)
            for label, score in scores.items()
        }
    }