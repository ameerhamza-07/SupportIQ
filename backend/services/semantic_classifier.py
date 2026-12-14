import hashlib
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from backend.services.embeddings import generate_embedding
from backend.services.similarity import cosine_similarity_matrix
from backend.services.semantic_search import load_semantic_index
from backend.services.embedding_classifier import predict_knn
from backend.services.ood_detection import (
    EscalationThresholds,
    extract_uncertainty_features,
    assess_reliability,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models" / "embedding_classifier"


@lru_cache(maxsize=1)
def load_semantic_classifier():
    model_path = MODEL_DIR / "dense_lr.joblib"
    with open(MODEL_DIR / "embedding_model_metadata.json", encoding="utf-8") as file:
        model_metadata = json.load(file)
    with open(MODEL_DIR / "ood_policy.json", encoding="utf-8") as file:
        policy = json.load(file)

    actual_model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if policy.get("classifier_sha256") != actual_model_hash:
        raise ValueError("Classifier fingerprint missing or mismatched. Verify Cell 85.")

    # Load only trusted local artifacts after checking the fingerprint.
    model = joblib.load(model_path)
    embeddings, metadata, manifest = load_semantic_index()

    if model.n_features_in_ != embeddings.shape[1]:
        raise ValueError("Classifier embedding dimension mismatch")
    if set(model.classes_) != set(metadata["intent"]):
        raise ValueError("Classifier intent classes mismatch")
    if model_metadata["semantic_index_sha256"] != manifest["embeddings_sha256"]:
        raise ValueError("Classifier and semantic index mismatch")
    if policy["semantic_index_sha256"] != manifest["embeddings_sha256"]:
        raise ValueError("OOD policy and semantic index mismatch")
    if policy["embedding_model"] != manifest["embedding_model"]:
        raise ValueError("Embedding model mismatch")

    thresholds = EscalationThresholds(**policy["thresholds"])
    secondary_config = policy["secondary_classifier"]
    if (secondary_config["method"] != "KNN"
        or secondary_config["k"] != 10
        or secondary_config["weighted"] is not False):
        raise ValueError("Unexpected secondary classifier configuration")

    mapping_df = metadata[["intent", "category"]].drop_duplicates()
    if mapping_df["intent"].duplicated().any():
        raise ValueError("Conflicting intent-category mapping")
    intent_to_category = mapping_df.set_index("intent")["category"].to_dict()

    return {
        "model": model,
        "embeddings": embeddings,
        "metadata": metadata,
        "corpus_intents": metadata["intent"].to_numpy(),
        "intent_to_category": intent_to_category,
        "thresholds": thresholds,
        "policy": policy,
    }


def empty_prediction():
    return {
        "intent": None,
        "category": None,
        "confidence": None,
        "second_intent": None,
        "margin": None,
        "entropy": None,
        "max_similarity": None,
        "knn_intent": None,
        "knn_vote_share": None,
        "model_agreement": None,
        "accepted": False,
        "possible_ood": None,
        "requires_human_review": True,
        "escalation_reason": "empty_input",
        "escalation_reasons": ["empty_input"],
        "similar_tickets": [],
        "classifier": "semantic",
        "policy_version": None,
    }


def classify_semantic(text, top_k=5):
    if not isinstance(text, str) or not text.strip():
        return empty_prediction()
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    artifacts = load_semantic_classifier()
    model = artifacts["model"]
    metadata = artifacts["metadata"]

    # Generate one embedding and reuse it throughout inference.
    embedding = generate_embedding(text)
    query_vector = embedding.reshape(1, -1)
    probabilities = model.predict_proba(query_vector)
    ranked_classes = np.argsort(-probabilities[0], kind="stable")
    intent = str(model.classes_[ranked_classes[0]])
    second_intent = str(model.classes_[ranked_classes[1]])

    uncertainty = extract_uncertainty_features(probabilities)
    confidence = float(uncertainty["confidence"][0])
    margin = float(uncertainty["margin"][0])
    entropy = float(uncertainty["entropy"][0])

    similarity_scores = cosine_similarity_matrix(
        query_vector, artifacts["embeddings"], assume_normalized=True
    )
    max_similarity = float(similarity_scores.max())
    knn_predictions, knn_vote_shares = predict_knn(
        similarity_scores, artifacts["corpus_intents"], k=10, weighted=False
    )
    knn_intent = str(knn_predictions[0])

    # Apply thresholds before rounding any scores.
    decision = assess_reliability(
        intent=intent,
        confidence=confidence,
        margin=margin,
        entropy=entropy,
        max_similarity=max_similarity,
        secondary_intent=knn_intent,
        thresholds=artifacts["thresholds"],
    )

    ranked_indices = np.argsort(-similarity_scores[0], kind="stable")[:top_k]
    similar_tickets = []
    for rank, index in enumerate(ranked_indices, start=1):
        row = metadata.iloc[index]
        similar_tickets.append({
            "rank": rank,
            "ticket_id": int(row["ticket_id"]),
            "instruction": str(row["instruction"]),
            "intent": str(row["intent"]),
            "category": str(row["category"]),
            "similarity": round(float(similarity_scores[0, index]), 6),
        })

    reasons = decision["escalation_reasons"]
    return {
        "intent": intent,
        "category": artifacts["intent_to_category"][intent],
        "confidence": round(confidence, 4),
        "second_intent": second_intent,
        "margin": round(margin, 4),
        "entropy": round(entropy, 4),
        "max_similarity": round(max_similarity, 4),
        "knn_intent": knn_intent,
        "knn_vote_share": round(float(knn_vote_shares[0]), 4),
        **decision,
        "escalation_reason": reasons[0] if reasons else None,
        "similar_tickets": similar_tickets,
        "classifier": "semantic",
        "policy_version": artifacts["policy"]["policy_version"],
    }
