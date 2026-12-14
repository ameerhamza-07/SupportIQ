# SupportIQ — Intent Classification Model Card

## Model Information

- Model version: 1.0.0
- Algorithm: Multiclass Logistic Regression
- Feature extraction: Word and Character TF-IDF
- Supported intents: 27
- Supported categories: 11
- Execution environment: CPU
- Model artifact: `models/intent_classifier.joblib`

## Training Dataset

The model uses the Bitext Customer Support LLM Chatbot Training Dataset.

| Dataset partition | Samples |
|---|---:|
| Training | 16,879 |
| Validation | 3,617 |
| Held-out testing | 3,617 |
| Independent development | 135 |

## Hyperparameters

- Regularization: L2
- C: 10.0
- Solver: lbfgs
- Word N-grams: 1–2
- Character N-grams: 3–5

## Evaluation Results

Results from Stage 3 notebook experiments:

| Metric | Score |
|---|---:|
| Synthetic validation accuracy | 99.89% |
| Synthetic validation Macro F1 | 99.89% |
| Independent development accuracy | 59.26% |
| Independent development Macro F1 | 57.05% |
| Independent category accuracy | 75.56% |

## Human Escalation Policy

- Confidence threshold: 0.90
- Minimum probability margin: 0.15
- Empty and zero-feature inputs require human review.
- Predicted human-agent requests require human review.
- High and Critical priority tickets require human review.

On the independent development dataset, the classification escalation policy accepted 21 of 135 requests, with 20 correct accepted predictions.

- Classification coverage: 15.56%
- Selective accuracy: 95.24%
- Classification escalation rate: 84.44%

These metrics were used to select the threshold and are not independent estimates of production performance.

## Sentiment Analysis

The sentiment service uses `cardiffnlp/twitter-roberta-base-sentiment-latest` for positive, neutral and negative sentiment classification.

Sentiment is maintained separately from ticket priority and escalation decisions.

## Limitations

- The training dataset contains synthetic language patterns.
- Highly similar training and validation instructions may inflate validation performance.
- Independent development performance is substantially lower than synthetic validation performance.
- Unsupported requests may receive high classification confidence.
- Probability estimates are not independently calibrated.
- Rule-based priority detection may miss unfamiliar risk expressions.
- Sentiment predictions may be inaccurate for neutral operational requests and ambiguous language.
- RoBERTa may require more memory than restricted cloud environments provide.

## Intended Use

Customer ticket categorization, support-agent assistance, priority assignment and response drafting.

The system must not independently execute financial transactions, refunds, account changes or order cancellations.

## Future Improvements

- Sentence embedding-based intent classification
- Semantic out-of-distribution detection
- Improved classification coverage
- Representative customer support evaluation data
- Fresh independent holdout evaluation
- Production monitoring and feedback collection

## Stage 4 — Semantic Classification and Reliability

### Model

MiniLM sentence embeddings combined with a multinomial Logistic Regression classifier. The model predicts one of 27 supported customer support intents.

### Training Data

16,879 training requests from the cleaned Bitext customer support dataset. Training requests are encoded into normalized 384-dimensional vectors.

### Reliability Mechanism

The classifier uses maximum predicted probability, normalized entropy and maximum cosine similarity to determine whether a prediction should be accepted or escalated.

A secondary KNN classifier provides additional diagnostic information and supports human-agent escalation.

### Known Failure Modes

- Confusion between order tracking and expected delivery duration.
- Confusion between inspecting invoice details and requesting an invoice copy.
- Unsupported seller and marketplace operations classified as customer purchases.
- High-confidence incorrect predictions.
- Limited evidence for multilingual, mixed-intent and adversarial requests.

### Evaluation Status

The model achieved 82.96% intent accuracy and 82.22% Macro F1 on the manual development dataset.

The provisional reliability policy achieved 96.05% selective accuracy, 56.30% supported-request coverage and 4.00% OOD false acceptance.

Fresh holdout evaluation results are recorded in `docs/evaluation/stage4_evaluation.json`.

### Deployment Status

Backend integration candidate. Production promotion requires evaluation review, operational monitoring and additional representative customer support data.