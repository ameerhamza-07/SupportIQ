# SupportIQ – AI Customer Support Automation System

SupportIQ is an end-to-end AI-powered customer support automation platform designed to streamline customer service operations through machine learning, natural language processing and generative AI.

## Problem Statement

Businesses receive large volumes of customer support tickets that require manual classification, prioritization and resolution. SupportIQ aims to reduce repetitive work by automating ticket analysis and generating responses grounded in company knowledge bases.

## Planned Features

- Automatic support ticket classification
- Ticket prioritization
- Customer sentiment analysis
- Semantic search and similar ticket retrieval
- Retrieval-Augmented Generation (RAG)
- AI-generated support responses
- Human-in-the-loop escalation
- Customer and support agent interfaces
- Support analytics dashboard
- Cloud deployment

## Planned Technology Stack

| Component | Technology |
|---|---|
| Programming | Python, SQL |
| Machine Learning | scikit-learn |
| NLP | Sentence Transformers |
| Generative AI | Gemini API, LangChain |
| Vector Database | Qdrant |
| Database | PostgreSQL |
| Backend | FastAPI |
| Frontend | Streamlit |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Deployment | Render, Streamlit Community Cloud |

## Project Status

Currently under development as a project-based AI engineering learning initiative.

## Development Roadmap

- [ ] Project setup
- [ ] Data collection and preprocessing
- [ ] Machine learning pipeline
- [ ] Embeddings and semantic search
- [ ] RAG pipeline
- [ ] Backend development
- [ ] Database integration
- [ ] Frontend development
- [ ] Docker containerization
- [ ] Cloud deployment
- [ ] Testing and monitoring

## Stage 3 — Customer Ticket Intelligence

SupportIQ implements a hybrid AI architecture combining traditional machine learning, pretrained transformers and deterministic business rules.

### Implemented Features

- Multiclass intent classification across 27 customer support intents.
- Automatic mapping to 11 support categories.
- Combined word and character TF-IDF feature extraction.
- Tuned Logistic Regression classifier.
- Confidence-based human escalation.
- Rule-based ticket priority and risk detection.
- Pretrained RoBERTa sentiment analysis.
- Persistent model serialization and metadata.
- Reusable backend inference services.
- Automated unit and integration tests.

### Reproduce the Model

```bash
python -m scripts.prepare_data
python -m scripts.train_model
```

### Run the Local Application

```bash
python -m backend.main
```

### Run Tests

```bash
python -m pytest -v
```

### Model Performance

| Metric | Result |
|---|---:|
| Synthetic validation Macro F1 | 99.89% |
| Independent development Macro F1 | 57.05% |
| Independent category accuracy | 75.56% |
| Selective classification accuracy | 95.24% |
| Selective classification coverage | 15.56% |

The current classifier is a provisional baseline. Independent evaluation revealed a significant generalization gap, motivating future semantic embedding-based improvements.

See `docs/model_card.md` for detailed evaluation results and limitations.