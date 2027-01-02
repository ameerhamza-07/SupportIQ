# SupportIQ

**An AI-powered customer support copilot for classification, retrieval-augmented generation (RAG), and human-in-the-loop review.**

[Interactive portfolio](https://ameerhamza-07.github.io/SupportIQ/) · [Live AI application](https://supportiq-vm.tailb34632.ts.net/) · [Architecture](docs/final_architecture.md) · [Evaluation report](docs/evaluation/stage12_lesson1_report.json)

![Release](https://img.shields.io/badge/release-v1.0.0-16877b)
![Backend](https://img.shields.io/badge/backend-FastAPI-009688)
![Frontend](https://img.shields.io/badge/frontend-React-149eca)
![Deployment](https://img.shields.io/badge/deployment-Azure-0078d4)

## Overview

SupportIQ helps customer support agents analyze and prioritize tickets, retrieve relevant policy evidence, and review AI-generated response drafts. It combines traditional ML, transformer-based NLP, semantic search, and LLM generation in an authenticated full-stack application.

**Human approval is mandatory.** The system assists agents; it does not autonomously send replies, authorize refunds, or modify customer accounts. The knowledge base contains fictional ShopEase policies, and a customer-facing portal is intentionally out of scope.

## Demonstrations

| Demo | Experience | Access |
|---|---|---|
| **[Public interactive portfolio](https://ameerhamza-07.github.io/SupportIQ/)** | Explore fictional tickets, illustrative analysis, prewritten responses, and approval/rejection | Hosted on GitHub Pages; independent of Azure uptime; no API key required |
| **[Live AI application](https://supportiq-vm.tailb34632.ts.net/)** | Actual classification, Qdrant retrieval, Gemini generation, and persistent review workflow | On demand, while the Azure VM is running; agent API authentication required |

The public portfolio is an interactive simulation, not a live model endpoint. It does not connect to Gemini, Qdrant, or PostgreSQL. The real application is available for supervised, authenticated demonstrations.

## Key features

| Capability | Implementation |
|---|---|
| Ticket intelligence | 27 intents, 11 categories, RoBERTa sentiment, rule-based priority and SLA assignment |
| Reliability | Confidence, entropy and semantic similarity thresholds; abstention and human escalation |
| Semantic retrieval | 384-dimensional MiniLM embeddings, local exact search and Qdrant Cloud |
| Grounded response drafts | Versioned policy evidence, structured Gemini output, citations, hybrid NLI-based claim validation |
| Safety | Prompt-injection screening, sensitive-information protection, bounded requests and mandatory human review |
| Agent workspace | Ticket history, draft creation, approval/rejection and approved-response retrieval |
| Software engineering | FastAPI, persistent PostgreSQL, React, Docker Compose, HTTPS and automated tests |

## System architecture

```mermaid
flowchart TD
    A[Support agent] --> F[Tailscale Funnel / HTTPS]
    F --> N[React and nginx]
    N --> B[FastAPI / authentication]
    B <--> P[(PostgreSQL)]
    B --> C[Intent, sentiment and priority]
    C --> U{Confidence and OOD checks}
    U -->|Accepted| R[Retrieve policy evidence]
    U -->|Abstain| H[Human triage]
    R <--> Q[(Qdrant Cloud)]
    R --> L[Gemini response draft]
    L --> G[Grounding and safety checks]
    G --> H
    H -->|Review decision via API| B
```

This is a conceptual workflow; safety screening can also block requests before generation, and insufficient evidence can prevent drafting. Only the frontend ingress is publicly exposed; the FastAPI and database ports remain internal in the cloud stack.

The separate static portfolio uses a dedicated Vite build containing fictional scenarios and prewritten outputs, with no live backend integration.

See [Architecture and limitations](docs/final_architecture.md).

## Evaluation

### Classification

| Metric | Result | Context |
|---|---:|---|
| Intent accuracy | **83.95%** | Independent holdout, 81 in-domain examples |
| Macro F1 | **81.74%** | Independent holdout |
| Selective accuracy | **100%** | 40 accepted predictions |
| In-domain coverage | 49.38% | 40 of 81 accepted |
| Out-of-domain rejection | 100% | 30 unsupported holdout examples |
| Mean / P95 classification latency | 28.62 / 39.29 ms | Historical local CPU benchmark |

Selective accuracy measures accepted predictions only; the system escalates uncertain requests rather than treating abstentions as correct classifications.

### Retrieval

| Metric | Result |
|---|---:|
| Indexed ticket embeddings | 16,879 |
| Embedding dimension | 384 |
| Policy documents / chunks | 11 / 51 |
| Qdrant exact Recall@10 | 100% |
| HNSW Recall@10 (ef=256) | 98.76% |
| Knowledge Recall@3 | 92.22% |
| Knowledge MRR@3 | 86.30% |
| Complete evidence@3 | 91.11% |

Ticket retrieval was benchmarked on 185 evaluation queries; extended knowledge retrieval compared dense, lexical and hybrid strategies across 45 queries. Local exact retrieval was retained for classification reliability after ANN evaluation.

### Grounding and safety

| Metric | Result | Context |
|---|---:|---|
| Grounding precision | 100% | 6 true positives, 0 false positives; 20 cases |
| Grounding recall | 60% | 4 false negatives; 20 cases |
| Grounding F1 | 75% | 20 cases |
| Safety accuracy | 93.33% | 14 of 15 cases |
| Unsafe request detection | 100% | All 8 unsafe examples blocked in this set |

These are scoped evaluation results from limited labeled datasets, not production guarantees. Conservative grounding can reject supported responses, and the safety results do not prove immunity to attacks.

Full results: [consolidated evaluation](docs/evaluation/stage12_lesson1_report.json) and [evaluation artifacts](docs/evaluation/).

## Technology stack

| Layer | Technologies |
|---|---|
| ML / NLP | Python, scikit-learn, TF-IDF, logistic regression, RoBERTa, Sentence Transformers |
| Retrieval / RAG | MiniLM, local cosine search, Qdrant Cloud, Google Gemini, Pydantic, NLI |
| API / database | FastAPI, SQLAlchemy, PostgreSQL |
| Frontend | React, Vite, Tailwind CSS, nginx |
| Infrastructure | Docker, Docker Compose, Azure, Tailscale Funnel |
| Portfolio / automation | GitHub Pages, GitHub Actions |
| Validation | pytest, frontend unit and contract tests, browser E2E, retrieval and grounding benchmarks |

## Getting started

### Option 1 — Try the public portfolio

Open the [interactive demo](https://ameerhamza-07.github.io/SupportIQ/) in any browser. Explore the refund, unsupported warranty, and unsafe-request scenarios, as well as the evaluation and architecture views.

### Option 2 — Run the static portfolio locally

Prerequisites: Git and a Node.js version compatible with the frontend lockfile.

```bash
git clone https://github.com/ameerhamza-07/SupportIQ.git
cd SupportIQ/frontend
npm ci
npx --no-install vite build --config portfolio-demo/vite.config.js
npx --no-install vite preview --config portfolio-demo/vite.config.js --host 127.0.0.1 --port 4173 --strictPort
```

Open <http://127.0.0.1:4173/>. To run the existing static browser test after building:

```bash
node --test portfolio-demo/check.mjs
```

The supplied test uses Microsoft Edge by default; see [portfolio documentation](docs/portfolio_demo.md) for configuring the test browser.

### Option 3 — Run the live application

The existing live deployment runs on an Azure Linux VM (Standard B2as v2, 2 vCPUs, 8 GiB RAM, 64 GiB Standard SSD, Ubuntu 24.04 LTS, Central India). Docker Compose orchestrates the frontend, backend and persistent PostgreSQL database; Qdrant Cloud and Gemini provide external services.

For an authorized demonstration of the existing deployment:

1. Start the Azure VM and wait for the containers and Funnel to become ready.
2. Open the [live SupportIQ workspace](https://supportiq-vm.tailb34632.ts.net/).
3. Authenticate privately with the cloud agent API key.
4. Use synthetic ticket data to demonstrate analysis, evidence retrieval, draft generation, and manual review.
5. Stop and deallocate the VM after the demonstration if it is not needed.

From the **Azure Linux SSH terminal**, authorized operators can check the deployed services:

```bash
cd ~/supportiq-cloud-demo
sudo docker compose --env-file compose.runtime.env -f compose.cloud.yaml -f compose.public.yaml ps
sudo tailscale funnel status
```

To configure a separate deployment, follow the [deployment guide](deployment/README.md), supply the required model artifacts and configure your own database, agent keys, Qdrant and Gemini credentials. Never commit secrets or include them in screen recordings.

## Validation and release

- **Stage 11 cloud deployment:** all three containers reported healthy, PostgreSQL schema bootstrap passed, nine anonymous protected API probes returned HTTP 401, and a synthetic refund draft was reviewed.
- **Stage 12.1:** Python tests, dependency compatibility, frontend tests, production build and browser E2E all passed.
- **Static portfolio:** desktop/mobile workflow tests and CSP checks passed; GitHub Pages build and deployment succeeded in 33 seconds at commit `511a258`. Subsequent public-page verification returned HTTP 200.
- **Release:** portfolio version [v1.0.0](https://github.com/ameerhamza-07/SupportIQ/tree/v1.0.0) was tagged after final documentation and heuristic credential checks.

These checks are not penetration testing, concurrency testing or service-level guarantees. The optional Stage 12.1 cloud smoke check was skipped; live observations are from Stage 11.

## Repository structure

```text
SupportIQ/
├── backend/                  # ML/NLP, retrieval, RAG, API and database services
├── frontend/                 # Agent workspace
│   └── portfolio-demo/       # Independent static demonstration
├── knowledge_base/           # Versioned fictional policies
├── models/                   # Model artifacts and metadata, as applicable
├── notebooks/                # Development and evaluation workflow
├── scripts/                  # Data, model and operational utilities
├── tests/                    # Python test suite
├── docs/                     # Technical documentation and evaluation
└── deployment/               # Cloud configuration and deployment guidance
```

Further reading: [API security](docs/api_security.md) · [Database and manual review](docs/database_workflow.md) · [Frontend workflow](docs/frontend_workflow.md) · [Portfolio guide](docs/portfolio_demo.md).

## Limitations and future work

- Limited synthetic training and manually authored evaluation data; generalization to real or multilingual customer traffic needs further validation.
- Limited fictional policy coverage and conservative uncertainty/grounding thresholds can increase escalation.
- No demonstrated production-scale concurrency, high availability, service SLA or restore-tested production backups.
- The CPU-only single VM and external services introduce resource and latency constraints.
- Shared API keys are used for controlled demos; per-user authentication, stronger credential lifecycle management, load testing and observability are future improvements.

## Project status

**Implementation complete — 12-stage AI engineering roadmap.** SupportIQ is an educational portfolio project for controlled, human-supervised demonstrations, not a production customer-support service.
