# SupportIQ Stage 8 — HTTP API and security

## Run locally

From the project root, activate .venv, install the pinned requirements, create
two distinct high-entropy keys in the ignored .env file using Lesson 8.3, and run:

```powershell
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Browse http://127.0.0.1:8000/docs. Use Authorize with the agent or customer key
in the `X-API-Key` header; never put keys in URLs, code, screenshots or Git.

| Method and path | Access |
|---|---|
| GET / | Public metadata |
| GET /health | Public process liveness only |
| GET /api/v1/info | Public manual-only policy metadata |
| POST /api/v1/tickets/analyze | Agent |
| POST /api/v1/support/respond | Agent or customer integration |

Both roles use independent shared integration credentials, not individual user
accounts. A frontend must not embed the secret customer key in browser JavaScript.
Use a trusted server-side integration; user/session authentication and ownership
checks belong to the database/review workflow.

Protected operations fail closed when either key is absent, invalid or identical.
Invalid credentials receive 401, a valid wrong role receives 403. Invalid
request JSON or schema receives a sanitized 422. A body exceeding 128 KiB
returns 413; a body read exceeding 10 seconds returns 408. JSON schema limits
still apply (10,000 normalized query characters). Request admission permits
10 requests per rolling 60 seconds per role, and one in-flight protected
operation across both roles. Excess rate returns 429; busy AI service returns
503. Retry-After is provided for rate/busy responses. Unexpected unstarted
HTTP failures return generic 500; AI service failures return generic 503.

CORS allows the explicit configured localhost origins, GET/POST and
Content-Type/X-API-Key headers, without cookies. CORS is not authentication.
HTTP responses receive no-store and nosniff. Authentication occurs after the
bounded body read; invalid/unauthenticated requests can still consume network
and parsing resources.

## Safety and limitations

The existing RAG pipeline remains unchanged. No generated draft, policy text,
citations or security details are returned to a customer. Automatic response
is disabled and human approval is required. Drafts are not stored or queued
yet; the support response explicitly reports review_queued=false.

This stage is a **local single-process foundation**, not an internet-ready
security boundary. The admission controller is not a distributed limiter;
restarts reset its counters, and multiple workers each have their own quota.
A public deployment needs TLS, reverse-proxy header/body/connection and
unauthenticated rate limits, timeout controls for upstream calls, secret
rotation, individual authentication and authorization, durable review queue
and observability (without logging sensitive inputs). Do not expose this
server publicly yet. Do not use real customer data in the Swagger demo.
No live Gemini calls are required for the tests.

## Regression checks

```powershell
python -m pytest tests/test_api_foundation.py tests/test_api_services.py tests/test_api_security.py -q
python -m pytest tests -q
python -m pip check
```

The lesson adds 23 tests to the confirmed 508-test baseline; expected 531
total (52 API tests). Verify locally before committing. The original Qdrant
local-mode warning may still appear.
