# SupportIQ Stage 9 — PostgreSQL persistence and manual review

## Local setup

Use PostgreSQL 18, dedicated database supportiq, non-superuser role supportiq_app, and the existing ignored .env. Install pinned requirements. Run python -m scripts.init_database only for the compatible development schema. Never run destructive schema changes. Launch python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000.

## Persistence API

All ticket and review endpoints require the current agent key (X-API-Key). The customer integration key does not identify a specific customer; shared-key customers cannot access persistent data. Ticket endpoints create, list, retrieve, append inbound messages, list messages and resolve/reopen. The original ticket analysis describes its first message.

1. POST /api/v1/tickets with {"query":"Synthetic refund question"}; retrieve the message ID via GET /api/v1/tickets/{ticket_id}/messages.
2. POST /api/v1/tickets/{ticket_id}/messages/{message_id}/drafts only when a draft is wanted. This may call Gemini through the existing pipeline. Repeat returns existing draft. Fallback/security rejection creates no draft.
3. GET /api/v1/reviews lists pending drafts (no answer text). GET /api/v1/reviews/{draft_id} gives the authorized agent the draft, stable source references and review metadata. Review against the original message and versioned policy.
4. POST /api/v1/reviews/{draft_id}/decision with {"decision":"approved","approved_text":"Manually checked text","verified":true} or {"decision":"rejected"}. One terminal decision, 409 on repeat. The role is derived on the server.
5. GET /api/v1/reviews/{draft_id}/approved-response returns only the approved text after screening, to the agent only. Nothing is automatically sent to a customer.

Do not submit actual credentials or real customer data during local verification. The existing stateless support/respond route is unchanged and cannot disclose internal drafts. Ticket resolution is separate from approval. Review of an existing draft is allowed after resolution. No deletion or in-place review amendment endpoint.

## Data integrity and limitations

Four existing tables. The application locks ticket rows when creating a draft and locks draft rows during decisions; UNIQUE(draft_id) prevents duplicate review rows. Generation runs outside the transaction, so simultaneous processes can still incur redundant inference; all writers must cooperate with row locks for draft reuse. PostgreSQL stores the immutable review, timestamp and approved text separately from the original AI answer. The shared agent key cannot establish individual accountability; role-only audit is not a full identity audit. No customer-specific authorization, email delivery, automatic response, migration system, full evidence snapshots, or production-grade PII detection. Policy source identifiers include chunk ID and version. Reviewers must verify original facts and safety manually, including ungrounded drafts. No deployment claims based on local tests.

## Verification

Run python -m pytest tests -q, python -m pip check and code Cells 21–22 of the database notebook. Expected 591 cumulative tests, 112 focused tests, 11 subtests. Report actual results, not expected counts. Existing Qdrant local search warning is unrelated. Tests mock provider calls and live repository smoke rolls back synthetic data.
