import test from 'node:test';
import assert from 'node:assert/strict';
import { createApi, ApiError } from '../src/api.js';
import { sourceForReview, canApproveReview } from '../src/reviewState.js';

const KEY = 'b'.repeat(43);
const T = '00000000-0000-4000-8000-000000000001';
const M = '00000000-0000-4000-8000-000000000002';
const D = '00000000-0000-4000-8000-000000000003';
const R = '00000000-0000-4000-8000-000000000004';
const DATE = '2026-12-29T12:00:00Z';
const manual = { requires_human_review: true, automatic_response_allowed: false };
const ticket = { id: T, status: 'open', created_at: DATE, ...manual };
const message = { id: M, ticket_id: T, content: 'How long does a refund take?', created_at: DATE };
const draft = { id: D, ticket_id: T, message_id: M, created_at: DATE, ...manual,
  evidence_sufficient: false, grounding_status: 'not_grounded', review_status: 'pending' };
const review = { id: R, draft_id: D, decision: 'approved', reviewer: 'agent', reviewed_at: DATE };
const page = items => ({ items, page: 1, page_size: 20, total: items.length, total_pages: items.length ? 1 : 0 });
const json = (value, status = 200) => new Response(JSON.stringify(value), { status });
function mock(expectedPath, method, response, body, status = 200) {
  return createApi(async (path, options) => {
    assert.equal(path, expectedPath);
    assert.equal(options.method, method);
    assert.equal(options.headers['X-API-Key'], KEY);
    assert.equal(options.cache, 'no-store');
    assert.equal(options.redirect, 'error');
    assert.equal(options.credentials, 'omit');
    if (body === undefined) assert.equal(options.body, undefined);
    else {
      assert.equal(options.headers['Content-Type'], 'application/json');
      assert.deepEqual(JSON.parse(options.body), body);
    }
    return json(response, status);
  });
}
test('create ticket stores trimmed query; no generation endpoint', async () => {
  const api = mock('/api/v1/tickets', 'POST', ticket, { query: 'Refund please' }, 201);
  assert.equal((await api.createTicket(KEY, ' Refund please ')).id, T);
});
test('ticket detail reads matching record', async () => {
  assert.equal((await mock('/api/v1/tickets/' + T, 'GET', ticket).ticket(KEY, T)).id, T);
});
test('message history page belongs to selected ticket', async () => {
  const api = mock('/api/v1/tickets/' + T + '/messages?page=1&page_size=20', 'GET', page([message]));
  assert.deepEqual((await api.messages(KEY, T)).items, [message]);
});
test('follow-up creates message only', async () => {
  const api = mock('/api/v1/tickets/' + T + '/messages', 'POST', message, { query: 'Follow-up' }, 201);
  assert.equal((await api.addMessage(KEY, T, 'Follow-up')).ticket_id, T);
});
test('status update does not authorize automatic response', async () => {
  const api = mock('/api/v1/tickets/' + T + '/status', 'POST', { ...ticket, status: 'resolved' }, { status: 'resolved' });
  assert.equal((await api.changeStatus(KEY, T, 'resolved')).automatic_response_allowed, false);
});
test('explicit draft POST accepts new and existing records without extra calls', async () => {
  for (const status of [200, 201]) {
    const api = mock('/api/v1/tickets/' + T + '/messages/' + M + '/drafts', 'POST', draft, undefined, status);
    assert.equal((await api.generateDraft(KEY, T, M)).id, D);
  }
});
test('pending queue retrieves only pending summary', async () => {
  const api = mock('/api/v1/reviews?page=1&page_size=20', 'GET', page([draft]));
  assert.equal((await api.reviews(KEY)).items[0].review_status, 'pending');
});
test('review detail includes citations and grounding state', async () => {
  const detail = { ...draft, answer: 'Internal suggestion', citations: ['S1 | KB-REFUND-001'], review: null };
  const api = mock('/api/v1/reviews/' + D, 'GET', detail);
  assert.deepEqual((await api.review(KEY, D)).citations, detail.citations);
});
test('approval sends verified reviewer text, not raw suggestion or identity', async () => {
  const api = mock('/api/v1/reviews/' + D + '/decision', 'POST', review,
    { decision: 'approved', approved_text: 'Checked response', verified: true }, 201);
  assert.equal((await api.decide(KEY, D, 'approved', ' Checked response ', true)).reviewer, 'agent');
});
test('rejection sends only decision', async () => {
  const api = mock('/api/v1/reviews/' + D + '/decision', 'POST', { ...review, decision: 'rejected' }, { decision: 'rejected' }, 201);
  assert.equal((await api.decide(KEY, D, 'rejected')).decision, 'rejected');
});
test('approved text comes from approved-only endpoint', async () => {
  const response = { draft_id: D, review_id: R, reviewed_at: DATE, approved: true,
    automatic_response_allowed: false, message: 'Human-verified answer' };
  const api = mock('/api/v1/reviews/' + D + '/approved-response', 'GET', response);
  assert.equal((await api.approvedResponse(KEY, D)).message, response.message);
});
test('no request for invalid ID, query, status, or page', async () => {
  let calls = 0; const api = createApi(async () => { calls++; });
  for (const action of [
    () => api.ticket(KEY, '../../health'), () => api.review(KEY, 'https://example.com'),
    () => api.createTicket(KEY, ' '), () => api.addMessage(KEY, T, 'a'.repeat(10001)),
    () => api.changeStatus(KEY, T, 'deleted'), () => api.messages(KEY, T, { page: 0 }),
    () => api.reviews(KEY, { pageSize: 101 })
  ]) await assert.rejects(action(), ApiError);
  assert.equal(calls, 0);
});
test('missing credential fails closed on protected calls', async () => {
  let calls = 0; const api = createApi(async () => { calls++; });
  for (const action of [() => api.tickets(), () => api.ticket(undefined, T),
    () => api.reviews(), () => api.generateDraft(undefined, T, M)])
    await assert.rejects(action(), ApiError);
  assert.equal(calls, 0);
});
test('approval requires explicit true and text; rejection rejects extra fields', async () => {
  let calls = 0; const api = createApi(async () => { calls++; });
  for (const args of [['approved', 'OK', false], ['approved', 'OK', 'true'],
    ['approved', ' ', true], ['rejected', 'OK', true], ['rejected', undefined, false], ['sent']])
    await assert.rejects(api.decide(KEY, D, ...args), ApiError);
  assert.equal(calls, 0);
});
test('unsafe response flags and mismatched IDs fail closed', async () => {
  for (const item of [{ ...ticket, automatic_response_allowed: true }, { ...ticket, id: M }])
    await assert.rejects(createApi(async () => json(item)).ticket(KEY, T), ApiError);
  await assert.rejects(createApi(async () => json({ ...draft, requires_human_review: false })).generateDraft(KEY, T, M), ApiError);
});
test('cross-ticket messages and malformed pagination rejected', async () => {
  for (const item of [page([{ ...message, ticket_id: D }]), { ...page([message]), total_pages: 99 }])
    await assert.rejects(createApi(async () => json(item)).messages(KEY, T), ApiError);
});
test('queue refuses terminal records and detail refuses invalid audit', async () => {
  await assert.rejects(createApi(async () => json(page([{ ...draft, review_status: 'approved' }]))).reviews(KEY), ApiError);
  await assert.rejects(createApi(async () => json({ ...draft, review_status: 'approved',
    answer: 'a', citations: [], review: null })).review(KEY, D), ApiError);
});
test('approved-only response refuses unapproved or automatic delivery', async () => {
  const base = { draft_id: D, review_id: R, reviewed_at: DATE, message: 'checked', approved: true, automatic_response_allowed: false };
  for (const item of [{ ...base, approved: false }, { ...base, automatic_response_allowed: true }, { ...base, draft_id: M }])
    await assert.rejects(createApi(async () => json(item)).approvedResponse(KEY, D), ApiError);
});
test('duplicate review, denied access and quota errors sanitized; no retries', async () => {
  for (const status of [401, 403, 409, 422, 429, 503]) {
    let calls = 0;
    const api = createApi(async () => { calls++; return json({ detail: 'secret-marker' }, status); });
    await assert.rejects(api.decide(KEY, D, 'rejected'), e => e.status === status && !e.message.includes('secret-marker'));
    assert.equal(calls, 1);
  }
});
test('uncertain POST result is not retried and prompts reconciliation', async () => {
  let calls = 0; const api = createApi(async () => { calls++; throw new Error('secret-marker'); });
  await assert.rejects(api.createTicket(KEY, 'Refund'), e => e.message.includes('uncertain') && !e.message.includes('secret-marker'));
  assert.equal(calls, 1);
});
test('review source must match both ticket and message', () => {
  assert.equal(sourceForReview(draft, ticket, page([message])), message);
  assert.equal(sourceForReview(draft, { id: D }, page([message])), undefined);
  assert.equal(sourceForReview(draft, ticket, page([{ ...message, id: R }])), undefined);
  assert.equal(sourceForReview(draft, ticket, page([{ ...message, ticket_id: D }])), undefined);
});
test('approval UI gate requires pending draft, matching source and current attestation', () => {
  const state = { draft, source: message, text: 'Reviewed text', verified: true, locked: false };
  assert.equal(canApproveReview(state), true);
  for (const change of [{ source: undefined }, { source: { ...message, ticket_id: D } },
    { verified: false }, { locked: true }, { text: ' ' }, { draft: { ...draft, review_status: 'approved' } },
    { draft: { ...draft, automatic_response_allowed: true } }])
    assert.equal(canApproveReview({ ...state, ...change }), false);
});
