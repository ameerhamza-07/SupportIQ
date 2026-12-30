import test from 'node:test';
import assert from 'node:assert/strict';
import { createApi, isAgentKey, ApiError } from '../src/api.js';

const KEY = 'a'.repeat(43);
const page = { items: [{ id: '00000000-0000-4000-8000-000000000001', created_at: '2026-12-29T12:00:00Z', status: 'open', requires_human_review: true,
  automatic_response_allowed: false }], page: 1, page_size: 20, total: 1, total_pages: 1 };
const json = (body, status = 200) => new Response(JSON.stringify(body), { status });

test('valid key shape, reject malformed input', () => {
  assert.equal(isAgentKey(KEY), true);
  for (const value of [null, 'short', 'a'.repeat(129), ' '.repeat(43)]) assert.equal(isAgentKey(value), false);
});
test('public health never sends credential', async () => {
  const client = createApi(async (path, options) => {
    assert.equal(path, '/health'); assert.equal(options.headers['X-API-Key'], undefined);
    return json({ status: 'ok', check: 'liveness' });
  });
  assert.equal((await client.health()).status, 'ok');
});
test('info enforces manual-only contract', async () => {
  const client = createApi(async () => json({ service: 'SupportIQ', api_version: 'v1',
    review_mode: 'manual_only', automatic_response_allowed: false }));
  assert.equal((await client.info()).review_mode, 'manual_only');
});
test('reject unsafe service mode', async () => {
  const client = createApi(async () => json({ service: 'SupportIQ', api_version: 'v1',
    review_mode: 'manual_only', automatic_response_allowed: true }));
  await assert.rejects(client.info(), ApiError);
});
test('protected ticket request uses header and relative URL', async () => {
  const client = createApi(async (path, options) => {
    assert.equal(path, '/api/v1/tickets?page=1&page_size=20&status=open');
    assert.equal(options.headers['X-API-Key'], KEY);
    assert.equal(options.cache, 'no-store');
    assert.equal(options.redirect, 'error');
    assert.equal(options.credentials, 'omit');
    assert.equal(path.includes(KEY), false);
    return json(page);
  });
  assert.equal((await client.tickets(KEY, { status: 'open' })).total, 1);
});
test('invalid key makes no request', async () => {
  let calls = 0;
  const client = createApi(async () => { calls++; });
  await assert.rejects(client.tickets('bad'), ApiError);
  assert.equal(calls, 0);
});
test('invalid pagination makes no request', async () => {
  let calls = 0;
  const client = createApi(async () => { calls++; });
  for (const opts of [{ page: 0 }, { pageSize: 101 }, { status: 'deleted' }]) {
    await assert.rejects(client.tickets(KEY, opts), ApiError);
  }
  assert.equal(calls, 0);
});
test('403 and 401 errors do not expose backend body', async () => {
  for (const status of [401, 403]) {
    const client = createApi(async () => json({ detail: 'secret-marker' }, status));
    await assert.rejects(client.tickets(KEY), err => err.status === status && !err.message.includes('secret-marker'));
  }
});
test('rate limit and backend unavailability are explicit', async () => {
  for (const status of [429, 503]) {
    const client = createApi(async () => json({}, status));
    await assert.rejects(client.tickets(KEY), err => err.status === status);
  }
});
test('network exception is sanitized', async () => {
  const client = createApi(async () => { throw new Error('secret-marker'); });
  await assert.rejects(client.health(), err => err.status === 0 && !err.message.includes('secret-marker'));
});
test('automatic response ticket rejected', async () => {
  const client = createApi(async () => json({ ...page, items: [{ ...page.items[0], automatic_response_allowed: true }] }));
  await assert.rejects(client.tickets(KEY), ApiError);
});
test('empty page and malformed response handled', async () => {
  const client = createApi(async () => json({ ...page, items: [], total: 0, total_pages: 0 }));
  assert.equal((await client.tickets(KEY)).total, 0);
  const bad = createApi(async () => json({ items: 'invalid' }));
  await assert.rejects(bad.tickets(KEY), ApiError);
});

test('ticket list rejects invalid record UUIDs, duplicate IDs and inconsistent totals', async () => {
  for (const result of [
    { ...page, items: [{ ...page.items[0], id: 'unsafe' }] },
    { ...page, total: 2, items: [page.items[0], page.items[0]] },
    { ...page, total_pages: 2 }
  ]) await assert.rejects(createApi(async () => json(result)).tickets(KEY), ApiError);
});
test('ticket filter rejects rows inconsistent with selected status', async () => {
  await assert.rejects(createApi(async () => json(page)).tickets(KEY, { status: 'resolved' }), ApiError);
});
test('429 retry hint is bounded, numeric and never leaks raw headers', async () => {
  const client = createApi(async () => new Response('{}', { status: 429, headers: { 'Retry-After': '12' } }));
  await assert.rejects(client.tickets(KEY), err => err.status === 429 && err.retryAfter === 12 && err.message.includes('12 seconds'));
  const bad = createApi(async () => new Response('{}', { status: 429, headers: { 'Retry-After': 'secret-marker' } }));
  await assert.rejects(bad.tickets(KEY), err => err.retryAfter === null && !err.message.includes('secret-marker'));
});
test('malformed write acknowledgement demands reconciliation, no automatic retry', async () => {
  let calls = 0;
  const client = createApi(async () => { calls++; return new Response('invalid JSON', { status: 201 }); });
  await assert.rejects(client.createTicket(KEY, 'Synthetic ticket'), /outcome is uncertain/);
  assert.equal(calls, 1);
});
