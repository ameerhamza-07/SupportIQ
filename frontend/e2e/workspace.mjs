// Browser E2E against the built React app. All API requests are intercepted;
// this process has no FastAPI proxy, real credentials, DB or Gemini connection.
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { resolve, extname, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const DIST = resolve(dirname(fileURLToPath(import.meta.url)), '../dist');
const KEY = 'test_agent_' + 'a'.repeat(32);
const id = n => '00000000-0000-4000-8000-' + String(n).padStart(12, '0');
const T = id(1), M = id(2), M2 = id(3), D = id(4), R = id(5);
const time = '2026-12-29T12:00:00Z';
const manual = { requires_human_review: true, automatic_response_allowed: false };
const original = { id: M, ticket_id: T, content: 'How long does a refund take?', created_at: time };
const summary = { id: D, ticket_id: T, message_id: M, created_at: time, ...manual,
  evidence_sufficient: false, grounding_status: 'not_grounded', review_status: 'pending' };
const ticketBase = { id: T, created_at: time, status: 'open', intent: 'get_refund', category: 'REFUND',
  confidence: 0.915, priority: 'Medium', sentiment: 'Neutral', sla_minutes: 240, ...manual };
const paged = items => ({ items, total: items.length, page: 1, page_size: 20,
  total_pages: Math.ceil(items.length / 20) });

let server, browser, origin;
before(async () => {
  await readFile(resolve(DIST, 'index.html')); // fail before opening a listener if build missing
  const executablePath = process.env.SUPPORTIQ_TEST_BROWSER;
  // Existing Microsoft Edge on Windows, or an explicitly supplied Chromium executable.
  browser = await chromium.launch({ headless: true,
    ...(executablePath ? { executablePath } : { channel: 'msedge' }) });
  server = createServer(async (req, res) => {
    try {
      const pathname = new URL(req.url, 'http://localhost').pathname;
      const rel = pathname === '/' ? 'index.html' : pathname.slice(1);
      if (!/^(index\.html|assets\/[A-Za-z0-9_.-]+)$/.test(rel)) {
        res.writeHead(404).end(); return;
      }
      const file = resolve(DIST, rel);
      const data = await readFile(file);
      const mime = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css' };
      res.writeHead(200, { 'Content-Type': mime[extname(file)] || 'application/octet-stream',
        'Cache-Control': 'no-store' }).end(data);
    } catch { res.writeHead(404).end(); }
  });
  await new Promise((ok, fail) => { server.once('error', fail); server.listen(0, '127.0.0.1', ok); });
  origin = 'http://127.0.0.1:' + server.address().port;
});
after(async () => {
  await browser?.close();
  if (server?.listening) await new Promise(ok => server.close(ok));
});

async function scenario(run, { seeded = false, width = 1280 } = {}) {
  const context = await browser.newContext({ viewport: { width, height: 850 }, serviceWorkers: 'block' });
  const page = await context.newPage();
  page.setDefaultTimeout(8000);
  const state = { ticket: seeded ? { ...ticketBase } : null, messages: seeded ? [original] : [],
    draft: seeded ? { ...summary } : null, review: null, approvedText: null, failNext: null,
    calls: [], errors: [], delayNext: false };
  const errors = state.errors;
  page.on('pageerror', error => errors.push(error.message));
  await context.route('**/*', async route => {
    const req = route.request(), url = new URL(req.url()), path = url.pathname, method = req.method();
    if (url.origin !== origin) { errors.push('Unexpected external request'); return route.abort(); }
    if (!path.startsWith('/api/') && path !== '/health') {
      if (!/^\/$|^\/favicon\.ico$|^\/assets\/[A-Za-z0-9_.-]+$/.test(path)) { errors.push('Unexpected static URL'); return route.abort(); }
      return route.continue();
    }
    const respond = (body, status = 200, headers = {}) => route.fulfill({ status, json: body, headers });
    const publicRoute = path === '/health' || path === '/api/v1/info';
    state.calls.push({ path, method, body: req.postDataJSON() });
    if (url.href.includes(KEY) || (publicRoute ? req.headers()['x-api-key'] !== undefined :
        req.headers()['x-api-key'] !== KEY)) {
      errors.push('Wrong credential placement'); return respond({}, 401);
    }
    if (state.failNext?.path === path) {
      const { status, headers } = state.failNext; state.failNext = null;
      return respond({ detail: 'UNSAFE_INTERNAL_MARKER' }, status, headers);
    }
    if (state.delayNext && path === '/api/v1/tickets' && method === 'POST') {
      state.delayNext = false;
      await new Promise(ok => { state.releaseCreate = ok; });
    }
    const body = req.postDataJSON(), base = '/api/v1/tickets/' + T, reviewPath = '/api/v1/reviews/' + D;
    if (path === '/health') return respond({ status: 'ok', check: 'liveness' });
    if (path === '/api/v1/info') return respond({ service: 'SupportIQ', api_version: 'v1',
      review_mode: 'manual_only', automatic_response_allowed: false });
    if (path === '/api/v1/tickets' && method === 'GET') {
      const filter = url.searchParams.get('status'); return respond(paged(state.ticket && (!filter || filter === state.ticket.status) ? [state.ticket] : []));
    }
    if (path === '/api/v1/tickets' && method === 'POST') {
      if (state.ticket) { errors.push('Unexpected repeated ticket creation'); return respond({}, 409); }
      state.ticket = { ...ticketBase }; state.messages = [{ ...original, content: body.query }];
      return respond(state.ticket, 201);
    }
    if (path === base && method === 'GET') return respond(state.ticket);
    if (path === base + '/messages' && method === 'GET') return respond(paged(state.messages));
    if (path === base + '/messages' && method === 'POST') {
      if (state.ticket.status !== 'open') return respond({}, 409);
      const message = { ...original, id: M2, content: body.query };
      state.messages.push(message); return respond(message, 201);
    }
    if (path === base + '/status' && method === 'POST') {
      state.ticket = { ...state.ticket, status: body.status }; return respond(state.ticket);
    }
    if (path === base + '/messages/' + M + '/drafts' && method === 'POST') {
      if (state.draft) return respond(state.draft);
      state.draft = { ...summary }; return respond(state.draft, 201);
    }
    if (path === '/api/v1/reviews' && method === 'GET')
      return respond(paged(state.draft?.review_status === 'pending' ? [state.draft] : []));
    if (path === reviewPath && method === 'GET') return respond({ ...state.draft, review: state.review,
      answer: '<img src=x onerror=alert(1)> Internal synthetic draft', citations: ['S1 | KB-REFUND-001 | version 1.0.0'] });
    if (path === reviewPath + '/decision' && method === 'POST') {
      if (state.review) return respond({}, 409);
      if (body.decision === 'approved' && body.verified !== true) { errors.push('Unverified approval request'); return respond({}, 422); }
      state.review = { id: R, draft_id: D, decision: body.decision, reviewer: 'agent', reviewed_at: time };
      state.draft = { ...state.draft, review_status: body.decision };
      state.approvedText = body.approved_text; return respond(state.review, 201);
    }
    if (path === reviewPath + '/approved-response' && method === 'GET') {
      if (state.review?.decision !== 'approved') { errors.push('Non-approved response requested'); return respond({}, 409); }
      return respond({ draft_id: D, review_id: R, reviewed_at: time, message: state.approvedText,
        approved: true, automatic_response_allowed: false });
    }
    errors.push('Unexpected API request: ' + method + ' ' + path); return respond({}, 500);
  });
  try {
    await page.goto(origin);
    await run({ page, state, context });
    assert.deepEqual(errors, []);
    assert.equal(await page.evaluate(() => localStorage.length + sessionStorage.length), 0);
    assert.equal((await context.cookies()).length, 0);
  } finally { state.releaseCreate?.(); await context.close(); }
}
const click = (page, name) => page.getByRole('button', { name, exact: true }).click();
const see = (page, text) => page.getByText(text, { exact: true }).first().waitFor({ state:'visible' });
async function connect(page) {
  await page.getByLabel('Agent API key').fill(KEY);
  await click(page, 'Connect');
  await see(page, 'Authenticated');
}
const postCount = (state, suffix) => state.calls.filter(c => c.method === 'POST' && c.path.endsWith(suffix)).length;

test('browser: persistent ticket workflow, explicit draft, edited verified approval and sign-out', async () => {
  await scenario(async ({ page, state }) => {
    assert.equal(state.calls.length, 0);
    await connect(page);
    assert.equal(postCount(state, '/drafts'), 0);
    await page.getByLabel('Customer message').fill(original.content);
    state.delayNext = true;
    await click(page, 'Create ticket');
    await see(page, 'Classifying and saving ticket… Please wait.');
    assert.equal(await page.getByRole('button', { name:'Create ticket', exact:true }).isDisabled(), true);
    await page.waitForFunction(() => document.querySelector('.busy-banner') !== null);
    // The request handler may be scheduled after the UI updates.
    for (let i = 0; i < 100 && !state.releaseCreate; i++) await new Promise(ok => setTimeout(ok, 20));
    assert.ok(state.releaseCreate); state.releaseCreate();
    await see(page, 'Ticket details');
    await click(page, 'Load history');
    await see(page, original.content);
    await page.getByLabel('Add customer follow-up').fill('Follow-up synthetic question');
    await click(page, 'Save message');
    await see(page, 'Message saved. Load history to see the updated conversation.');
    await click(page, 'Load history');
    await see(page, 'Follow-up synthetic question');
    await click(page, 'Mark resolved');
    await page.getByRole('button',{name:'Reopen ticket',exact:true}).waitFor();
    assert.equal(await page.getByLabel('Add customer follow-up').count(), 0);
    await click(page, 'Reopen ticket');
    await page.getByRole('button',{name:'Mark resolved',exact:true}).waitFor();
    assert.equal(postCount(state,'/drafts'), 0);
    await page.getByRole('button',{name:'Generate / retrieve AI draft',exact:true}).first().click();
    await see(page,'Saved draft');
    assert.equal(postCount(state,'/drafts'),1);
    await click(page,'Open review');
    await see(page,'Internal draft review');
    assert.equal(await page.locator('.message-card img').count(),0);
    assert.equal(await page.getByRole('button',{name:'Approve final response'}).isDisabled(),true);
    const response = page.getByLabel('Final reviewer-authored response');
    const verified = page.getByRole('checkbox');
    await response.fill('Reviewed synthetic policy response.');
    await verified.check();
    await response.fill('Final reviewed synthetic policy response.');
    assert.equal(await verified.isChecked(),false);
    assert.equal(await page.getByRole('button',{name:'Approve final response'}).isDisabled(),true);
    await verified.check();
    await click(page,'Approve final response');
    await see(page,'Review audit');
    assert.equal(await page.getByRole('button',{name:'Approve final response'}).count(),0);
    assert.deepEqual(state.calls.find(c=>c.path.endsWith('/decision')).body,
      {decision:'approved',approved_text:'Final reviewed synthetic policy response.',verified:true});
    await click(page,'Retrieve approved response');
    await see(page,'Final reviewed synthetic policy response.');
    assert.equal(postCount(state,'/decision'),1);
    await click(page,'Sign out');
    await page.getByLabel('Agent API key').waitFor();
    assert.equal(await page.getByText('Final reviewed synthetic policy response.',{exact:true}).count(),0);
    assert.equal(await page.getByLabel('Agent API key').inputValue(),'');
    await page.reload();
    assert.equal(await page.getByLabel('Agent API key').inputValue(),'');
    await connect(page);
    await see(page,T.slice(0,8)); // fixture persists across UI sessions
    assert.equal(postCount(state,'/drafts'),1);
  });
});

test('browser: queue, missing source gate, uncertain decision, reload and rejection', async () => {
  await scenario(async ({page,state}) => {
    await connect(page); await click(page,'Review queue'); await click(page,'Load queue');
    await click(page,'Review'); await see(page,'Internal draft review');
    await page.getByLabel('Final reviewer-authored response').fill('Not yet verified.');
    assert.equal(await page.getByRole('checkbox').isDisabled(),true);
    assert.equal(await page.getByRole('button',{name:'Approve final response'}).isDisabled(),true);
    state.failNext = {path:'/api/v1/reviews/'+D+'/decision',status:503};
    page.once('dialog',d=>d.accept());
    await click(page,'Reject draft'); await page.getByRole('alert').waitFor();
    assert.equal(await page.getByRole('button',{name:'Reject draft'}).isDisabled(),true);
    assert.equal(postCount(state,'/decision'),1);
    await click(page,'Reload draft'); await see(page,'Internal draft review');
    page.once('dialog',d=>d.accept());
    await click(page,'Reject draft'); await see(page,'Review audit');
    assert.equal(state.review.decision,'rejected');
    assert.equal(await page.getByRole('button',{name:'Retrieve approved response'}).count(),0);
    assert.equal(await page.getByRole('button',{name:'Reject draft'}).count(),0);
    assert.equal(postCount(state,'/drafts'),0);
  }, {seeded:true});
});

test('browser: rate limit, authorization loss and mobile layout', async () => {
  await scenario(async ({page,state}) => {
    await connect(page);
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth+1),true);
    state.failNext = {path:'/api/v1/tickets',status:429,headers:{'Retry-After':'12'}};
    await click(page,'Refresh'); await page.getByRole('alert').waitFor();
    assert.match(await page.getByRole('alert').innerText(),/12 seconds/);
    assert.doesNotMatch(await page.getByRole('alert').innerText(),/UNSAFE_INTERNAL_MARKER/);
    const calls = state.calls.length;
    await click(page,'Refresh'); await page.waitForFunction(() => !document.querySelector('.busy-banner'));
    await see(page,T.slice(0,8));
    assert.equal(state.calls.length,calls+1);
    state.failNext = {path:'/api/v1/tickets',status:401};
    await click(page,'Refresh'); await page.getByLabel('Agent API key').waitFor();
    assert.equal(await page.getByText(T.slice(0,8),{exact:true}).count(),0);
    assert.equal(await page.getByLabel('Agent API key').inputValue(),'');
    assert.equal(postCount(state,'/drafts'),0);
  }, {seeded:true,width:390});
});
