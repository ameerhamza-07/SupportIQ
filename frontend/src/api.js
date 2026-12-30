export class ApiError extends Error {
  constructor(message, status = 0, retryAfter = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.retryAfter = retryAfter;
  }
}
const messages = {
  400: 'Invalid request.',
  401: 'Authentication failed. Enter the agent API key.',
  403: 'Access denied. This workspace requires an agent key.',
  404: 'The requested resource was not found.',
  409: 'The request conflicts with the current record.',
  422: 'The request could not be processed safely.',
  429: 'Request limit reached. Wait before trying again.',
  503: 'SupportIQ is busy or unavailable. Try again later.'
};
const badResponse = () => new ApiError('Unexpected API response. Check the backend version.');
export const isAgentKey = key => typeof key === 'string' && /^[A-Za-z0-9_-]{32,128}$/.test(key);

function validPage(page, pageSize, status) {
  return Number.isInteger(page) && page >= 1 && page <= 10000 &&
    Number.isInteger(pageSize) && pageSize >= 1 && pageSize <= 100 &&
    ['', 'open', 'resolved'].includes(status);
}

// API paths are constructed only from validated UUIDs, never arbitrary URLs.
const isId = value => typeof value === 'string' &&
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(value);
const validDate = value => typeof value === 'string' && Number.isFinite(Date.parse(value));
const manualOnly = value => value?.requires_human_review === true &&
  value?.automatic_response_allowed === false;
function checkedId(id) {
  if (!isId(id)) throw new ApiError('Invalid record ID.');
  return id;
}
const ticketPath = id => '/api/v1/tickets/' + checkedId(id);
const reviewPath = id => '/api/v1/reviews/' + checkedId(id);
function checkedText(value) {
  if (typeof value !== 'string' || !value.trim() || value.trim().length > 10000)
    throw new ApiError('Enter text between 1 and 10,000 characters.');
  return value.trim();
}
function pageQuery(page, pageSize) {
  if (!validPage(page, pageSize, '')) throw new ApiError('Invalid page.');
  return '?' + new URLSearchParams({ page: String(page), page_size: String(pageSize) });
}
function requirePage(result, page, pageSize, validRow) {
  if (!Array.isArray(result?.items) || result.page !== page || result.page_size !== pageSize ||
      !Number.isSafeInteger(result.total) || result.total < 0 ||
      result.total_pages !== Math.ceil(result.total / pageSize) ||
      result.items.length > pageSize || !result.items.every(validRow) ||
      new Set(result.items.map(row => row.id)).size !== result.items.length) throw badResponse();
  return result;
}
function requireTicket(result, expected) {
  if (!isId(result?.id) || (expected !== undefined && result.id !== expected) ||
      !validDate(result.created_at) || !['open', 'resolved'].includes(result.status) ||
      !manualOnly(result)) throw badResponse();
  return result;
}
const validMessage = (row, ticketId) => isId(row?.id) && row.ticket_id === ticketId &&
  validDate(row.created_at) && typeof row.content === 'string' && !!row.content.trim();
const validDraft = row => isId(row?.id) && isId(row.ticket_id) && isId(row.message_id) &&
  validDate(row.created_at) && manualOnly(row) && typeof row.evidence_sufficient === 'boolean' &&
  typeof row.grounding_status === 'string' && ['pending', 'approved', 'rejected'].includes(row.review_status);
const validReview = (row, id, decision) => isId(row?.id) && row.draft_id === id &&
  row.decision === decision && row.reviewer === 'agent' && validDate(row.reviewed_at);

export function decisionBody(decision, approvedText, verified) {
  if (decision === 'approved' && verified === true)
    return { decision, approved_text: checkedText(approvedText), verified: true };
  if (decision === 'rejected' && approvedText === undefined && verified === undefined)
    return { decision };
  throw new ApiError('Explicit verified text is required for approval; rejection cannot contain approved text.');
}

export function createApi(fetcher = globalThis.fetch) {
  async function request(path, { key, protectedRoute = true, method = 'GET', body, timeout = 15000 } = {}) {
    const headers = { Accept: 'application/json' };
    if (protectedRoute) {
      if (!isAgentKey(key)) throw new ApiError('Enter a valid agent API key.');
      headers['X-API-Key'] = key;
    }
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    let response;
    try {
      response = await fetcher(path, {
        method, headers, cache: 'no-store', redirect: 'error',
        credentials: 'omit', signal: AbortSignal.timeout(timeout),
        ...(body === undefined ? {} : { body: JSON.stringify(body) })
      });
    } catch {
      throw new ApiError(method === 'GET' ? 'Cannot reach SupportIQ. Check the local backend.' :
        'Request outcome is uncertain. Refresh the records before repeating this action.');
    }
    if (!response.ok) {
      // Never expose exception details, raw response bodies or request headers.
      const wait = response.headers.get('Retry-After');
      const retryAfter = wait && /^\d{1,5}$/.test(wait) && Number(wait) > 0 ? Number(wait) : null;
      let message = messages[response.status] || 'SupportIQ request failed.';
      if ([429, 503].includes(response.status) && retryAfter)
        message += ' Wait ' + retryAfter + ' seconds before trying again.';
      if (method !== 'GET' && response.status >= 500)
        message += ' Refresh records before repeating this action; the outcome may be uncertain.';
      throw new ApiError(message, response.status, retryAfter);
    }
    try { return await response.json(); } catch {
      if (method !== 'GET') throw new ApiError('Request outcome is uncertain. Refresh the records before repeating this action.');
      throw badResponse();
    }
  }
  return {
    async health() {
      const result = await request('/health', { protectedRoute: false });
      if (result?.status !== 'ok' || result?.check !== 'liveness') throw badResponse();
      return result;
    },
    async info() {
      const result = await request('/api/v1/info', { protectedRoute: false });
      if (result?.service !== 'SupportIQ' || result?.api_version !== 'v1' ||
          result?.review_mode !== 'manual_only' || result?.automatic_response_allowed !== false) {
        throw badResponse();
      }
      return result;
    },
    async tickets(key, { page = 1, pageSize = 20, status = '' } = {}) {
      if (!validPage(page, pageSize, status)) throw new ApiError('Invalid page or filter.');
      const params = new URLSearchParams({ page: String(page), page_size: String(pageSize) });
      if (status) params.set('status', status);
      const result = await request('/api/v1/tickets?' + params, { key });
      return requirePage(result, page, pageSize, row => {
        try { requireTicket(row); return !status || row.status === status; }
        catch { return false; }
      });
    },
    async createTicket(key, query) {
      const result = await request('/api/v1/tickets', { key, method: 'POST',
        body: { query: checkedText(query) }, timeout: 120000 });
      return requireTicket(result);
    },
    async ticket(key, id) {
      return requireTicket(await request(ticketPath(id), { key }), id);
    },
    async messages(key, id, { page = 1, pageSize = 20 } = {}) {
      const path = ticketPath(id) + '/messages' + pageQuery(page, pageSize);
      return requirePage(await request(path, { key }), page, pageSize,
        row => validMessage(row, id));
    },
    async addMessage(key, id, query) {
      const result = await request(ticketPath(id) + '/messages', {
        key, method: 'POST', body: { query: checkedText(query) } });
      if (!validMessage(result, id)) throw badResponse();
      return result;
    },
    async changeStatus(key, id, status) {
      if (!['open', 'resolved'].includes(status)) throw new ApiError('Invalid ticket status.');
      const result = requireTicket(await request(ticketPath(id) + '/status', {
        key, method: 'POST', body: { status } }), id);
      if (result.status !== status) throw badResponse();
      return result;
    },
    async generateDraft(key, ticketId, messageId) {
      const path = ticketPath(ticketId) + '/messages/' + checkedId(messageId) + '/drafts';
      const result = await request(path, { key, method: 'POST', timeout: 120000 });
      if (!validDraft(result) || result.ticket_id !== ticketId || result.message_id !== messageId)
        throw badResponse();
      return result;
    },
    async reviews(key, { page = 1, pageSize = 20 } = {}) {
      return requirePage(await request('/api/v1/reviews' + pageQuery(page, pageSize), { key }),
        page, pageSize, row => validDraft(row) && row.review_status === 'pending');
    },
    async review(key, id) {
      const result = await request(reviewPath(id), { key });
      if (!validDraft(result) || result.id !== id || typeof result.answer !== 'string' ||
          !Array.isArray(result.citations) || result.citations.some(c => typeof c !== 'string') ||
          (result.review_status === 'pending' ? result.review !== null :
            !validReview(result.review, id, result.review_status))) throw badResponse();
      return result;
    },
    async decide(key, id, decision, approvedText, verified) {
      const body = decisionBody(decision, approvedText, verified);
      const result = await request(reviewPath(id) + '/decision', { key, method: 'POST', body });
      if (!validReview(result, id, decision)) throw badResponse();
      return result;
    },
    async approvedResponse(key, id) {
      const result = await request(reviewPath(id) + '/approved-response', { key });
      if (result?.draft_id !== id || !isId(result.review_id) || !validDate(result.reviewed_at) ||
          typeof result.message !== 'string' || !result.message.trim() ||
          result.approved !== true || result.automatic_response_allowed !== false) throw badResponse();
      return result;
    }
  };
}
export const api = createApi();
