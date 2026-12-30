import React, { useEffect, useRef, useState } from 'react';
import { api, ApiError, isAgentKey } from './api.js';
import { sourceForReview, canApproveReview } from './reviewState.js';

const labels = { '': 'All tickets', open: 'Open', resolved: 'Resolved' };
const dateFormat = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' });
function label(value) {
  return typeof value === 'string' && value ? value.replaceAll('_', ' ') : '—';
}
function date(value) {
  const parsed = new Date(value);
  return typeof value === 'string' && Number.isFinite(parsed.getTime()) ? dateFormat.format(parsed) : '—';
}
function Chip({ value }) {
  const colors = { open: 'chip-open', resolved: 'chip-resolved', Critical: 'chip-critical',
    High: 'chip-high', Medium: 'chip-medium', Low: 'chip-low' };
  return <span className={'chip ' + (colors[value] || 'chip-neutral')}>{label(value)}</span>;
}
function Metric({ name, value, detail }) {
  return <div className="metric"><p>{name}</p><strong>{value}</strong><span>{detail}</span></div>;
}

function Pager({ data, busy, onPage }) {
  return <div className="pagination mt-3">
    <p>{data.total_pages ? 'Page ' + data.page + ' of ' + data.total_pages : '0 pages'} · {data.total} records</p>
    <div className="flex gap-2"><button className="secondary" disabled={busy || data.page <= 1} onClick={() => onPage(data.page - 1)}>Previous</button>
    <button className="secondary" disabled={busy || data.page >= Math.min(10000, data.total_pages)} onClick={() => onPage(data.page + 1)}>Next</button></div>
  </div>;
}

export default function App() {
  // In-memory only. Never write an agent key to a URL, storage, bundle or logs.
  const keyRef = useRef(null);
  const inputRef = useRef(null);
  const busyRef = useRef(false);
  const [focusTarget, setFocusTarget] = useState('');
  const [action, setAction] = useState('');
  const [busy, setBusy] = useState(false);
  const [connected, setConnected] = useState(false);
  const [service, setService] = useState('Not checked');
  const [error, setError] = useState('');
  const [data, setData] = useState(null);
  const [filter, setFilter] = useState('');
  const [ticket, setTicket] = useState(null);
  const [history, setHistory] = useState(null);
  const [queue, setQueue] = useState(null);
  const [draft, setDraft] = useState(null);
  const [savedDraft, setSavedDraft] = useState(null);
  const [query, setQuery] = useState('');
  const [followup, setFollowup] = useState('');
  const [lookup, setLookup] = useState('');
  const [approvedText, setApprovedText] = useState('');
  const [verified, setVerified] = useState(false);
  const [approved, setApproved] = useState(null);
  const [decisionLocked, setDecisionLocked] = useState(false);
  const [notice, setNotice] = useState('');
  const [ticketStale, setTicketStale] = useState(false);
  const [view, setView] = useState('tickets');

  // Focus only on explicit navigation; no effects perform network requests.
  useEffect(() => {
    if (focusTarget && !busy) {
      document.getElementById(focusTarget)?.focus();
      setFocusTarget('');
    }
  }, [focusTarget, busy]);

  function resetReview() {
    setDraft(null); setSavedDraft(null); setApproved(null); setApprovedText('');
    setVerified(false); setDecisionLocked(false); setLookup('');
  }

  function clearSession() {
    keyRef.current = null;
    setConnected(false);
    setData(null);
    setFilter('');
    setTicket(null); setHistory(null); setQueue(null); resetReview();
    setQuery(''); setFollowup(''); setNotice(''); setTicketStale(false); setView('tickets'); setFocusTarget('');
    if (inputRef.current) inputRef.current.value = '';
  }
  async function perform(fn, description = 'Loading records', mutation = false) {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusy(true);
    setAction(description);
    setError('');
    setNotice('');
    try { await fn(); }
    catch (err) {
      if (err instanceof ApiError && [401, 403].includes(err.status)) clearSession();
      const message = err instanceof ApiError ? err.message : 'Request failed. Try again.';
      setFocusTarget('request-error');
      setError(mutation && ![401, 403, 422, 429].includes(err?.status) ?
        message + ' Check the latest records before repeating the operation.' : message);
    } finally { busyRef.current = false; setBusy(false); setAction(''); }
  }
  async function checkService() {
    setService('Checking');
    try {
      await api.health();
      await api.info();
      setService('Online');
    } catch (err) {
      setService('Unavailable');
      throw err;
    }
  }
  function connect(event) {
    event.preventDefault();
    const key = inputRef.current?.value || '';
    if (inputRef.current) inputRef.current.value = '';
    if (!isAgentKey(key)) { setError('Enter a valid agent API key (32–128 characters).'); return; }
    perform(async () => {
      clearSession();
      await checkService();
      const page = await api.tickets(key);
      keyRef.current = key;
      setData(page);
      setConnected(true); setFocusTarget('workspace-title');
    }, 'Connecting to SupportIQ');
  }
  function load(page = 1, status = filter) {
    if (!keyRef.current) return;
    perform(async () => {
      const result = await api.tickets(keyRef.current, { page, pageSize: 20, status });
      setData(result);
      setFilter(status);
      setTicketStale(false);
    }, 'Loading ticket list');
  }
  // One user action at a time; mutations are never automatically retried.
  function createTicket(event) {
    event.preventDefault();
    perform(async () => {
      const created = await api.createTicket(keyRef.current, query);
      setTicket(created); setHistory(null); resetReview();
      setQuery(''); setFollowup(''); setTicketStale(true);
      setNotice('Ticket saved. Load its message history to continue. Refresh the list when ready.');
      setFocusTarget('ticket-title');
    }, 'Classifying and saving ticket', true);
  }
  function openTicket(id, preserveReview = false) {
    perform(async () => {
      const selected = await api.ticket(keyRef.current, id);
      setTicket(selected); setHistory(null); setFollowup(''); setVerified(false);
      if (!preserveReview) resetReview();
      setView('tickets');
      setFocusTarget('ticket-title');
      // Separate explicit history request avoids hidden fan-out and rate-limit pressure.
    }, 'Loading ticket details');
  }
  function loadHistory(page = 1) {
    if (!ticket) return;
    perform(async () => {
      setVerified(false);
      setHistory(await api.messages(keyRef.current, ticket.id, { page }));
    }, 'Loading message history');
  }
  function addMessage(event) {
    event.preventDefault();
    if (!ticket || ticket.status !== 'open') return;
    perform(async () => {
      await api.addMessage(keyRef.current, ticket.id, followup);
      setFollowup(''); setHistory(null); setVerified(false);
      setNotice('Message saved. Load history to see the updated conversation.');
    }, 'Saving follow-up', true);
  }
  function changeStatus(status) {
    if (!ticket) return;
    perform(async () => {
      setTicket(await api.changeStatus(keyRef.current, ticket.id, status));
      setTicketStale(true); setNotice('Ticket status updated. No response was sent.');
    }, 'Updating ticket status', true);
  }
  function generate(message) {
    if (!ticket || ticket.status !== 'open' || message.ticket_id !== ticket.id) return;
    perform(async () => {
      setApproved(null); setDraft(null); setVerified(false); setSavedDraft(null);
      const result = await api.generateDraft(keyRef.current, ticket.id, message.id);
      setSavedDraft(result); setQueue(null);
      setNotice('Draft record available. Open it for review. Nothing has been sent.');
      setFocusTarget('saved-draft-title');
    }, 'Generating or retrieving AI draft', true);
  }
  function loadQueue(page = 1) {
    perform(async () => {
      setQueue(await api.reviews(keyRef.current, { page }));
      setView('reviews');
    }, 'Loading review queue');
  }
  function openReview(id) {
    perform(async () => {
      // Clear previous draft and verification before fetching another review.
      resetReview();
      setLookup(id);
      const result = await api.review(keyRef.current, id);
      setDraft(result); setSavedDraft(result);
      setApprovedText(''); setLookup(id);
      setView('reviews'); setFocusTarget('review-title');
    }, 'Loading draft review');
  }
  const sourceMessage = sourceForReview(draft, ticket, history);
  const canApprove = canApproveReview({ draft, source: sourceMessage,
    text: approvedText, verified, locked: decisionLocked });
  function decide(decision) {
    if (!draft || draft.review_status !== 'pending' || decisionLocked) return;
    if (decision === 'approved' && !canApprove) return;
    if (decision === 'rejected' && !window.confirm('Reject this draft permanently? Nothing will be sent.')) return;
    perform(async () => {
      // A failure may have occurred after the server committed. Reload before another decision.
      setDecisionLocked(true); setVerified(false); setApproved(null);
      const record = decision === 'approved'
        ? await api.decide(keyRef.current, draft.id, decision, approvedText, true)
        : await api.decide(keyRef.current, draft.id, decision);
      setDraft({ ...draft, review_status: record.decision, review: record });
      setSavedDraft({ ...draft, review_status: record.decision });
      setApprovedText(''); setQueue(null);
      setNotice('Review decision saved. No response was sent.');
    }, 'Saving review decision', true);
  }
  function loadApproved() {
    if (draft?.review_status !== 'approved') return;
    perform(async () => {
      setApproved(null);
      const result = await api.approvedResponse(keyRef.current, draft.id);
      if (result.review_id !== draft.review?.id) throw new ApiError('Review record changed. Reload the draft.');
      setApproved(result);
    }, 'Retrieving approved response');
  }

  const rows = data?.items || [];
  const currentPage = data?.page || 1;
  const lastPage = data?.total_pages || 0;
  const open = rows.filter(row => row.status === 'open').length;
  const resolved = rows.filter(row => row.status === 'resolved').length;

  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[242px_1fr]">
      <aside className="sidebar lg:sticky lg:top-0 lg:h-screen">
        <div className="brand"><span className="brand-mark" aria-hidden="true">S</span><div><strong>SupportIQ</strong><p>Agent workspace</p></div></div>
        <nav aria-label="Workspace navigation" className="flex flex-wrap gap-2 lg:flex-col">
          <button className={'nav-link ' + (view === 'tickets' ? 'active' : '')} disabled={busy} aria-current={view === 'tickets' ? 'page' : undefined}
            onClick={() => { setView('tickets'); setFocusTarget('workspace-title'); }}><span aria-hidden="true">▤</span> Tickets</button>
          <button className={'nav-link ' + (view === 'reviews' ? 'active' : '')} disabled={!connected || busy} aria-current={view === 'reviews' ? 'page' : undefined}
            onClick={() => { setView('reviews'); setFocusTarget('workspace-title'); }}><span aria-hidden="true">✓</span> Review queue</button>
          <a className="nav-link" href="#connection"><span aria-hidden="true">◉</span> Connection</a>
        </nav>
        <div className="sidebar-footer"><span className="tiny-dot"></span><div><strong>Manual review</strong><p>Automatic replies disabled</p></div></div>
      </aside>
      <main className="min-w-0">
        <header className="topbar"><div className="text-sm font-semibold text-slate-500">Workspace <span className="mx-2 text-slate-300">/</span> <span className="text-slate-900">{view === 'reviews' ? 'Human review' : 'Tickets'}</span></div>
          <div className="flex flex-wrap items-center gap-3"><span className="status-pill"><i className={service === 'Online' ? 'online-dot' : 'neutral-dot'} />{service}</span>
            {connected && <button className="secondary" disabled={busy} onClick={() => { clearSession(); setError(''); }}>Sign out</button>}
          </div>
        </header>
        <div className="content max-w-[1440px] mx-auto">
          <section className="flex flex-wrap items-end justify-between gap-4 mb-7">
            <div><p className="eyebrow">Support operations</p><h1 id="workspace-title" tabIndex={-1} className="text-3xl sm:text-4xl font-semibold tracking-tight">{view === 'reviews' ? 'Human review' : 'Ticket workspace'}</h1><p className="muted mt-2">Review and organize customer support requests.</p></div>
            <button className="secondary" disabled={busy} onClick={() => perform(checkService, 'Checking service')}>Check service</button>
          </section>
          <section id="connection" className="panel connection">
            <div><h2 className="text-base font-semibold">{connected ? 'Agent access active' : 'Connect as an agent'}</h2>
              <p className="muted mt-1">{connected ? 'Your ticket requests are authenticated. Credentials are cleared on sign-out or reload.' : 'Enter the existing agent API key to retrieve tickets. The key is held in browser memory only.'}</p>
            </div>
            {!connected && <form onSubmit={connect} className="connect-form">
              <label htmlFor="agent-key" className="field-label">Agent API key</label>
              <div className="flex flex-wrap gap-2"><input ref={inputRef} id="agent-key" name="agent-key" type="password" autoComplete="off" autoCapitalize="none" spellCheck={false} required disabled={busy} placeholder="Enter agent key" />
              <button className="primary" disabled={busy}>{busy ? 'Working…' : 'Connect'}</button></div>
            </form>}
            {connected && <span className="chip chip-open">Authenticated</span>}
          </section>
          <div className="feedback-stack">
            {error && <div id="request-error" tabIndex={-1} role="alert" className="alert">{error}</div>}
            {notice && <div role="status" className="notice">{notice}</div>}
            {busy && <div role="status" className="busy-banner"><span className="spinner" aria-hidden="true"/>{action}… Please wait.</div>}
          </div>
          {view === 'tickets' && <section id="tickets" className="mt-7">
            {connected && <form onSubmit={createTicket} className="panel workflow-panel mb-5">
              <h2 className="font-semibold text-lg">Create ticket</h2>
              <label htmlFor="new-ticket" className="field-label mt-3">Customer message</label>
              <textarea id="new-ticket" rows={3} maxLength={10000} required value={query}
                disabled={busy} onChange={e => setQuery(e.target.value)} placeholder="Describe the customer request…" />
              <div className="flex flex-wrap justify-between items-center gap-2 mt-3">
                <p className="muted">Stores the message and classifies the ticket. No AI draft is generated.</p>
                <button className="primary" disabled={busy || !query.trim()}>Create ticket</button>
              </div>
            </form>}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-5">
              <Metric name="Matching tickets" value={data ? data.total : '—'} detail={ticketStale ? 'Refresh needed' : labels[filter]} />
              <Metric name="Open" value={data ? open : '—'} detail={ticketStale ? 'Refresh needed' : 'On the current page'} />
              <Metric name="Resolved" value={data ? resolved : '—'} detail={ticketStale ? 'Refresh needed' : 'On the current page'} />
            </div>
            <div className="panel">
              <div className="table-heading"><div><h2 className="font-semibold text-xl">Tickets</h2><p className="muted mt-1">Classification, priority, SLA and status.</p></div>
                <button className="secondary" disabled={!connected || busy} onClick={() => load(currentPage)}>Refresh</button>
              </div>
              {ticketStale && <p className="muted px-5 pb-3">List may be out of date. Refresh to reconcile saved changes.</p>}
              <div className="filters" role="group" aria-label="Ticket status filter">
                {Object.entries(labels).map(([value, name]) => <button key={value} aria-pressed={filter === value} className={'filter ' + (filter === value ? 'selected' : '')} disabled={!connected || busy} onClick={() => load(1, value)}>{name}</button>)}
              </div>
              <div className="overflow-x-auto ticket-table" tabIndex={0} role="region" aria-label="Scrollable ticket list"><table className="w-full text-left min-w-[760px]"><thead><tr>
                <th>Ticket / created</th><th>Intent / category</th><th>Priority</th><th>Sentiment</th><th>SLA</th><th>Status</th>
              </tr></thead><tbody>
                {rows.map(ticket => <tr key={ticket.id}><td><button className="record-link font-mono" disabled={busy} title={ticket.id} onClick={() => openTicket(ticket.id)}>{ticket.id.slice(0, 8)}</button><span className="table-sub">{date(ticket.created_at)}</span></td>
                  <td><span className="capitalize font-medium">{label(ticket.intent)}</span><span className="table-sub">{label(ticket.category)}</span></td>
                  <td><Chip value={ticket.priority} /></td><td>{label(ticket.sentiment)}</td>
                  <td>{typeof ticket.sla_minutes === 'number' ? ticket.sla_minutes + ' min' : '—'}</td><td><Chip value={ticket.status} /></td></tr>)}
              </tbody></table></div>
              {!rows.length && <div className="empty"><div className="empty-icon" aria-hidden="true">▤</div><h3>{!connected ? 'Connect to view tickets' : 'No tickets found'}</h3><p>{!connected ? 'Authenticate with the agent key to load your PostgreSQL records.' : 'No records match this page and status filter.'}</p></div>}
              <div className="pagination"><p>{data ? (lastPage ? 'Page ' + currentPage + ' of ' + lastPage : '0 pages') + ' · ' + data.total + ' matching' : 'Not connected'}</p>
                <div className="flex gap-2"><button className="secondary" disabled={!connected || busy || currentPage <= 1} onClick={() => load(currentPage - 1)}>Previous</button>
                <button className="secondary" disabled={!connected || busy || currentPage >= Math.min(lastPage, 10000)} onClick={() => load(currentPage + 1)}>Next</button></div>
              </div>
            </div>
          </section>}
          {connected && view === 'tickets' && ticket && <section className="panel workflow-panel mt-5" aria-label="Selected ticket">
            <div className="flex flex-wrap justify-between items-start gap-3">
              <div><h2 id="ticket-title" tabIndex={-1} className="text-xl font-semibold">Ticket details</h2><p className="record-id">{ticket.id}</p></div>
              <div className="flex gap-2 items-center"><Chip value={ticket.status}/>
                <button className="secondary" disabled={busy} onClick={() => changeStatus(ticket.status === 'open' ? 'resolved' : 'open')}>
                  {ticket.status === 'open' ? 'Mark resolved' : 'Reopen ticket'}</button></div>
            </div>
            <div className="detail-grid mt-4">
              <div><span>Intent</span><strong>{label(ticket.intent)}</strong></div>
              <div><span>Category</span><strong>{label(ticket.category)}</strong></div>
              <div><span>Confidence</span><strong>{typeof ticket.confidence === 'number' ? (ticket.confidence * 100).toFixed(1) + '%' : '—'}</strong></div>
              <div><span>Priority</span><Chip value={ticket.priority}/></div>
              <div><span>Sentiment</span><strong>{label(ticket.sentiment)}</strong></div>
              <div><span>SLA</span><strong>{ticket.sla_minutes == null ? '—' : ticket.sla_minutes + ' min'}</strong></div>
            </div>
            <div className="section-rule mt-5">
              <div className="flex flex-wrap justify-between items-center gap-2"><h3 className="font-semibold">Message history</h3>
                <button className="secondary" disabled={busy} onClick={() => loadHistory(history?.page || 1)}>{history ? 'Refresh history' : 'Load history'}</button></div>
              {!history && <p className="muted mt-3">Load the saved customer messages to continue.</p>}
              {history?.items.map(message => <article className="message-card mt-3" key={message.id}>
                <div className="flex flex-wrap justify-between gap-2"><strong>Customer message</strong><span className="muted">{date(message.created_at)}</span></div>
                <p className="whitespace-pre-wrap break-words mt-2">{message.content}</p><p className="record-id">{message.id}</p>
                <div className="flex flex-wrap justify-end gap-2 mt-3">
                  {savedDraft?.message_id === message.id ?
                    <button className="secondary" disabled={busy} onClick={() => openReview(savedDraft.id)}>Open saved draft</button> :
                    <button className="secondary" disabled={busy || ticket.status !== 'open'} onClick={() => generate(message)}>
                      Generate / retrieve AI draft</button>}
                </div>
              </article>)}
              {history && <Pager data={history} busy={busy} onPage={loadHistory}/>}
              {ticket.status === 'open' ? <form onSubmit={addMessage} className="mt-4">
                <label htmlFor="followup" className="field-label">Add customer follow-up</label>
                <textarea id="followup" rows={3} maxLength={10000} required value={followup} disabled={busy} onChange={e => setFollowup(e.target.value)}/>
                <button className="primary mt-2" disabled={busy || !followup.trim()}>Save message</button>
              </form> : <p className="muted mt-3">Reopen this ticket to add messages or generate a draft.</p>}
              <p className="muted mt-3">Draft generation may use Gemini only when no saved draft exists. It never sends a reply.</p>
            </div>
          </section>}
          {connected && view === 'reviews' && <section className="panel workflow-panel mt-5">
            <div className="flex flex-wrap justify-between items-center gap-2"><div><h2 className="text-xl font-semibold">Pending review queue</h2><p className="muted">Only authorized agents can inspect or decide drafts.</p></div>
              <button className="secondary" disabled={busy} onClick={() => loadQueue(queue?.page || 1)}>{queue ? 'Refresh queue' : 'Load queue'}</button></div>
            {!queue && <p className="muted mt-4">Load the queue to see current pending drafts.</p>}
            {queue && !queue.items.length && <p className="muted mt-4">No pending drafts on this page.</p>}
            {queue?.items.map(item => <article className="queue-row" key={item.id}>
              <div><strong>Draft {item.id.slice(0, 8)}</strong><p className="record-id">{item.id}</p><p className="muted">Ticket {item.ticket_id.slice(0, 8)} · {date(item.created_at)}</p></div>
              <span className="chip chip-medium">{label(item.grounding_status)}</span>
              <button className="secondary" disabled={busy} onClick={() => openReview(item.id)}>Review</button>
            </article>)}
            {queue && <Pager data={queue} busy={busy} onPage={loadQueue}/>}
            <form className="section-rule mt-4" onSubmit={e => { e.preventDefault(); openReview(lookup.trim()); }}>
              <label htmlFor="lookup" className="field-label">Find a draft by ID (including past decisions)</label>
              <div className="flex flex-wrap gap-2"><input id="lookup" value={lookup} disabled={busy} required onChange={e => setLookup(e.target.value)} placeholder="Draft UUID"/>
                <button className="secondary" disabled={busy || !lookup.trim()}>Find draft</button></div>
            </form>
          </section>}
          {connected && savedDraft && !draft && <section className="panel workflow-panel mt-5">
            <h2 id="saved-draft-title" tabIndex={-1} className="font-semibold">Saved draft</h2><p className="record-id">{savedDraft.id}</p>
            <p className="muted">Review status: {label(savedDraft.review_status)}</p>
            <button className="primary mt-3" disabled={busy} onClick={() => openReview(savedDraft.id)}>Open review</button>
          </section>}
          {connected && draft && <section className="panel workflow-panel mt-5" aria-label="Draft review">
            <div className="flex flex-wrap items-start justify-between gap-3"><div><h2 id="review-title" tabIndex={-1} className="text-xl font-semibold">Internal draft review</h2>
              <p className="record-id">Draft: {draft.id}</p><p className="record-id">Message: {draft.message_id}</p></div>
              <div className="flex flex-wrap gap-2"><span className={'chip ' + (draft.review_status === 'pending' ? 'chip-medium' : 'chip-neutral')}>{draft.review_status}</span>
                <button className="secondary" disabled={busy} onClick={() => openReview(draft.id)}>Reload draft</button></div></div>
            <div className="notice mt-4">Internal AI suggestion only. Grounding is an automated assessment, not approval. Nothing is sent automatically.</div>
            <div className="section-rule mt-4">
              <h3 className="font-semibold">Source customer message</h3>
              {sourceMessage ? <p className="message-card whitespace-pre-wrap break-words mt-2">{sourceMessage.content}</p> :
                <div><p className="muted mt-2">Open the source ticket and load the message-history page containing this message ID before approving.</p>
                  <button className="secondary mt-2" disabled={busy} onClick={() => openTicket(draft.ticket_id, true)}>Open source ticket</button></div>}
            </div>
            <div className="detail-grid mt-4">
              <div><span>Grounding</span><strong>{label(draft.grounding_status)}</strong></div>
              <div><span>Evidence sufficient</span><strong>{draft.evidence_sufficient ? 'Reported sufficient' : 'Not established'}</strong></div>
              <div><span>Review</span><strong>Human approval required</strong></div>
            </div>
            <h3 className="font-semibold mt-5">AI draft (not approved text)</h3>
            <p className="message-card whitespace-pre-wrap break-words mt-2">{draft.answer}</p>
            <h3 className="font-semibold mt-4">Cited policy references</h3>
            {draft.citations.length ? <ul className="citation-list mt-2">{draft.citations.map((c, i) => <li key={i}>{c}</li>)}</ul> : <p className="muted">No references recorded.</p>}
            <p className="muted mt-2">Compare these references with the versioned ShopEase policy documents in the knowledge base. Reference IDs alone are not proof of correctness.</p>
            {draft.review_status === 'pending' && <div className="section-rule mt-4">
              <label htmlFor="approved-text" className="field-label">Final reviewer-authored response</label>
              <textarea rows={5} id="approved-text" maxLength={10000} value={approvedText} disabled={busy || decisionLocked}
                onChange={e => { setApprovedText(e.target.value); setVerified(false); }} placeholder="Write or edit a verified response…" />
              <button className="secondary mt-2" disabled={busy || decisionLocked} onClick={() => { setApprovedText(draft.answer); setVerified(false); }}>Use draft as starting text</button>
              <label className="verification mt-3"><input type="checkbox" checked={verified}
                disabled={busy || decisionLocked || !sourceMessage || !approvedText.trim()} onChange={e => setVerified(e.target.checked)}/>
                I checked the source question, policy facts, safety and relevance of this exact final text.</label>
              {decisionLocked && <p className="muted mt-2">Reload the draft before making another decision.</p>}
              <div className="flex flex-wrap gap-2 mt-4"><button className="primary" disabled={busy || !canApprove} onClick={() => decide('approved')}>Approve final response</button>
                <button className="danger" disabled={busy || decisionLocked} onClick={() => decide('rejected')}>Reject draft</button></div>
              <p className="muted mt-2">Decisions are final. Approval stores a response; it does not deliver it.</p>
            </div>}
            {draft.review && <div className="section-rule mt-4"><h3 className="font-semibold">Review audit</h3>
              <p className="muted">{label(draft.review.decision)} · Role: {draft.review.reviewer} · {date(draft.review.reviewed_at)}</p>
              <p className="record-id">Review ID: {draft.review.id}</p>
              {draft.review_status === 'approved' && <button className="secondary mt-3" disabled={busy} onClick={loadApproved}>Retrieve approved response</button>}
              {approved && <div className="approved-card mt-3"><strong>Approved response (not sent)</strong><p className="whitespace-pre-wrap break-words mt-2">{approved.message}</p></div>}
            </div>}
          </section>}
          <footer className="mt-6 muted text-xs">Agent-only workspace · Human approval required for all generated responses.</footer>
        </div>
      </main>
    </div>
  );
}
