import React, { useState } from 'react';
import { createRoot } from 'react-dom/client';
import '../src/index.css';
import './demo.css';
import { scenarios } from './scenarios.js';
import metrics from './metrics.json';

function App(){
  const [selected,setSelected]=useState(scenarios[0].id);
  const [states,setStates]=useState({});
  const [tab,setTab]=useState('workspace');
  const item=scenarios.find(s=>s.id===selected);
  const state=states[selected] || {stage:'unreviewed'};
  function update(stage){setStates(s=>({...s,[selected]:{stage}}));}
  function reset(){setStates({});setSelected(scenarios[0].id);setTab('workspace');}
  const reviewCount=Object.values(states).filter(s=>['approved','rejected'].includes(s.stage)).length;
  return <div className="demo-shell">
    <aside className="sidebar">
      <div className="brand"><span className="brand-mark">S</span><div><strong>SupportIQ</strong><p>Agent workspace</p></div></div>
      <nav aria-label="Demo navigation">
        <button className={'nav-link '+(tab==='workspace'?'active':'')} onClick={()=>setTab('workspace')}>Tickets</button>
        <button className={'nav-link '+(tab==='evaluation'?'active':'')} onClick={()=>setTab('evaluation')}>Evaluation</button>
        <button className={'nav-link '+(tab==='architecture'?'active':'')} onClick={()=>setTab('architecture')}>Architecture</button>
      </nav>
      <div className="sidebar-footer"><span className="tiny-dot"/><div>Manual review<p>Automatic delivery disabled</p></div></div>
    </aside>
    <main>
      <header className="topbar"><strong>Portfolio / {tab==='workspace'?'Tickets':tab==='evaluation'?'Evaluation':'Architecture'}</strong><button className="secondary" onClick={reset}>Reset demo</button></header>
      <div className="content demo-content">
        <div className="demo-banner"><strong>Interactive static demo</strong><p>Fictional tickets and prewritten outputs. No live AI, credentials, database, or network API calls. Decisions exist only in this browser tab.</p></div>
        {tab==='workspace' && <>
          <h1>Ticket workspace</h1><p className="muted">Select an example and walk through analysis, evidence and human review.</p>
          <div className="demo-stats"><div className="metric"><p>Example tickets</p><strong>{scenarios.length}</strong><span>Synthetic only</span></div><div className="metric"><p>Review decisions</p><strong>{reviewCount}</strong><span>This session</span></div><div className="metric"><p>Automatic replies</p><strong>0</strong><span>Disabled</span></div></div>
          <div className="demo-workspace">
            <section className="panel demo-list"><h2>Tickets</h2>
              {scenarios.map(s=><button key={s.id} className={'ticket-select '+(s.id===selected?'chosen':'')} aria-pressed={s.id===selected} onClick={()=>setSelected(s.id)}><span>{s.id}</span><strong>{s.title}</strong><small>{states[s.id]?.stage || 'Unreviewed'}</small></button>)}
            </section>
            <section className="panel workflow-panel" aria-label="Ticket details">
              <div className="demo-heading"><div><p className="muted">{item.id}</p><h2>{item.title}</h2></div><span className="chip chip-neutral">{state.stage}</span></div>
              <h3>Source customer message (fictional)</h3><div className="message-card">{item.message}</div>
              {state.stage==='unreviewed' ? <button className="primary" onClick={()=>update(item.eligible?'pending':'escalated')}>Show illustrative analysis</button> : <>
                <h3>Illustrative classification and triage</h3><div className="detail-grid">{Object.entries({Intent:item.intent,Category:item.category,Priority:item.priority,Sentiment:item.sentiment,SLA:item.sla}).map(([k,v])=><div key={k}><span>{k}</span><strong>{v}</strong></div>)}</div>
                <div className="detail-grid"><div><span>Evidence</span><strong>{item.evidence}</strong></div><div><span>Grounding</span><strong>{item.grounding}</strong></div><div><span>Review</span><strong>Human approval required</strong></div></div>
                {item.eligible ? <>
                  <h3>Retrieved policy (fictional)</h3><div className="message-card"><strong>{item.policy}</strong><p>{item.excerpt}</p></div>
                  <h3>Prewritten AI draft — not live generation</h3><div className="message-card">{item.draft}</div>
                  {state.stage==='pending' && <div className="demo-actions"><button className="primary" onClick={()=>update('approved')}>Approve example draft</button><button className="secondary" onClick={()=>update('rejected')}>Reject draft</button></div>}
                  {state.stage==='approved' && <div role="status" className="notice">Approved locally. Nothing was sent or saved to a server.</div>}
                  {state.stage==='rejected' && <div role="status" className="notice">Rejected locally. No response sent.</div>}
                </> : <div role="status" className="notice">{item.note} No draft available for approval.</div>}
              </>}
            </section>
          </div>
        </>}
        {tab==='evaluation' && <><h1>Evaluation evidence</h1><p className="muted">Recorded historical evaluation results from the real SupportIQ project, separate from the fictional examples.</p><div className="demo-metric-grid">
        {metrics.map(m=><div className="metric" key={m.label}><p>{m.label}</p><strong>{m.display}</strong><span>{m.context}</span></div>)}</div>
        <section className="panel workflow-panel"><h2>What these results mean</h2><p>Selective classification abstains on uncertain inputs. Grounding precision does not mean all supported claims are detected. The safety evaluation is small and is not proof of immunity to attacks. All five fresh Stage 12 regression and build checks passed; the cloud smoke check was skipped.</p></section></>}
        {tab==='architecture' && <><h1>Two deployment modes</h1><div className="demo-metric-grid">
          <section className="panel workflow-panel"><h2>Public portfolio</h2><p>GitHub Pages → static React assets → fictional examples and local review decisions.</p><p>No Azure uptime, API key or database required.</p></section>
          <section className="panel workflow-panel"><h2>Authenticated live project</h2><p>Browser → Tailscale Funnel → nginx → FastAPI.</p><p>FastAPI connects to PostgreSQL, Qdrant Cloud and Gemini. Human approval is required.</p><p>Live demonstration on request; Azure VM must be running.</p></section>
        </div><section className="panel workflow-panel"><h2>Scope</h2><p>Single CPU VM, no demonstrated high availability or concurrent-user capacity. Shared keys are kept private. No customer frontend and no automatic customer replies.</p></section></>}
      </div>
    </main>
  </div>;
}
createRoot(document.getElementById('root')).render(<App/>);
