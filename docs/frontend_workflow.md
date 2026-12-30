# SupportIQ — Stage 10 frontend and manual-review workflow

## Run locally

Use the existing Python 3.12 virtual environment, local PostgreSQL database and configured backend services. From the project root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Open http://127.0.0.1:5173. Enter the agent API key manually from your private root environment configuration. The key lives in browser memory for the session; it is not stored in localStorage, sessionStorage, cookies, URLs or the bundle. Sign-out and reload clear the application session. This is a trusted local operator workspace, not a public multi-user authentication design.

## Workflow

Create a synthetic ticket, load its persisted message history, add a follow-up, and resolve/reopen as appropriate. Ticket creation invokes local analysis only. AI draft generation is explicit and may invoke Gemini if no matching record exists. An existing draft can be retrieved by ID without generation. Inspect the source question, cited policy documents and grounding result; references alone are not proof of correctness. Approve only final reviewer-verified text, or reject the draft. Both decisions are terminal and audited. The approved-only endpoint returns approved text, not automatic delivery. The system never sends replies automatically. The shared agent key identifies a role, not a distinct individual reviewer.

Use Refresh or Reload draft to reconcile writes whose outcome is uncertain. Never repeat a timed-out write blindly. HTTP 401/403 clears the session, 429 reports a retry hint when supplied, and other errors remain sanitized. Backend rate limits remain authoritative. Read-only list metrics describe the current filter/page and can be stale until refreshed.

## Test and build

From frontend:

```powershell
npm.cmd ci
npm.cmd test
npm.cmd run build
npm.cmd run test:e2e
```

Expected at Stage 10.3: 38 Node tests and 3 browser scenarios. The browser suite uses the production build, a loopback static server and intercepted synthetic API responses; it never runs FastAPI, writes PostgreSQL records or calls Gemini. It uses installed Microsoft Edge by default (Windows). To use another existing Chromium-based executable, set SUPPORTIQ_TEST_BROWSER to its absolute path before running the suite. This is a development-only dependency and does not enter the production bundle.

From the project root:

```powershell
python -m pytest tests -q
python -m pip check
```

The previous Python baseline was 591 passing tests and 11 subtests; rerun locally rather than inferring success from frontend tests. The browser fixtures test client behavior, not the actual database or authorization middleware; backend regression tests and the real local proxy smoke complement them. No live draft is necessary to run the regression.

## Deployment boundary

Vite's development proxy routes /api/v1 and /health to local FastAPI. The static production build alone is not a deployment: Stage 11 must configure the production reverse proxy, HTTPS, controlled access, secret injection on the server and an appropriate authentication boundary. Do not expose the local shared-key agent UI publicly. Do not commit environment files, model caches, node_modules or dist.
