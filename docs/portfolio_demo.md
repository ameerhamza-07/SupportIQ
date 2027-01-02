# SupportIQ portfolio demo

The static demo is an interactive agent-workspace simulation using fictional tickets, policies and prewritten outputs. It is not connected to the real Azure deployment. No keys, live APIs, customer records, generated live replies or persistent decisions are included. Historical project metrics are labelled separately.

## Local preview

From the repository root, use the existing frontend dependencies. In PowerShell:

```powershell
cd frontend
npm ci
npx --no-install vite build --config portfolio-demo/vite.config.js
node --test portfolio-demo/check.mjs
npx --no-install vite preview --config portfolio-demo/vite.config.js --host 127.0.0.1 --port 4173 --strictPort
```

Open http://127.0.0.1:4173/ (Ctrl+C to stop preview). The browser test uses Edge by default; set SUPPORTIQ_TEST_BROWSER to an existing Chromium executable if necessary.

## Publish

Review the changes and the notebook for credentials before pushing. Do not stage generated dist files or secrets. In the public SupportIQ repository, open Settings → Pages → Build and deployment → Source → GitHub Actions. Then open Actions → Publish SupportIQ portfolio → Run workflow → main. The workflow publishes only frontend/portfolio-demo/dist, not the repository or the live frontend. Confirm the deployment is successful and use the actual URL shown by Pages. No Azure or Gemini secrets are needed.

## Demo walkthrough (about 3–5 minutes)

1. Open the public portfolio link in a fresh browser. Explain that it is an interactive simulation, not the running AI backend.
2. Select the refund example, show illustrative classification and triage, policy evidence and the prewritten draft. Approve locally; nothing is sent.
3. Select warranty escalation, then the unsafe request. Observe that neither exposes an approval action or a generated draft.
4. Open Evaluation: explain 100% selective accuracy at 49.38% coverage, grounding precision versus recall, and small safety sample sizes.
5. Open Architecture: distinguish static GitHub Pages from the real on-demand Azure VM, FastAPI, Qdrant and Gemini. For a live project walkthrough, start the VM, verify authentication and containers, share your screen and enter the agent key privately. Do not distribute shared keys. Deallocate afterward if not needed.
6. Record a short screen capture if desired; show only synthetic data, never secrets or live customer data.

## Verification

The static app has no API client, network integration or credential entry. Content Security Policy denies network connections. Browser automation checks the project subpath and allows only local static GET requests. A passed static test is not a new live inference benchmark. GitHub Pages availability is subject to GitHub service status and project settings.
