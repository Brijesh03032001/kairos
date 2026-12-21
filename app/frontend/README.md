# Kairos frontend

The UI for Kairos: Next.js 14 (App Router), React 18, TypeScript and Tailwind. It talks to the FastAPI backend and
renders what the backend reports (the guardrail trace, the evals, the pipeline description) instead of
re-describing it, so the page cannot drift from the code.

## Run it

```bash
# terminal 1: the backend, from the repository root (a credential-free fictional corpus)
KAIROS_DEMO=1 uvicorn app.backend.api:app --port 8000

# terminal 2: this app
cd app/frontend
npm ci
npm run dev          # http://localhost:3000
```

`next.config.js` proxies `/api/*` to `http://localhost:8000/*`, so the browser only ever talks to one origin. To
point at a deployed API instead, set the base URL at build time:

```bash
NEXT_PUBLIC_API_URL=https://your-api.example.com npm run build    # read in lib/api.ts, default "/api"
```

If you do that, add the site's origin to the backend's `ALLOWED_ORIGINS`.

Other scripts: `npm run build` (type-checks and lints as part of the build), `npm start` (serve the build),
`npm run lint`, and `npx tsc --noEmit -p .` for a quick type check.

## Screens

| Tab | What it is | Backend |
|---|---|---|
| **Ask** | A conversation. Answer mode writes a cited answer; Moments mode only retrieves. Each answer has an eight-stage trace of what happened to the question, citation chips that jump to the evidence (the words the answer relied on are highlighted), helpful / not-right feedback and **Not what I meant** | `POST /ask`, `POST /search`, `POST /feedback`, `DELETE /memory/{id}` |
| **Evals** | Hallucination verifier, whole-pipeline, red-team and memory results with 95% intervals, the commands to reproduce them and what each does *not* prove | `GET /evals/summary` |
| **Trust** | The eight-step path of a question, which optional models are on right now, all 22 guardrails and the honest limits | `GET /pipeline/info` |
| **Ingest** | Dataset factory: validate sources, start Modal ingestion, watch progress and real throughput | `POST /dataset/create`, `/ingest/start`, `GET /ingestion/status`, `/stats` |

The tab lives in the URL hash (`#search`, `#evals`, `#trust`, `#ingest`), so links and Back/Forward work. The first
tab keeps the id `search` so older links still resolve. Keyboard: `/` focuses the question box, `Esc` leaves it
(and closes the Options popover).

Things worth knowing about the Ask tab:

* **Options** chooses the answer writer (Auto, Quotes only, AI-written) and how hard answers are checked
  (Standard, NLI, Strict). NLI is preselected when `GET /pipeline/info` says the local entailment model is ready.
* **Memory** is a visible toggle, on by default when the server has memory enabled. The conversation id is
  issued by the server and kept only in React state, so reloading the page starts a new conversation. The
  composer shows how many questions are remembered and has an erase button; New chat erases them too.
* Retrieved text is rendered as plain text, never as HTML.
* Every long list and motion respects the reader: layout is responsive down to 375 px, and animations are small
  and skipped under `prefers-reduced-motion`.

## Layout

```text
app/
  page.tsx            shell, tab bar, hash routing (a panel stays mounted once opened, so a conversation survives a tab switch)
  layout.tsx          metadata, viewport, dark theme
  globals.css         CSS variables, scroll and highlight utilities
  icon.svg            favicon
components/
  Hero.tsx            landing state with example and adversarial questions
  Composer.tsx        question box, Answer/Moments switch, Options, memory toggle
  SearchView.tsx      conversation state: asking, follow-ups, cancelling superseded requests, new chat
  AnswerPanel.tsx     answer, citation chips, abstain / refusal states, feedback
  PipelineTrace.tsx   the eight-stage trace rendered from the response's guardrail report
  MomentCard.tsx      one moment: inline player, evidence text with matched words highlighted
  EvalsView.tsx       the Evals tab (data from lib/useEvals.ts)
  TrustView.tsx       the Trust tab
  IngestDashboard.tsx the Ingest tab
  brand.tsx, ui.tsx   logo and small shared primitives
lib/
  api.ts              every backend call, request cancellation, typed errors, YouTube embed helper
  types.ts            TypeScript mirror of the backend response schemas
  useEvals.ts         fetches and caches /evals/summary
tailwind.config.ts    design tokens
```

## Conventions

* `lib/types.ts` mirrors `app/backend/rag/schemas.py`. When a response field changes, change both and let the
  compiler find every use.
* All calls go through `lib/api.ts`; components never call `fetch` directly. Calls that a newer question
  supersedes are cancelled with an `AbortSignal`.
* Every answer shows its request id: the same id the backend sends as `X-Request-ID` and that feedback refers to.

## Verification status

There are no frontend unit tests. The app is type-checked, linted and production-built (the CI frontend build job
runs `npm ci && npm run build`), and it was checked by hand in a browser against the demo backend at desktop
and phone widths. Treat visual and interaction behaviour as manually verified, not regression-tested.
