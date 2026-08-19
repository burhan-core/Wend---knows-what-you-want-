# Wend

A personal taste dashboard that notices when you change.

You log the things you experience — a film, a song, a book, a restaurant, a recipe — and rate
them. A lightweight mood check-in rides along with each log. Because every domain shares one
semantic embedding space, a shift in one place moves recommendations everywhere else: when your
music gets mellower, the weekend spots and the film rail move with it. Wend also tries to tell
the difference between a genuine change in taste and ordinary noise, and adapts only to the
former.

Wend is not a price predictor and not a fintech tool. It is a cross-domain, mood-aware
recommender: embeddings, changepoint detection, contextual bandits, and a learned re-ranker.

## Current status

**Phase 2 — changepoint detection and taste modes, on top of Phase 1.** Rating something in one
domain measurably moves the rails in the others, and the system tries to tell a genuine change in
taste from ordinary noise. The running API reports its phase at
`GET /health`, and `docs/DECISIONS.md` is the authoritative log of what is implemented and what
any loaded model was trained on.

What is live:

| | |
|---|---|
| `POST /api/v1/events` | log a rating, with an optional mood check-in |
| `GET /api/v1/items/search` | local catalog search, backing the manual log flow |
| `GET /api/v1/recommendations` | ANN retrieval against your taste vector, one domain at a time |
| `POST /api/v1/recommendations/{rec_id}/feedback` | logged now; becomes the bandit reward in Phase 3 |
| `GET /api/v1/dashboard` | rails, mood state, and the drift panel, in one round trip |
| `GET /api/v1/taste/drift` | the taste trajectory in 2D, with changepoints flagged |

What is **not** live, stated plainly:

- **No trained re-ranker.** Phase 0 training has not been run, so ranking is raw cosine and says
  so in every response's `model_version` (ADR-0014). Recommendation *quality* is therefore
  unevaluated — there is no NDCG@10 to quote yet.
- **No contextual bandit.** That is Phase 3; feedback is recorded but not yet acted on.
- **Changepoint detection is not demonstrable on the bundled catalog.** It needs roughly thirty
  events per regime and the seed catalog has fifteen films, so Phase 2 is verified against
  synthetic items with known structure (ADR-0015). A live demo waits on the upstream catalogs.
- **Two constants are unmeasured priors and say so**: ADR-0010's seed half-life (k = 15) and the
  changepoint hazard rate (1/60). Both are tunable against synthetic personas once those exist.
- **No upstream catalog clients.** TMDB/Spotify/Books/Yelp are slice 1C and need API keys. Until
  then a 69-item catalog ships with the repo (ADR-0013), which is what lets everything above run
  from a clean checkout with no credentials.

## Requirements

- **Python 3.12** — not 3.13/3.14. The ML stack (torch, LightGBM) lacks reliable wheels on
  newer versions. See `docs/DECISIONS.md` ADR-0001.
- **Node 20+**
- **Docker** — for Postgres and Qdrant.

## Setup

```bash
cp .env.example .env        # then fill in the API keys you have; all are optional in Phase 0
docker compose up -d        # Postgres on :5433, Qdrant on :6333
```

Backend:

```bash
cd backend
py -3.12 -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
# source .venv/bin/activate && pip install -r requirements.txt  # macOS/Linux
./.venv/Scripts/python.exe -m uvicorn app.main:app --reload --port 8001  # http://localhost:8001
```

Frontend:

```bash
cd frontend
npm install
npm run dev                 # http://localhost:3000
```

## Tests

```bash
cd backend  && ./.venv/Scripts/python.exe -m pytest
cd frontend && npm test
```

Every phase is test-first: its tests are written and failing before its implementation exists.

Five tests are marked `slow` because they load the real 420MB encoder to check the claim ADR-0004
actually makes — that a film and a novel about the same thing land near each other, and that a
mellow record sits nearer a quiet film than a loud one *across* the domain boundary. Skip them with
`-m "not slow"`; do not delete them, because nothing else in the suite can verify that the shared
space is shared.

## Environment variables

See `.env.example`. All external API keys are optional until Phase 2 (ingestion); the app boots
without them. `ANTHROPIC_API_KEY` is used narrowly — for one-line recommendation explanations and
for offline synthetic-persona generation — and never as the recommender itself.

## Layout

| Path | What lives there |
|---|---|
| `frontend/` | Next.js PWA. Talks to the backend only through `src/lib/api.ts`. |
| `backend/` | FastAPI service, SQLAlchemy models, embedding/retrieval/ranking services. |
| `ml/` | Offline training only. `ml/notebooks/` is exploration and is never imported by app code. |
| `infra/` | GitHub Actions cron workflows and deployment config. |
| `docs/` | Data model, API spec, and the architecture decision record log. |

The frontend and backend never import across the boundary — only the documented HTTP API.
