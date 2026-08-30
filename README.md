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
- **All five upstream catalog clients are live** (slice 1C is closed): TMDB for films (ADR-0017),
  MusicBrainz for music (ADR-0019, no key needed), Google Books for books (ADR-0020), Google Places
  for restaurants (ADR-0021) and Spoonacular for recipes (ADR-0022). A Spotify client also exists
  (ADR-0018) but is not the active music source — Spotify's Web API now requires the app owner to
  hold Premium. Regardless of which keys you have, a 69-item catalog ships with the repo (ADR-0013),
  so everything runs from a clean checkout with no credentials.
- **The rails are not equally strong.** On the live catalog the recipe rail scores 0.11–0.14 cosine
  against 0.4+ for films: a dish described by its ingredients genuinely sits further from a film than
  films sit from each other (ADR-0022). The music catalog skews obscure for a different reason —
  MusicBrainz genre search ranks by text relevance, not popularity (ADR-0019). Both are catalog
  limitations rather than retrieval ones, and neither should be quoted as if all five rails were
  comparable.
- **Restaurant content must be refreshed, not archived.** Google's terms allow storing a place id
  indefinitely but not the rest of its content beyond 30 days, so the Places ingest is built to be
  re-run on a schedule. That cron is **not yet scheduled** (ADR-0021).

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

Optional — pull real catalog items from the upstream APIs (needs the datastores up and the
relevant keys set; `scripts/check_keys.py` reports which are loaded):

```bash
cd backend && PYTHONPATH=. ./.venv/Scripts/python.exe scripts/check_keys.py                    # which keys load
cd backend && PYTHONPATH=. ./.venv/Scripts/python.exe scripts/ingest_tmdb.py --pages 5         # films       (TMDB_API_KEY)
cd backend && PYTHONPATH=. ./.venv/Scripts/python.exe scripts/ingest_musicbrainz.py --pages 2  # music       (no key)
cd backend && PYTHONPATH=. ./.venv/Scripts/python.exe scripts/ingest_googlebooks.py --pages 2  # books       (GOOGLE_BOOKS_API_KEY)
cd backend && PYTHONPATH=. ./.venv/Scripts/python.exe scripts/ingest_googleplaces.py           # restaurants (GOOGLE_PLACES_API_KEY)
cd backend && PYTHONPATH=. ./.venv/Scripts/python.exe scripts/ingest_spoonacular.py --pages 1  # recipes     (SPOONACULAR_API_KEY)
```

Notes on the sources: music comes from MusicBrainz, which is free and needs no key (a Spotify client
exists but Spotify now requires the app owner to hold Premium — ADR-0019). Restaurants come from
Google Places rather than Yelp, because Yelp does not meaningfully cover India or Kuwait
(ADR-0021); Places needs **"Places API (New)"** enabled on the Cloud project and a key permitted to
call it, and it is the one paid source in the project. Restaurant ingestion defaults to a spread of
Indian and Kuwaiti locations and takes `--location "Ponnani, Kerala, India"` (repeatable) for others.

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
