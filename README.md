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

**Phase 0 — scaffolding and toolchain.** No recommendation algorithm is live yet. The running
API reports its phase at `GET /health`, and `docs/DECISIONS.md` is the authoritative log of what
is implemented and what any loaded model was trained on.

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
