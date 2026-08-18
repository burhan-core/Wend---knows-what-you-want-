# Architecture

## The one idea everything serves

Every item in every domain — a film, a track, a novel, a restaurant, a recipe — is embedded into
**one shared semantic space** by the same sentence-transformer. That single decision is what makes
cross-domain influence possible at all. A user's taste vector is computed in that space, so a
change driven by music lands in the same coordinates that films are retrieved from. Without a
shared space you would need an explicit hand-built mapping between domains, and the product's core
claim would be a hardcoded rule rather than an emergent property.

## System shape

```
                    ┌──────────────────────────────────────────┐
   Browser (PWA)    │  Next.js App Router · Framer Motion       │
                    │  MeshGradient + GrainOverlay (mood color) │
                    │  DomainRail · MoodCheckIn · DriftPanel    │
                    └───────────────┬──────────────────────────┘
                                    │  HTTP/JSON only (src/lib/api.ts)
                                    │  credentials: include → identity cookie
                    ┌───────────────▼──────────────────────────┐
                    │  FastAPI                                  │
                    │  routes: events · dashboard · recs · items│
                    │  ┌─────────────────────────────────────┐  │
                    │  │ embedding · taste_vector · retrieval │  │
                    │  │ reranker · changepoint · explanation │  │
                    │  └─────────────────────────────────────┘  │
                    └────┬───────────────────┬─────────────┬────┘
                         │                   │             │
                  ┌──────▼──────┐    ┌───────▼──────┐  ┌───▼────────┐
                  │ PostgreSQL  │    │   Qdrant     │  │ Anthropic  │
                  │ events,     │    │ shared cross-│  │ "why" text │
                  │ items, recs │    │ domain space │  │ (narrow)   │
                  └─────────────┘    └──────────────┘  └────────────┘
                         ▲                   ▲
                         │                   │
                  ┌──────┴───────────────────┴──────┐
                  │ GitHub Actions cron              │
                  │ refresh_catalog · compute_       │
                  │ embeddings · retrain_reranker    │
                  └──────────────────────────────────┘

  Offline, before deploy:  ml/training/ → reranker_v0_pretrained.txt
```

## Why each major choice

**One shared embedding space, not per-domain models.** See above. It is the product.

**`all-mpnet-base-v2`, run locally.** Open-source, free, 768-dim, strong general semantic quality.
Running it locally means no per-request API cost and no rate limit on backfilling a catalog.
*Alternative considered:* hosted embedding APIs — better quality per dimension, but a recurring
cost on a personal project and a hard dependency for a batch job that touches every catalog item.

**Postgres + Qdrant, not one store.** Relational data (events, ratings, recommendation logs for
bandit feedback) wants transactions and joins. Vector search wants ANN indexing. pgvector could
collapse these into one service, and for this scale it genuinely would work.
*Why Qdrant anyway:* payload filtering on `user_id` and `domain` is first-class, and keeping the
vector store swappable behind `db/vector_store.py` means the choice is reversible.

**FastAPI.** The recommender is Python — sentence-transformers and LightGBM are not optional
dependencies here, they are the substance. Putting the API in the same language as the model
removes a serialization boundary from the hot path.

**LLM used narrowly, never as the recommender.** The Anthropic API writes the one-line "why" on a
card and generates synthetic personas offline. The ranking itself is embeddings + a trained
LightGBM re-ranker + a bandit. An LLM asked to "recommend a film" produces a plausible answer that
cannot be evaluated, tuned, or held to an NDCG number. This system can be.

**CSS mesh gradient, not WebGL.** Three to five blurred radial-gradient blobs at
`filter: blur(80px)` are visually indistinguishable from a shader at this fidelity, cost no WebGL
context, and degrade gracefully. A shader version is a later optimization if it earns itself.

**OKLCH for mood colors, not RGB/HSL.** Interpolating between mood colors in RGB or HSL passes
through desaturated or muddy intermediates. OKLCH is perceptually uniform, so a 600–900ms
transition between two moods stays clean the entire way.

## Phase discipline

The algorithm is built in strict sequence, and the running system always declares which phase it
implements (`GET /health`, and `docs/DECISIONS.md`):

- **Phase 0** *(offline, pre-launch)* — train a real re-ranker on public datasets + labeled
  synthetic personas, so day one is backed by signal rather than an untrained heuristic.
- **Phase 1** — embed items, taste vector as weighted average of liked embeddings, ANN retrieval
  re-ranked by the Phase 0 artifact.
- **Phase 2** — Bayesian online changepoint detection over the taste-vector time series;
  k-means into 2–4 taste modes rather than one blended vector.
- **Phase 3** — each recommendation slot as a contextual bandit; every like/dislike is an
  immediate reward, not a batch update.
- **Phase 4** — retrain the same re-ranker on accumulated real feedback, versioned and
  re-evaluated against the Phase 0 baseline.

Phases are never silently mixed, and the provenance of the loaded model — which datasets, whether
synthetic was included, whether real user data has been folded in, and its last measured NDCG@10 —
is always recorded in `docs/DECISIONS.md`.

## Identity

v1 has no login. A `get_current_user()` FastAPI dependency reads a per-device `wend_uid` cookie
and falls back to a seeded dev user. That dependency is the **only** place a user identity is
resolved: every service function takes `user_id` explicitly, every table carries it as a real
foreign key, and Qdrant payloads carry it for filtering. Adding OAuth later replaces one function
and touches nothing beneath it. This is enforced by a test, not by memory.
