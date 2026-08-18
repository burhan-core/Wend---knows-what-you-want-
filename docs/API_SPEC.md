# API specification

Base URL: `http://localhost:8001`. All endpoints are versioned under `/api/v1`.

Every request carries the `wend_uid` cookie (the frontend sends `credentials: "include"`). If the
cookie is absent, the server mints a UUID and sets it. There is no login in v1.

Statuses below list only what a client must handle; `500` is always possible.

---

## `GET /health`

Liveness plus the phase declaration. The running service must never be ambiguous about which
algorithm phase it implements.

```json
{ "status": "ok", "phase": 0, "env": "development" }
```

---

## `POST /api/v1/events`

Log a rating, with an optional mood tag. **One shape for all five domains** — this uniformity is
what makes cross-domain reasoning possible, so there is no per-domain variant of this endpoint.

Request:

```json
{
  "domain": "movie",
  "item_id": "0f0c…",
  "rating": "loved",
  "mood_tag": "melancholic",
  "source": "manual"
}
```

`mood_tag` may be `null` — the check-in is non-blocking and skipping it is a legitimate outcome,
not missing data to be imputed. `source` defaults to `manual`; first-run onboarding picks send
`seed`, which is why taste seeding needs no endpoint of its own (ADR-0010). `timestamp` is
server-assigned.

Response `201`:

```json
{
  "event_id": "…", "user_id": "…", "domain": "movie", "item_id": "…",
  "timestamp": "2026-08-18T12:00:00Z", "rating": "loved",
  "mood_tag": "melancholic", "source": "manual"
}
```

`422` — unknown domain, rating, mood tag, or source. `404` — `item_id` not found.

---

## `GET /api/v1/dashboard`

Everything the home screen needs in one round trip: the rails, the current mood state that drives
the background colour, and a drift summary.

Response `200`:

```json
{
  "mood_state": { "dominant": "melancholic", "confidence": 0.62, "sampled_events": 12 },
  "rails": [
    { "domain": "movie", "items": [ { "item_id": "…", "title": "…", "why": "…", "image_url": "…", "rec_id": "…" } ] }
  ],
  "drift": { "changepoint_detected": false, "last_changepoint_at": null, "active_cluster": 0 }
}
```

`mood_state.dominant` is `null` on a cold account; the client falls back to the neutral gray-blue
palette. `drift` is inert until Phase 2.

---

## `GET /api/v1/recommendations`

Query: `domain` *(required)*, `limit` *(default 20, max 50)*.

Ranked recommendations for one domain: ANN retrieval against the user's taste vector, re-ranked by
the loaded re-ranker artifact. Serving a recommendation logs it to `recommendations`, which is what
gives `rec_id` meaning below — an unlogged recommendation can never become training signal.

Response `200`:

```json
{
  "domain": "movie",
  "model_version": "reranker_v0_pretrained",
  "items": [ { "rec_id": "…", "item_id": "…", "title": "…", "score": 0.83, "rank": 1, "why": "…" } ]
}
```

`model_version` is returned deliberately: a client (or a screenshot in an interview) should be able
to say which model produced a given ranking.

`422` — unknown domain.

---

## `POST /api/v1/recommendations/{rec_id}/feedback`

Request: `{ "feedback": "like" | "dislike" | "skip" }`

The bandit reward signal. Applied immediately rather than batched — that immediacy is what lets
the dashboard respond within a session. Response `200`: `{ "rec_id": "…", "feedback": "like" }`.

`404` — unknown `rec_id`. `409` — feedback already recorded for this `rec_id`.

---

## `GET /api/v1/taste/drift`

The trajectory behind the drift panel: the user's taste vector over time, projected to 2D, with
changepoints flagged.

```json
{
  "projection": "pca",
  "points": [ { "t": "2026-07-01T00:00:00Z", "x": 0.12, "y": -0.44, "is_changepoint": false } ],
  "changepoints": [ { "t": "2026-08-02T00:00:00Z", "probability": 0.91, "summary": "music mellowed" } ]
}
```

Returns an empty `points` array rather than an error when there is not yet enough history.
Inert until Phase 2.

---

## `GET /api/v1/items/search`

Query: `domain` *(required)*, `q` *(required)*, `limit` *(default 10)*.

Backs the manual "log something" flow. Searches the local catalog first and falls back to the
domain's upstream API, persisting anything new as an item so it can be embedded.

```json
{ "items": [ { "item_id": "…", "domain": "movie", "title": "…", "subtitle": "1975", "image_url": "…" } ] }
```

`422` — unknown domain. `503` — upstream catalog API unavailable and no local match.

---

## `POST /api/v1/items/import/spotify`

OAuth-based listening-history import. **Phase 2+, not implemented in v1.** Returns `501` until then.
