# Data model

Postgres holds relational data; Qdrant holds the shared cross-domain embedding space. Every table
that describes a person's behaviour carries `user_id` as a real foreign key — never implicit,
never DB-defaulted — so that adding real auth later is a change to one dependency function and
nothing else.

## Enums

| Enum | Values |
|---|---|
| `domain` | `movie`, `music`, `book`, `restaurant`, `recipe` |
| `rating` | `loved`, `liked`, `neutral`, `disliked` |
| `mood_tag` | `cozy`, `energetic`, `melancholic`, `adventurous`, `calm`, `null` |
| `event_source` | `manual`, `import`, `seed` |
| `rec_feedback` | `like`, `dislike`, `skip`, `null` |

`domain` is deliberately an enum and not free text. The unified event schema is the thing that
makes cross-domain reasoning possible; letting callers invent domains would erode it silently.

`event_source` records how an event arrived. `seed` marks a first-run onboarding pick, and it is an
ordinary event in every other respect — a real catalog item, a real rating, a real embedding, logged
through the same endpoint. Exactly two places in the system branch on it: taste-vector weighting and
changepoint exclusion. See ADR-0010.

## `users`

| Column | Type | Notes |
|---|---|---|
| `user_id` | uuid PK | |
| `taste_cluster_centroids` | jsonb | 2–4 centroids in embedding space. Null until Phase 2. |
| `created_at` | timestamptz | |

## `items`

| Column | Type | Notes |
|---|---|---|
| `item_id` | uuid PK | |
| `domain` | enum | |
| `title` | text | |
| `raw_metadata` | jsonb | Whatever the source API returned, unflattened |
| `embedding_id` | text nullable | Point id in the vector store; null until embedded |
| `external_id` | text | Source-native id (e.g. TMDB id), unique per `(domain, external_id)` |
| `last_updated` | timestamptz | |

Items are catalog-level and shared across users. Only `events` and `recommendations` are personal.

## `events`

The unified schema. Every domain logs through this exact shape — one endpoint, one table.

| Column | Type | Notes |
|---|---|---|
| `event_id` | uuid PK | |
| `user_id` | uuid FK → users | |
| `domain` | enum | Denormalized from the item for query speed and for auditability if an item is later re-domained |
| `item_id` | uuid FK → items | |
| `timestamp` | timestamptz | |
| `rating` | enum | |
| `mood_tag` | enum nullable | Null is meaningful: the user skipped the check-in |
| `source` | enum | `manual`, `import`, or `seed` — see ADR-0010 |

Indexed on `(user_id, timestamp desc)` — the taste vector, the drift trajectory, and the dashboard
all read a user's events in time order.

## `recommendations`

Logged at serve time so the bandit has something to learn from. A recommendation that was never
recorded as shown cannot teach anything.

| Column | Type | Notes |
|---|---|---|
| `rec_id` | uuid PK | |
| `user_id` | uuid FK → users | |
| `domain` | enum | |
| `item_id` | uuid FK → items | |
| `score` | float | Re-ranker output |
| `rank` | int | Position shown; position bias matters when this becomes training data |
| `shown_at` | timestamptz | |
| `feedback` | enum nullable | Null means shown but not yet acted on — not the same as a skip |

## Vector store (Qdrant)

**`items`** — one point per item, 768-dim, cosine distance. Payload: `item_id`, `domain`, `title`.
The `domain` payload field is what makes "retrieve in the target domain" a filter rather than a
separate collection, which is precisely what keeps the space shared.

**`taste_snapshots`** — one point per user per recompute, for the drift trajectory. Payload:
`user_id`, `computed_at`. Filtered by `user_id` on every query.

## Provenance columns (training data only, `ml/`)

Rows assembled for training carry a `source` of `public`, `synthetic`, or `real`. Synthetic rows
are never silently blended with real ones: the mix ratio is explicit, configured, and recorded in
`DECISIONS.md` alongside the artifact it produced.
