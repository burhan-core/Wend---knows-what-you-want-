# Architecture decision records

A running log of every non-trivial choice, with the alternative that was considered and the
trade-off accepted. Kept honest — the admitted costs are the useful part.

---

## ADR-0000 — Model provenance (living entry, update on every retrain)

**Currently loaded re-ranker: none.** Phase 0 training has not been run yet.

Phase 1 is live and serving rankings by raw ANN cosine similarity, reported as
`cosine_v0_untrained` (ADR-0014). That is not a model and is not recorded as one below.

| Field | Value |
|---|---|
| Artifact | — |
| Public datasets included | — |
| Synthetic personas included | — |
| Real user/beta data included | **No** |
| Last measured NDCG@10 | — |
| Evaluated on | — |

This entry must never be left ambiguous. Every retrain appends a new row rather than editing this
one in place, so the progression from public/synthetic toward real signal stays visible.

---

## ADR-0001 — Python 3.12, not 3.14 — *2026-08-18*

**Decision.** The backend runs on Python 3.12 in a local venv. Postgres and Qdrant come from
Docker; the backend itself does not.

**Context.** The only Python on the development machine was 3.14.6. torch (and therefore
sentence-transformers) and LightGBM have patchy wheel coverage on 3.14; installing there risks
source builds for a large C++/CUDA dependency tree.

**Alternatives considered.** *Containerize the backend too* — most reproducible and closest to the
Railway/Render deploy target, but slower iteration and clumsier debugging on a project whose whole
point is fiddling with model behaviour. *Use 3.14 anyway* — rejected; wheel availability is not
something to discover halfway through Phase 3.

**Cost accepted.** Local and deployed runtimes are not byte-identical. Mitigated by pinning 3.12
in the deployment config and in CI, so drift shows up as a CI failure rather than a surprise.

---

## ADR-0002 — Postgres + Qdrant rather than pgvector — *2026-08-18*

**Decision.** Two stores: Postgres for relational data, Qdrant for the shared embedding space,
behind `app/db/vector_store.py`.

**Context.** Vector search needs ANN indexing plus filtering on `domain` and `user_id`; the
relational side needs transactions and joins over events and recommendation logs.

**Alternative considered.** pgvector — one service, one backup story, one connection pool, and at
this scale it would genuinely work. Rejected because payload filtering and named collections are
first-class in Qdrant, and because the taste-snapshot trajectory is a natural second collection.

**Cost accepted.** Two datastores to run, back up, and keep consistent. Reversibility is the
hedge: every vector call goes through one module, so switching to pgvector is a contained change.

---

## ADR-0003 — Seeded user plus per-device cookie, OAuth deferred — *2026-08-18*

**Decision.** v1 has no login. A `get_current_user()` FastAPI dependency reads a `wend_uid`
cookie, mints one on first visit, and falls back to a seeded dev user. OAuth is deferred to the
import work.

**Context.** Auth is not where this project's value is, but the Section 5.3 beta cohort — twenty
or thirty people logging items through the real UI — is the highest-value training data available,
and it needs *some* identity to attribute events to.

**The binding constraint.** The singleton lives in exactly one place. `user_id` is an explicit
parameter on every service function, a real foreign key on every behavioural table, and a payload
field on every per-user vector. No module-level current-user global exists. Adding OAuth later
rewrites one function and touches nothing beneath it.

**Enforcement.** A test asserts that no service module references a global user constant. This is
a discipline that decays if it depends on memory, so it does not depend on memory.

**Cost accepted.** Cookie identity is per-device: a beta participant who switches browsers looks
like a new person, and their taste history does not follow them. Acceptable for a cohort logging
over a short window; not acceptable at launch, which is why OAuth is scheduled rather than vague.

---

## ADR-0004 — One shared embedding space across all domains — *2026-08-18*

**Decision.** A single sentence-transformer (`all-mpnet-base-v2`, 768-dim) embeds every item in
every domain into one space, stored in one Qdrant collection filtered by a `domain` payload field.

**Context.** The product's central claim is that mellower music should move the film rail. In a
shared space that is a property of the geometry. With per-domain models it would require a
hand-built mapping between spaces — a hardcoded rule dressed up as a discovery.

**Alternative considered.** Per-domain fine-tuned encoders — better within-domain quality, at the
exact cost of the thing being built.

**Cost accepted.** A general-purpose encoder is weaker at any single domain than a specialist
would be. The learned re-ranker is where per-domain quality is recovered.

---

## ADR-0005 — CSS mesh gradient, not WebGL — *2026-08-18*

**Decision.** Three to five blurred radial-gradient blobs, `filter: blur(80px)`, drifting over
20–40s. No shader in v1.

**Alternative considered.** A WebGL/Three.js mesh gradient — more control over the field, at the
cost of a GL context, a bundle, and a fallback path, for a difference invisible under an 80px blur.

**Cost accepted.** Less precise control over the gradient field. Revisit only if the CSS version
visibly fails, not on principle.

---

## ADR-0006 — The LLM writes explanations; it does not recommend — *2026-08-18*

**Decision.** The Anthropic API is used for two narrow jobs: the one-line "why" on a card, and
offline synthetic-persona generation. Ranking is embeddings, a trained LightGBM re-ranker, and a
bandit.

**Context.** Asking an LLM to recommend a film returns something plausible immediately, which is
exactly the problem: it cannot be evaluated against held-out data, tuned, or reported as a number.

**Cost accepted.** Considerably more work than prompting. In exchange the system has an NDCG@10
that can be measured, improved, and defended.

**Failure mode handled.** Explanations degrade gracefully — a missing API key or a failed call
drops the "why" line and leaves the ranking untouched, because the ranking never depended on it.

---

## ADR-0007 — OKLCH for mood colour interpolation — *2026-08-18*

**Decision.** Mood colours are defined and interpolated in OKLCH, exposed as
`--mood-color-1/2/3`, transitioned over 600–900ms.

**Context.** RGB and HSL interpolation passes through desaturated or muddy intermediates. Since
the background *is* the product's emotional signal, the midpoint of a transition is as visible as
its endpoints.

**Cost accepted.** OKLCH needs a modern browser. Acceptable for an installable PWA.

---

## ADR-0008 — Test-first, phase-gated delivery — *2026-08-18*

**Decision.** Each phase writes its tests before its implementation, and stops for review before
the next begins. `GET /health` reports the implemented phase and is asserted by a test.

**Context.** A recommender fails quietly. Ranking that has silently stopped responding to a user's
history still returns a confident, plausible-looking list. The phase most at risk is the
cross-domain claim itself, so Phase 5 carries an explicit regression test that logging mellow
music measurably shifts *movie* ranking.

**Cost accepted.** Slower than building forward and testing at the end.

---

## ADR-0009 — Non-default local ports (5433 / 8001) — *2026-08-18*

**Decision.** Wend's Postgres publishes on host port **5433** (container-internal 5432 unchanged),
and the API runs on **8001**.

**Context.** The development machine already runs an unrelated project whose containers hold 5432
and 8000. Taking those ports would mean stopping someone else's running work.

**Alternative considered.** Default ports plus a documented "stop the other stack first" step —
rejected as a footgun that trades a one-line config difference for a recurring manual ritual.

**Cost accepted.** Local ports differ from the conventional defaults, so `DATABASE_URL` must be
read from `.env` rather than assumed. Deployment is unaffected: the container-internal port is
still 5432 and the host mapping does not exist in production.

---

## ADR-0010 — Cold start is a prior on the taste vector, not a preference model — *2026-08-18*

**Decision.** First-run onboarding asks the user to pick real catalog items they have loved. Those
picks are written to `events` through the existing `POST /api/v1/events` with `source: "seed"`. No
preference table, no category profile, no second representation. Two — and only two — places in the
system are aware that an event was seeded:

- **Taste-vector weighting.** Seed events carry a multiplier `α = k / (k + n_real)` with `k = 15`,
  where `n_real` is the user's count of non-seed events. At zero real events the seed *is* the
  vector; by ~15 real logs it contributes half; by 100 it is effectively noise.
- **Changepoint exclusion.** Phase 2 filters `source = 'seed'` out of the taste-vector time series
  entirely.

**Context.** Every recommendation in Wend is retrieved from one shared embedding space (ADR-0004).
A stated-preference profile — "sci-fi, indie folk, ramen" — is a second vocabulary that space does
not speak, and it is low-information besides: every user who picks *sci-fi* embeds to nearly the
same point, so day-one recommendations are generic and new users start clustered on top of one
another. Real item picks are already expressed in the system's native coordinates, so the entire
downstream pipeline — retrieval, re-ranking, drift — needs no seeding-specific branch.

**Why the seed must decay.** Onboarding picks are self-image, not behaviour. Someone who names three
Tarkovsky films at signup and then logs twenty comedies has told you something with the twenty. Held
at equal weight, eight signup picks would anchor a user to their aspirational taste indefinitely,
which is the precise opposite of a product whose claim is that it notices when you change. The decay
is count-based rather than time-based so that a user who logs nothing for two months does not drift
toward an empty vector through inactivity alone.

**Why the changepoint detector must not see seeds.** Seed events all land at t≈0. To Bayesian online
changepoint detection that burst is the largest discontinuity in the series — an artifact of the
signup form presented to the user as a discovery about their taste. Worse, it would fire on every
account on day one, making the drift panel's first impression a false positive.

**Alternatives considered.** *Category/tag elicitation* — 30 seconds instead of three minutes,
but it produces the coarse, clustered prior described above and introduces a representation the
recommender must translate out of. *Adaptive pairwise interview* (pick each next question to
maximise information gain) — the strongest version of this idea and a genuinely better cold start,
rejected for v1 only because it needs an embedded catalog to select questions from; revisit once
Phase 1 is live.

**Sequencing.** Onboarding picks from the real ingested catalog, so it is downstream of Phase 1
(models, migrations, ingestion, embeddings) and is not built before them. The onboarding page stays
a stub until then. Only this ADR's two constraints land early, because both are expensive to
retrofit: adding an enum value after rows exist is a migration plus a backfill, and discovering the
seed-burst problem after the detector is live means debugging a detector that looks broken and is
not.

**Cost accepted.** `k = 15` is a guess. It is a single constant with a clear meaning, so it can be
tuned against the synthetic personas in `ml/` — run a persona through the interview, then feed it
events from a *different* persona and measure how many are needed before ranking follows the new
one. Until that measurement exists, this number is asserted, not established, and this entry should
be read as such.

---

## ADR-0011 — Enums as VARCHAR + CHECK, not native Postgres types — *2026-08-18*

**Decision.** The five enums map through `Enum(native_enum=False, create_constraint=True,
values_callable=…)`, which emits a `VARCHAR` column plus a `CHECK` constraint. Python enums in
`app/models/enums.py` are the single source of truth.

**Context.** `docs/DATA_MODEL.md` calls the `domain` enum load-bearing: "letting callers invent
domains would erode it silently." Enforcement therefore has to sit in the database. Pydantic already
rejects bad values at the API edge with a `422`, but an ingestion job, a migration, or a `psql`
session bypasses the API edge entirely — and those are exactly the paths that write in bulk.

**Alternatives considered.** *Native Postgres `ENUM` types* — stronger typing and visible in the
schema as a real type, rejected because `ALTER TYPE ADD VALUE` cannot run in a transaction alongside
its own use, forcing Alembic autocommit blocks, and because renaming or removing a value means
recreating the type and rewriting every column that references it. `event_source` gained a value
within days of the schema being written (ADR-0010) and `domain` may yet grow, so cheap evolution is
worth more here than type strength. *Plain text validated only in Pydantic* — simplest migrations,
rejected as precisely the silent erosion the data model warns about.

**The load-bearing arguments.** `create_constraint=True` is required in SQLAlchemy 2.0 to emit the
CHECK constraint; without it the column is bare VARCHAR and raw-SQL writers bypass enforcement.
`values_callable` ensures SQLAlchemy persists the Python member *value* (`loved`) rather than its
name (`LOVED`), so the wire contract in `docs/API_SPEC.md` matches what is stored. Either mistake
stays invisible until it is expensive, so tests assert the stored representation and the emitted DDL.

**Cost accepted.** A `CHECK` constraint is weaker documentation than a named type: `\d events` shows
a constraint expression rather than a domain type, and tooling that introspects types sees only
`VARCHAR`.

---

## ADR-0012 — Tests run against real Postgres, not SQLite — *2026-08-18*

**Decision.** The backend test suite runs against a real Postgres `wend_test` database — the local
compose instance in development (port 5433, ADR-0009), a `services: postgres` block in CI. A
session-scoped engine creates the schema; each test runs in a transaction that is rolled back.

**Context.** The schema depends on `jsonb`, `uuid`, and `CHECK` constraints, and the driver is
`asyncpg`. Slice 1A's entire purpose *is* the schema, so a test harness that does not exercise the
real one tests very little of what the slice claims.

**Alternatives considered.** *SQLite in-memory via aiosqlite* — fast, no infrastructure, CI
unchanged; rejected because `jsonb` degrades to JSON text, uuid handling differs, and no
asyncpg-specific behaviour is covered, meaning the migrations that pass in CI are not the ones
production runs. *testcontainers-python* — identical locally and in CI with no hand-written service
block, and a genuinely good option; rejected for now only to avoid another dependency and a slower
session start when compose is already running. Reconsider if the CI service block becomes fiddly.

**Cost accepted.** Tests now require Docker running locally — `pytest` on a clean checkout fails
until `docker compose up -d`. The failure message should say so rather than surfacing a raw
connection error.

## ADR-0013 — A bundled starter catalog, so the pipeline runs with no API keys — *2026-08-19*

**Decision.** Ship a 69-item catalog across all five domains as JSON in the repo
(`backend/app/ingestion/data/seed_catalog.json`), ingested idempotently at every development boot.
It is a catalog *source*, normalizing to the same `CatalogRecord` the upstream clients will produce,
and it replaces nothing below that boundary.

**Context.** Slice 1C is the TMDB / Spotify / Google Books / Yelp clients, and it is blocked on
credentials. Phase 1 cannot embed items it does not have, so 1D, 1E and 1F were all blocked behind
a dependency that no amount of work resolves. Splitting the slice along the `CatalogRecord`
boundary unblocks everything downstream immediately.

**Why this is better than waiting, not merely faster.** The embedding, retrieval, taste-vector and
ranking layers are now runnable and testable end to end from a clean checkout with no credentials
at all. A reviewer can clone the repo, run `docker compose up -d`, and see real recommendations.
Had 1C been built first, every layer above it would have been untestable without a keyring.

**Cost accepted.** The catalog is small and hand-written, so retrieval quality on it is not
evidence of retrieval quality at scale — 15 films is not a corpus. It is a fixture for making the
pipeline real, not a benchmark. Any measured number quoted from it should say so.

**Sequencing.** The upstream clients remain slice 1C and are still owed. When they land they add
sources; they do not change the pipeline, because everything downstream consumes `CatalogRecord`.

---

## ADR-0014 — Phase 1 ships ranked by cosine, and says so — *2026-08-19*

**Decision.** `GET /api/v1/recommendations` ranks by raw ANN cosine similarity, behind a `Ranker`
protocol, reporting `model_version: "cosine_v0_untrained"`. A cold account is served an
unpersonalized rail reporting `cold_start_v0`.

**Context.** `ARCHITECTURE.md` defines Phase 1 as "ANN retrieval re-ranked by the Phase 0
artifact". `ml/` is empty and ADR-0000 records no trained re-ranker. The slice 1A design spec
already flagged this and named the two options: wait on Phase 0 training, or ship ranked by raw
cosine with the re-ranker slotting in behind the same interface later. This is the second.

**Why the version string is the load-bearing part.** `docs/API_SPEC.md` returns `model_version`
so that a client — or a screenshot in an interview — can say which model produced a given ranking.
The failure mode being avoided is a placeholder that is later mistaken for a real result. A ranking
served today is permanently labelled as having come from no learned model.

**Known limitation, found in live testing.** Cosine over item *descriptions* matches on topic more
than on mood. A user who loves *Music for Airports* (slow, calm, ambient) is served *Whiplash*
(loud, aggressive) near the top of their film rail, because both texts are about music. The shared
space is behaving correctly; it was asked for semantic similarity, and mood is only part of
semantics. This is precisely the gap the learned re-ranker exists to close: cosine is a retrieval
signal, not a ranking one. It is recorded here rather than papered over by tuning the description
text until the demo looks good.

**Cost accepted.** Until Phase 0 training runs, recommendation *quality* is unevaluated and
unevaluable — there is no NDCG@10 to quote, and ADR-0000 stays empty. What Phase 1 demonstrates is
that the mechanism works: a rating in one domain measurably moves another domain's rail. That is a
weaker claim than "the recommendations are good", and it should be stated as the weaker claim.

---

## ADR-0015 — The changepoint detector runs on events, not on the taste vector — *2026-08-19*

**Decision.** BOCPD runs over the sequence of item embeddings the user rated, PCA-reduced to 8
dimensions. The taste-vector trajectory is projected to 2D and drawn in the drift panel, but it is
not the series the detector tests.

**Context.** ARCHITECTURE.md and ADR-0010 both describe BOCPD "over the taste-vector time series",
and that is the reading this ADR overrides. The taste vector is a running weighted combination of
everything rated so far: consecutive values are heavily autocorrelated, and the step between them
shrinks mechanically as the event count grows. BOCPD's model assumes observations are i.i.d.
*within* a regime. Fed a smoothed series it reports changepoints that are artifacts of the
smoothing, and it grows steadily **less** sensitive the longer someone uses the product — the exact
opposite of what a product claiming to notice change should do.

Item embeddings are the right observation: one roughly-i.i.d. draw per event from whatever the user
is into at that moment. A changepoint in that series means "they started liking different things",
which is the question actually being asked.

**ADR-0010 is still honoured.** Its constraint is that seed events are excluded from the series;
that holds for both the detected series and the drawn trajectory, and there is an enforcement test
(`TestSeedExclusion`) asserting the signup burst does not fire a changepoint.

**Observations are standardized first.** The Normal-Inverse-Gamma prior is written for
unit-variance data; PCA of a 768-dim embedding lands near 0.03, on which scale a twenty-sigma shift
is 0.6 prior sigmas and the detector correctly finds nothing surprising on entirely the wrong
scale. Scale is estimated from the median absolute consecutive difference, **not** the standard
deviation — the latter is inflated by the very shift being detected, which would make large changes
progressively harder to detect than small ones.

**Cost accepted.** The hazard rate (1/60) is an unmeasured prior, in the same category as
ADR-0010's k = 15: a single constant with a clear meaning, tunable against synthetic personas once
those exist. Until then it is asserted, not established. Separately, the detector needs roughly
thirty events per regime, and the bundled catalog (ADR-0013) is too small to reach that with real
data — Phase 2 is verified against synthetic items with known structure, and a live demonstration
waits on the upstream catalogs in slice 1C.

---

## ADR-0016 — Event times use clock_timestamp(), not now() — *2026-08-19*

**Decision.** `events.timestamp` and `recommendations.shown_at` default to `clock_timestamp()`.

**Context.** Postgres freezes `now()` at the start of the enclosing transaction. Every row written
in one transaction therefore received a byte-identical timestamp, and the time-ordered read the
drift service performs fell back to its tiebreak — a random uuid4 primary key — which shuffled the
series the changepoint detector was trying to find structure in.

**Why this is not merely tidiness.** In ordinary use one request logs one event and the defect is
invisible. It bites precisely where batches occur, which is where the time series matters most:
ADR-0010's onboarding picks, and the Spotify listening-history import. Either would collapse an
entire history into a single instant, and the failure is silent — no error, just an ordering that
is quietly meaningless.

**Cost accepted.** `clock_timestamp()` is not transaction-consistent, so two rows written
microseconds apart in one transaction are genuinely ordered rather than tied. That is the intended
behaviour here: these columns record *when something happened*, not when a unit of work began.
Columns where transaction consistency is the correct semantics — `users.created_at`,
`items.last_updated` — deliberately keep `now()`.

A regression test asserts that rows written inside one transaction receive distinct, increasing
timestamps.

---

## ADR-0017 — Slice 1C begins: the TMDB films client — *2026-08-25*

**Decision.** The first of the four upstream catalog clients ADR-0013 deferred is live:
`app/ingestion/tmdb.py` fetches popular films from TMDB and normalizes each to the same
`CatalogRecord` the seed catalog produces. It is exercised entirely against `httpx.MockTransport`,
so the test suite still runs from a clean checkout with no key and no network. Live ingestion is an
explicit script — `scripts/ingest_tmdb.py` — not a boot hook.

**Context.** ADR-0013 split slice 1C off along the `CatalogRecord` boundary and shipped a bundled
catalog so everything downstream could be built and tested without credentials. A TMDB v4 Read
Access Token is now available, which unblocks the films half of 1C. Nothing below the boundary
changes: the client is a new *source*, and `upsert_items` — with its idempotency and
`(domain, external_id)` key — is reused unchanged.

**Three choices worth recording.**

- **Genre ids are resolved to names before embedding.** `/movie/popular` returns numeric
  `genre_ids`; the client fetches `/genre/movie/list` once, caches it, and maps to names. The shared
  encoder reads meaning, and `878` carries none — an unmapped id is dropped, never guessed.
- **A script, not a boot hook.** The seed catalog ingests at every dev boot because it is bundled,
  offline and instant. A live upstream fetch is none of those; making `uvicorn --reload` depend on
  TMDB would be slow, flaky, and a waste of rate limit. Refreshing from TMDB is a deliberate act
  (and, later, the `infra/` cron).
- **One retry on 429, then raise.** TMDB throttles with `429 + Retry-After`; a single retry turns a
  transient throttle into a pause rather than a failed ingest. A 401 (bad key) is not retried — it
  fails loudly, because retrying a bad credential only delays the real diagnosis.

**Cost accepted.** Popularity-ordered ingestion is a convenience sample, not a representative
catalog: it over-weights recent blockbusters and says nothing about the long tail. It is the right
*first* fill — enough real films to make retrieval quality observable — but "ranked from TMDB
popular" is not "ranked from a representative film corpus", and any quality number measured on it
should say so, exactly as ADR-0013 requires of the seed.

**Still owed in 1C.** Spotify, Google Books and Yelp clients (each blocked on its own credential),
and the recipe source. When they land they add sources; they do not touch the pipeline.

---

## ADR-0018 — Slice 1C, music: the Spotify client, app-token auth and genre enrichment — *2026-08-25*

**Decision.** `app/ingestion/spotify.py` ingests new-release albums from Spotify into the music
domain, normalized to `CatalogRecord`, on demand via `scripts/ingest_spotify.py`. It authenticates
with the **Client Credentials** flow and enriches genres from the artist. Tested entirely against
`httpx.MockTransport`; no key, no network.

**Auth: Client Credentials, not a user token — and why it matters.** Spotify issues two very
different kinds of token. The web console's "Get Token" button, and the authorization-code flow,
produce a *user-scoped* token: it can read `/v1/me`, it expires in about an hour, and it cannot be
refreshed without the app's secret. That is the wrong credential for catalog ingestion, which is
app-level and must not depend on any person being signed in. The right one is the Client
Credentials flow: the app POSTs its **client id + secret** (HTTP Basic) to `accounts.spotify.com`
and gets back a short-lived *app* token, cached for the ingest and re-minted next run. So `.env`
holds `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET`, never a bearer token. (During development a
user access token was offered as "the Spotify key"; it was declined for exactly this reason and not
stored.)

**Genres come from the artist, so the client enriches.** A Spotify album carries its artists' ids
and names but not their genres — genres live on the full artist object. The client pulls a page of
albums, collects the artist ids, batch-fetches `/v1/artists` (50 per call), and unions the genres
onto each album. This is the structural analog of ADR-0017's TMDB genre map. It is not optional
polish: an album has no synopsis, so without genres a music record embeds from title + artist +
year alone, which barely locates it in the shared space that is the whole product.

**Cost accepted.** Two, both honest. *New releases is a convenience sample* skewed to this month's
pop — the same class of cost as TMDB "popular" (ADR-0017), and any quality number off it must say
so. And *genre-less artists yield thin text*: a brand-new artist Spotify has not yet tagged
produces a record with an empty genre list and a correspondingly weak embedding. Both are tunable
later — a broader seeding strategy (categories, search over a curated query set) and, eventually,
audio-feature-derived descriptors — and neither blocks the pipeline.

**Still owed in 1C.** Google Books and Yelp clients, and the recipe source.

**Superseded as the live music source by ADR-0019.** The client is correct and kept, but Spotify's
Web API turned out to require the app owner to hold Premium, so music ingests from MusicBrainz
instead. The Spotify code stays behind its tests, ready if a Premium-owned app is ever supplied.

---

## ADR-0019 — Spotify's Web API requires the app owner to have Premium; music ingests from MusicBrainz — *2026-08-25*

**Decision.** The live music source is **MusicBrainz** (`app/ingestion/musicbrainz.py`), not Spotify.
The Spotify client (ADR-0018) is kept, correct and tested, but is not the source that fills the
music domain, because its live path is walled off behind a subscription the project does not have.

**What we found.** With valid `SPOTIFY_CLIENT_ID`/`SPOTIFY_CLIENT_SECRET`, the Client Credentials
token exchange *succeeds* — a real app token comes back — but every Web API data endpoint
(`/search`, `/artists`, `/browse/new-releases`, all of them) answers `403` with the body:
*"Active premium subscription required for the owner of the app."* This is a 2025 Spotify policy:
the account that owns the developer app must hold an active Premium subscription before the Web API
returns any data to a client-credentials token. It is not a bug, a scope error, or a fixable
configuration — it is an account-tier gate on the owner, and the project's account is on the free
tier. ADR-0018's design was sound; the platform moved the goalposts.

**Why MusicBrainz.** It is free, open, and unauthenticated — no owner subscription, no key, no
per-app gate that a policy change can close. It also happens to make a *better* music seed than
Spotify's new-releases would have: instead of this month's pop, a spread of genre searches
(`tag:jazz AND primarytype:album`, `tag:rock …`, eight in all) pulls a cross-style catalog, which is
what a taste system wants. And genres need no enrichment call — a release-group search result
already carries folksonomy `tags`, so records are substantive (128–159 char embedding text on real
data) from a single request per page.

**Two constraints it imposes, both handled in the client.**

- **A descriptive User-Agent is mandatory.** MusicBrainz blocks requests that do not identify the
  application; the client sets one on every request and refuses to construct without it.
- **One request per second.** Exceeding it earns a `503`. The client paces itself between requests
  (never before the first) and backs off once on `503`, mirroring the other clients' 429 handling.

**A note on genre ordering, kept honest.** Tags are ordered by vote count, then name. The *search*
endpoint returns those counts uniformly as 1, so in practice the order there is alphabetical — still
deterministic, which is the property that matters (an item's embedding text must not change just
because tags came back reordered). The count ordering becomes meaningful only against endpoints that
return real vote tallies; the code is ready for that without change.

**Cost accepted.** Genre-search results are ranked by MusicBrainz's text relevance, not by any notion
of popularity or quality, so this is a broad sample, not a curated one — the same honesty ADR-0013
and ADR-0017 demand: a quality number measured on it must say what catalog produced it.

**Still owed in 1C.** Google Books and Yelp clients, and the recipe source.

---

## ADR-0020 — Slice 1C, books: Google Books, and why books are the richest domain — *2026-08-26*

**Decision.** `app/ingestion/googlebooks.py` ingests volumes from Google Books into the books
domain, on demand via `scripts/ingest_googlebooks.py`. Structurally the simplest client so far: one
GET per page, the key as a query parameter, no token exchange and no enrichment call.

**Why books matter disproportionately to the shared space.** ADR-0004's premise is that a film and a
novel about the same thing land near each other. That only works if both are *described* in
comparable prose. Films have synopses (ADR-0017) and music has only genre tags (ADR-0019), but a book
volume carries several hundred characters about what it is actually about — measured at 307–437
characters on live data. Books are therefore the domain most likely to pull the cross-domain
neighbourhoods into shape, and the least likely to embed thinly.

**Three shape decisions.**

- **Subtitles are folded into the title.** For non-fiction the subtitle carries the subject matter —
  "Sapiens" says little, "A Brief History of Humankind" says what the book is — so it belongs in the
  text the encoder reads.
- **Genre breadth comes from the query set, not the response.** A `subject:fiction` search echoes
  `Fiction` back as the only category, so eight subject queries (fiction, science, history,
  biography, philosophy, poetry, psychology, travel) are what keep the books domain from collapsing
  onto one shelf.
- **The walk stops on the first empty page, not only at `totalItems`.** Google reports that count as
  an approximation and will hand back a short or empty page well before reaching it; trusting the
  number alone would spin.

**Cost accepted.** ISBNs are stored when present but not yet used; they exist so a second book source
could later be de-duplicated against this one. And subject-ranked results are a convenience sample in
the same sense as ADR-0017's "popular" — fine for making the domain real, not a representative corpus.

**Still owed in 1C.** Restaurants (see ADR-0021) and the recipe source.

---

## ADR-0021 — Restaurants come from Google Places, not Yelp — and reviews become embedding text — *2026-08-26*

**Decision.** The restaurants domain is filled by **Google Places (New)**
(`app/ingestion/googleplaces.py`), replacing the spec's assumed Yelp client, which is dropped
unbuilt. `YELP_API_KEY` is removed from configuration in favour of `GOOGLE_PLACES_API_KEY`. Review
text is normalized into the record and — via a new `reviews` key in `DESCRIPTIVE_KEYS` — into the
embedding itself.

**The requirement that forced this.** The system has to work in India, including very small towns,
and in Kuwait. Yelp is effectively a North American and Western European product and does not serve
those markets. That alone disqualifies the spec's choice.

**OpenStreetMap was measured, not assumed.** It is free, unauthenticated and covers the target
regions, so it was the obvious candidate and was tested first against live Overpass:

| Location | Named restaurants | With a cuisine tag |
|---|---|---|
| Ponnani, Kerala (small town) | 12 | **0** |
| Jahra, Kuwait | 56 | **2** |

So OSM has *coverage* but not *content* — most entries are a name and nothing else ("Bombay Hotel",
two tags total). A taste system cannot place a restaurant it knows only the name of, so OSM fails on
exactly the axis that matters. Google Places covers the same towns and returns review text,
editorial summaries and typed cuisines; it is the only source measured that satisfies both.

**Reviews are the taste signal, so they are embedded.** This is the substantive modelling decision. A
film has a synopsis and a book has a description, but a restaurant has neither: its name and category
say what it *is* and nothing about what it is *like*. What visitors wrote is the only real signal, so
`reviews` was added to `DESCRIPTIVE_KEYS`. The change is purely additive — verified against the seed
catalog, where zero records carry a `reviews` key, so no existing embedding text changed.

**Reviews are capped, deliberately.** At most 3 reviews of 400 characters each. Unbounded review
prose would fill the encoder's window and crowd out cuisine, description and every other field —
the restaurant equivalent of the CDN-host failure that `DESCRIPTIVE_KEYS` exists to prevent. Both
numbers are **unmeasured priors**, in the same class as ADR-0010's half-life and ADR-0015's hazard
rate, and are tunable once the restaurant rail can be scored.

**Address and rating are stored but not described.** An address identifies a place and a rating
scores it; neither is a taste. They stay in `raw_metadata`, outside `DESCRIPTIVE_KEYS`, so two
unrelated restaurants do not look similar for sharing a city or a star count.

**Cost accepted, including a licensing constraint.** Places is a paid API beyond its free monthly
allowance — the first source in the project that is not free, and the ingest is billed per field mask,
which is why the mask requests exactly what is embedded and nothing more. More importantly Google's
terms permit storing `place.id` indefinitely but **not** the rest of the content beyond 30 days.
This project therefore treats restaurant content as *refreshed, not archived*: the ingest is designed
to be re-run on a schedule, and `upsert_items` updates rows in place rather than accumulating copies.
That obligation belongs in `infra/`'s cron alongside the other refresh jobs, and is **not yet
scheduled** — it is owed work, recorded here so it is not forgotten.

**Still owed in 1C.** The recipe source, and the Places refresh cron above.

---

## ADR-0022 — Slice 1C closes: Spoonacular for recipes, and what a recipe record deliberately omits — *2026-08-30*

**Decision.** Recipes come from Spoonacular (`app/ingestion/spoonacular.py`), ingested by cuisine
rather than by anything geographic, normalized to the same `CatalogRecord` as the other four
sources. This is the fifth and last domain of slice 1C.

**Recipes are the one domain with no geography, and that changes the coverage question.** ADR-0021
dropped Yelp because it barely covers India or Kuwait, and a restaurant you cannot reach is
worthless. During this work the same objection was raised against recipe sources — and it does not
hold. A biryani recipe is the same recipe in Ponnani, Kuwait City or anywhere else. What matters for
recipes is **cuisine breadth**, not location, which is a far easier problem and a different test.

**So coverage was measured, not assumed** — the same discipline ADR-0021 applied to OpenStreetMap.
Spoonacular's free tier returns roughly: Italian 271, Mexican 179, **Indian 121**, Middle Eastern 33,
Japanese 29, Thai 25, Korean 23, African 2. It is plainly Western-skewed, but Indian is the third
largest cuisine on the platform and Middle Eastern is present, which is enough to fill the domain
without misrepresenting it. African at 2 is effectively absent and is not claimed otherwise.

**What a recipe record deliberately does not describe.** Spoonacular returns a `summary`, and it is
generated boilerplate: *"could satisfy your Indian craving in around 45 minutes. This recipe serves 6
and costs 94 cents per serving."* That is price, effort and portion count — none of which say how a
dish tastes — and handing it to the encoder would dilute every recipe embedding with the same
templated filler. It is therefore **not** in the described fields, on exactly the reasoning ADR-0021
used for a restaurant's address and rating: those identify or score a thing rather than saying what
it is like.

What is described instead is cuisine, dish type, diet and above all the **ingredient list**. A
recipe has no synopsis, but "curry powder, garam masala, ground coriander, black-eyed peas" locates a
dish in the shared space better than any prose summary would. `readyInMinutes` is stored for a card
to show and likewise not described — 45 minutes is effort, not flavour.

**A 402 is not retried.** Spoonacular bills the free tier in points per day and answers `402` when
the budget is spent. That cannot succeed on retry, so unlike 429/500/503 it is absent from the
retryable set (`app/ingestion/http.py`) — retrying would only spend tomorrow's budget sooner and hide
the real cause. For the same reason the ingest script defaults to one page per cuisine rather than
the largest run the API would allow.

**Cost accepted, and one number worth stating.** On the live catalog the recipe rail scores
0.11–0.14 cosine, against 0.4+ on the film rail. Recipes genuinely sit further from films and music
in the shared space, so cross-domain recommendations *into* recipes are weaker than within the
media domains. That is a real limitation of describing a dish by its ingredients, it is visible in
the product, and it should not be quoted as if the rails were equally strong.

**Slice 1C is now closed**: films (TMDB), music (MusicBrainz), books (Google Books), restaurants
(Google Places) and recipes (Spoonacular). The Places refresh cron from ADR-0021 remains owed.

---
