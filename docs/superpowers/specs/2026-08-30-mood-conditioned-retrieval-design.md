# Slice 2A — Mood-conditioned retrieval

*Design, 2026-08-30. Status: awaiting review.*

## What this slice is

Mood stops being decoration and starts steering recommendations.

Today `app/services/mood.py` computes the modal mood tag over a user's recent check-ins and hands it
to the dashboard, which uses it to pick a background colour. That is its only consumer.
`recommend()` takes `(user_id, domain, limit)` and no mood at all, so a user who says they feel
melancholic gets byte-identical recommendations to one who says they feel energetic. The check-in is
asked for on every event and then, in the part of the product that matters, ignored.

This slice makes the mood a user is in bend what they are shown, across all five domains, without a
schema change or a new external dependency.

## Why this before "food spots near me"

The originating request was a location-aware restaurant rail that tracks offers and matches them to
the user's mood. That decomposes into four separable pieces, and they are not equally ready:

| Piece | Blocked by | Notes |
|---|---|---|
| **Mood-conditioned retrieval** | nothing | this slice |
| Geo-aware restaurants | Places API enablement, running cost | coordinates, geo filter, on-demand ingest |
| Offers tracking | **no data source** | see below |
| Recipes (fifth domain) | source selection | closes slice 1C |

Mood goes first for a reason beyond product payoff: **it is the cheapest change of the four.** The
taste vector is used only as a *direction* for cosine retrieval, so conditioning it means changing
how the query vector is constructed and nothing else. No migration, no new columns, no Qdrant
change, no new API credential. Geo, by contrast, needs coordinates on `items`, a geo index, a new
request parameter, and a paid ingest path.

It is also cross-cutting. The same mechanism conditions films, music, books, restaurants and recipes
alike, because they already share one embedding space (ADR-0004). Building mood *inside* the
restaurant work would have buried a general capability in a domain-specific corner.

**On offers, recorded here so the decision is not relitigated later.** Google Places exposes no
offers, deals or promotions field. Neither, as far as could be established, does any free API with
coverage of the regions this deployment targets: Zomato's public API moved to partner-only access
around 2021, Swiggy publishes none, and Yelp's Deals API is long withdrawn — and ADR-0021 already
removed Yelp for coverage reasons. Offers therefore cannot be an ingestion client the way TMDB,
MusicBrainz, Google Books and Places were; they would need user contribution, manual curation, or a
partner feed. That is a different kind of work and is out of scope here.

What makes this bearable is that **a discount is not a mood.** "20% off on Tuesdays" says nothing
about how a place feels. Places does expose atmosphere attributes — `liveMusic`, `outdoorSeating`,
`servesCocktails`, `servesCoffee`, `goodForGroups`, opening hours, price level — which map to mood
far more directly than a promotion would. The mood-matching half of the original request is
reachable without any offers data at all.

## The mechanism

Three vectors are blended into the query.

```
γ  = n_mood / (k_mood + n_mood)
mood_component = normalize(γ · mood_taste + (1 − γ) · mood_anchor)
query          = normalize((1 − λ) · taste + λ · mood_component)
```

**`taste`** is the existing vector from `compute_taste_vector`, over every event. Unchanged.

**`mood_anchor`** is the shared encoder's embedding of a fixed descriptive phrase per mood. The
phrasing is load-bearing and is discussed below.

**`mood_taste`** is the taste vector computed from events *logged in that mood*.
`compute_taste_vector` already accepts a `domain` filter that restricts which events contribute;
this adds a `mood` filter of exactly the same shape. It is `None` when the user has no events in
that mood, which is the normal case early on.

### Why γ, and why this shape

γ decides how much of the mood component comes from the user's own history rather than from the
encoder's semantics.

At zero events in a mood, γ = 0 and the rail bends toward the *semantic* idea of cozy — which works
on day one, for a brand-new account, with no mood history whatsoever. As the user logs cozy
evenings, γ climbs toward 1 and the rail bends instead toward **their** cozy, learned from labels
they supplied themselves.

This is deliberately ADR-0010's seed-decay shape (`α = k/(k+n)`) reused rather than a new idea. That
ADR blends a weak prior against accumulating behaviour on the same argument: the prior is what you
have before evidence, and it should get out of the way as evidence arrives. Using one shape for both
means one concept to understand and one constant family to tune.

`k_mood` takes ADR-0010's `k = 15` as its starting value for the same reason that ADR chose it — it
is the point at which the prior and the evidence contribute equally — and is a separate name only so
the two can diverge once either is measured. It is a fourth unmeasured constant in the sense that it
could be tuned independently, but it is not a fourth *guess*: it inherits an existing one rather
than inventing a new one.

### Why λ, and why it defaults low

λ controls how far mood is allowed to bend the rail at all. It is separate from γ on purpose: γ asks
*where the mood component comes from*, λ asks *how much it matters*. Conflating them would mean a
user with lots of mood history necessarily gets a more mood-dominated rail, which is not the same
claim.

**λ = 0 reproduces current behaviour exactly.** This is the single most useful property in the
design. It makes the entire feature a testable delta against today's output, gives a kill switch
that needs no code change, and means a regression test can assert byte-identical rails with mood
conditioning disabled.

## The mood anchor text

The anchor is the part most likely to be quietly wrong, so it gets its own section.

`embedding_text` produces `"{title} A {domain}. {descriptive terms}"` — for example,
`"Kind of Blue A music. jazz, modal jazz, cool jazz Miles Davis 1959"`. It is overwhelmingly
adjectives, genre words and short descriptive prose. An anchor written in a different register — a
question, an instruction, a bare single word — risks embedding into a different region of the space
than any item occupies, and a query vector pointed there retrieves by accident rather than by
meaning.

Anchors are therefore written as descriptive adjective phrases in the same register:

```
COZY         "Cozy. Warm, intimate, comforting, gentle, quiet, soft, tender."
ENERGETIC    "Energetic. Loud, fast, bright, restless, exuberant, driving."
MELANCHOLIC  "Melancholic. Sad, wistful, aching, lonely, elegiac, tender."
ADVENTUROUS  "Adventurous. Bold, strange, surprising, unfamiliar, daring, wild."
CALM         "Calm. Still, spacious, unhurried, serene, meditative, clear."
```

These are asserted, not measured. They are a starting point to be tuned once retrieval quality can
be scored, and the ADR will say so.

Anchors are embedded once and cached, not recomputed per request. There are five of them and they
never change between deploys.

## Mood resolution

Which mood conditions a given request is decided by a chain, behind an interface so the eventual
learned model slots in without touching callers — the same arrangement ADR-0014 used for `Ranker`.

```
ResolvedMood(tag: MoodTag | None, source: MoodSource, confidence: float)

DECLARED    the request carried an explicit mood       always wins
CONTEXTUAL  time of day × day of week prior            no training required
INFERRED    mood.py's modal recent check-in            existing behaviour
NONE        nothing available                          λ effectively 0; today's rail
```

The resolved source is reported in the response, exactly as `model_version` reports which model
ranked. A rail the user finds baffling should be explainable by what the system thought they were
feeling and why it thought so.

### Two traps this arrangement avoids

**Circularity.** Inferring mood from what the user is currently browsing, and then ranking by that
inferred mood, is a feedback loop that amplifies whatever they clicked first. It degrades worst for
precisely the user the feature exists for: someone whose mood tonight differs from their habit. The
chain avoids it by never treating *consumption within a session* as mood evidence.

**Training on its own output.** When a learned resolver arrives, it must train on **declared**
check-ins only, never on moods the system itself inferred. Training on inferred labels reintroduces
the same loop through the training set instead of the request path. This is a hard constraint on the
future component and belongs in the ADR, not in a code comment discovered later.

### The contextual prior is an assertion

The time-of-day × day-of-week map is not a measurement. "Friday at 22:00 is energetic" is a claim
about people in general, it is culturally loaded, and it will be wrong for someone. It is included
because it is genuinely predictive on day one and requires no training data, and it is documented as
a prior on the same footing as ADR-0010's `k = 15` and Phase 2's `1/60` hazard rate — tunable once
real check-ins accumulate.

This slice adds **three** genuinely new unmeasured constants — λ, the anchor phrasings, and the
time→mood map — to a project that already carries two, plus `k_mood`, which inherits ADR-0010's
value rather than inventing one. That is a real cost, named here rather than discovered later.

## Why not a learned model now

Because it cannot be trained yet, and this project has been here twice.

ADR-0014 ships an untrained cosine ranker because Phase 0 training never ran. ADR-0015 verifies
changepoint detection against synthetic items because the bundled catalog cannot produce thirty
events per regime. A mood classifier introduced now would be the third component blocked on the same
missing thing, and the honest version of it would be a stub reporting that it is a stub.

The labels needed to train it are already being collected on every event. The correct sequencing is
to make the chain useful now, keep accruing declared check-ins, and train when there is something to
train on — with the interface already in place so nothing above it changes.

## Surface

```
GET /api/v1/recommendations?domain=movie&mood=cozy      # mood optional
```

The response gains a `mood` object reporting the resolved tag and its source:

```json
{ "domain": "movie", "model_version": "cosine_v0_untrained",
  "mood": { "tag": "cozy", "source": "declared" }, "items": [ ... ] }
```

`GET /api/v1/dashboard` conditions its rails the same way, resolving mood once and reusing it across
domains so every rail on a screen agrees about what the user is feeling.

An unrecognised mood value is a 422 from the existing enum validation, not a silent fallback: a
client sending `mood=hungry` has a bug, and quietly serving an unconditioned rail would hide it.

## Files

| Path | Change |
|---|---|
| `app/services/mood_resolution.py` | **new** — the chain, `ResolvedMood`, `MoodSource`, contextual prior |
| `app/services/mood_anchor.py` | **new** — anchor texts, cached embeddings |
| `app/services/taste_vector.py` | add `mood` filter, mirroring the existing `domain` filter |
| `app/services/recommendations.py` | accept resolved mood, build the blended query vector |
| `app/api/routes/recommendations.py` | optional `mood` query parameter |
| `app/api/routes/dashboard.py` | resolve once, condition every rail |
| `app/api/schemas.py` | `mood` in the response |
| `docs/API_SPEC.md` | the new parameter and response field |
| `docs/DECISIONS.md` | ADR-0023 (ADR-0022 was taken by the recipe source) |

No migration. No model changes. No new dependency.

## Testing

Test-first, as every phase has been.

**Resolution chain.** Each precedence level in isolation, and that a declared mood beats a
contextual one beats an inferred one. Deterministic given a fixed clock, so the contextual prior is
injected a timestamp rather than reading `now()` internally.

**Blending.** That γ is 0 with no mood events and rises with them; that `mood_taste` being `None`
falls back cleanly to the anchor alone; that the result is normalized; that a user whose events
cancel out is handled the way `_normalize` already handles it, by declining to produce a direction
rather than inventing one.

**λ = 0 is byte-identical to today.** The regression guarantee, asserted directly.

**Mood changes the rail.** With λ > 0, two different moods against the same catalog and same user
produce measurably different orderings. This is the behavioural claim and it needs a real assertion,
not a smoke test.

**Cross-domain, marked `slow`.** The product claim is that mood moves *every* rail, so a cozy query
and an energetic query must retrieve different films *and* different music, using the real encoder.
This joins the five existing `slow` tests that load the 420MB model. As `README.md` already says of
those: nothing else in the suite can verify that the shared space is shared.

## Out of scope, deliberately

- **A learned mood resolver.** Interface only; see above.
- **Geo / "near me".** The next slice, and a genuinely bigger one.
- **Offers.** No data source; needs a different acquisition model entirely.
- **Recipes.** Closes slice 1C; unrelated to this mechanism.
- **Search logging.** Valuable as future model features and cheap to add, but it is not needed by
  anything in this slice, and adding a table and a write path for a consumer that does not exist yet
  would be speculative.

## Open questions for review

1. **Default λ.** Low enough to be a nudge, or high enough that the feature is obviously working?
   A nudge is safer and more honest given nothing is measured yet; a stronger default demonstrates
   the feature better in a screenshot. Recommendation: start low, tune once scoring exists.
2. **Should `NONE` and a low-confidence `INFERRED` behave identically?** Currently both effectively
   disable conditioning. An alternative is to scale λ by the resolver's confidence, which is more
   principled but adds a fourth tunable constant to a design that already adds three.
