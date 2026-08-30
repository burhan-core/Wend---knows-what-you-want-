"""The retry policy every upstream client shares.

Each client had grown its own copy of the same loop, all with `_MAX_RETRIES = 1`,
and that turned out to be wrong in the same way five times over: a single transient
503 - on the first request of a run, from a service that answered the identical
query fine seconds later - was enough to kill an entire ingest. MusicBrainz and
Google Books were both observed doing exactly that during a live run.

The loop lives here so the policy is one thing to reason about and one thing to
tune. Clients supply only what genuinely differs between them: how to send the
request, and which statuses that particular API uses to mean "slow down".
"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

# Four retries with doubling gaps spans roughly 15 seconds of transient
# unavailability, which covered every flap observed in practice, without retrying
# so long that a genuinely down service hangs the run.
DEFAULT_MAX_RETRIES = 4
DEFAULT_BASE_DELAY = 1.0

# 429 is an explicit rate limit; 503 is the shed-load answer both MusicBrainz and
# Google Books return under pressure. Everything else - 401, 403, 400 - is a
# request that cannot succeed by being repeated, and retrying it only delays the
# real diagnosis while burning quota.
DEFAULT_RETRYABLE = (429, 503)


async def send_with_retries(
    send: Callable[[], Awaitable[httpx.Response]],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY,
    retryable: tuple[int, ...] = DEFAULT_RETRYABLE,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, Any]:
    """Send a request, retrying retryable statuses with exponential backoff.

    `send` is a zero-argument coroutine returning a response, so this works
    unchanged for a GET with query parameters and for a POST with a JSON body -
    the clients differ there and nowhere else that matters.

    Returns the decoded JSON body. Raises `httpx.HTTPStatusError` on a
    non-retryable status, or once the retry budget is spent.
    """
    for attempt in range(max_retries + 1):
        response = await send()
        if response.status_code in retryable and attempt < max_retries:
            # Doubling rather than a flat wait: a service shedding load recovers
            # faster when callers spread out instead of all returning together.
            backoff = base_delay * (2**attempt)
            # A server naming its own delay is honoured when it asks for *longer*.
            # A shorter Retry-After does not get to override the spacing chosen
            # here - the point of backing off is to actually back off.
            retry_after = float(response.headers.get("Retry-After", 0.0))
            await sleep(max(backoff, retry_after))
            continue
        response.raise_for_status()
        return response.json()

    # Unreachable: the final iteration cannot `continue`, so it either returns or
    # raises. Present so the type checker sees a terminating path.
    raise RuntimeError("retry loop exited without returning")
