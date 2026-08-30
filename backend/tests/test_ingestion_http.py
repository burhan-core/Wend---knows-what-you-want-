"""The shared retry policy every upstream client sends its requests through.

This exists because the policy was wrong in the same way five times over. Each
client had grown its own near-identical retry loop with `_MAX_RETRIES = 1`, and a
single transient 503 - on the very first request of a run, from a service that
served the identical query fine seconds later - was enough to kill a whole ingest.
Both MusicBrainz and Google Books were observed doing exactly that.

Fixing it in five places would have left five chances to drift apart, so the loop
lives here and the clients supply only what differs: how to send the request.
"""

import httpx
import pytest

from app.ingestion.http import send_with_retries


def _response(status: int, *, headers: dict[str, str] | None = None, body: dict | None = None):
    # A request must be attached or `raise_for_status()` cannot report what failed.
    return httpx.Response(
        status,
        headers=headers or {},
        json=body if body is not None else {},
        request=httpx.Request("GET", "https://example.test/resource"),
    )


class _Sender:
    """A fake send callable returning a scripted sequence of responses."""

    def __init__(self, *responses: httpx.Response) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def __call__(self) -> httpx.Response:
        self.calls += 1
        # The last scripted response repeats, so a test can script "always 503".
        index = min(self.calls - 1, len(self._responses) - 1)
        return self._responses[index]


class TestSendWithRetries:
    async def test_returns_json_and_does_not_sleep_on_a_first_time_success(self):
        send = _Sender(_response(200, body={"ok": True}))
        slept: list[float] = []

        async def sleep(seconds: float) -> None:
            slept.append(seconds)

        result = await send_with_retries(send, sleep=sleep)
        assert result == {"ok": True}
        assert send.calls == 1
        assert slept == []

    async def test_retries_repeatedly_with_doubling_gaps(self):
        """The bug this whole module exists for: one retry was not enough."""
        send = _Sender(
            _response(503), _response(503), _response(503), _response(200, body={"ok": True})
        )
        slept: list[float] = []

        async def sleep(seconds: float) -> None:
            slept.append(seconds)

        result = await send_with_retries(send, sleep=sleep, base_delay=1.0)
        assert result == {"ok": True}
        assert send.calls == 4
        # Doubling, not flat: a service shedding load recovers faster when callers
        # spread out instead of all returning at the same moment.
        assert slept == [1.0, 2.0, 4.0]

    async def test_retry_after_wins_when_it_asks_for_longer(self):
        send = _Sender(
            _response(503, headers={"Retry-After": "9"}), _response(200, body={"ok": True})
        )
        slept: list[float] = []

        async def sleep(seconds: float) -> None:
            slept.append(seconds)

        await send_with_retries(send, sleep=sleep, base_delay=1.0)
        assert slept == [9.0]

    async def test_our_backoff_wins_when_retry_after_is_shorter(self):
        """A server asking us back sooner than our curve does not get to override
        the spacing we chose; the point of backing off is to actually back off."""
        send = _Sender(
            _response(503, headers={"Retry-After": "0"}), _response(200, body={"ok": True})
        )
        slept: list[float] = []

        async def sleep(seconds: float) -> None:
            slept.append(seconds)

        await send_with_retries(send, sleep=sleep, base_delay=2.0)
        assert slept == [2.0]

    async def test_gives_up_after_the_budget_and_raises(self):
        """Retrying forever would hang an ingest on a genuinely down service."""
        send = _Sender(_response(503))
        slept: list[float] = []

        async def sleep(seconds: float) -> None:
            slept.append(seconds)

        with pytest.raises(httpx.HTTPStatusError):
            await send_with_retries(send, sleep=sleep, max_retries=4)
        assert send.calls == 5  # the initial attempt plus four retries

    async def test_a_non_retryable_error_raises_immediately(self):
        """A 401 is a bad credential, not congestion. Retrying it only delays the
        real diagnosis and burns quota on a request that cannot succeed."""
        send = _Sender(_response(401))
        slept: list[float] = []

        async def sleep(seconds: float) -> None:
            slept.append(seconds)

        with pytest.raises(httpx.HTTPStatusError):
            await send_with_retries(send, sleep=sleep)
        assert send.calls == 1
        assert slept == []

    async def test_the_retryable_set_is_configurable(self):
        """Not every source uses the same status to mean 'slow down'."""
        send = _Sender(_response(429), _response(200, body={"ok": True}))
        slept: list[float] = []

        async def sleep(seconds: float) -> None:
            slept.append(seconds)

        # 429 not in the retryable set -> raises rather than retrying.
        with pytest.raises(httpx.HTTPStatusError):
            await send_with_retries(send, sleep=sleep, retryable=(503,))
        assert send.calls == 1
