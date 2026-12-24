"""HTTP resilience: retry, circuit breaker, and rate limiting.

The only module in maverick/ that wraps outbound HTTP calls with retry,
circuit-breaking, and rate-limiting behavior. Consumes `HttpSettings` from
`maverick.platform.config`.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import httpx2

from maverick.platform.config import HttpSettings, get_platform_settings

T = TypeVar("T")

_DEFAULT_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


class CircuitOpenError(Exception):
    """Raised when a call is rejected because the breaker is open."""

    def __init__(self, name: str, seconds_until_half_open: float) -> None:
        self.name = name
        self.seconds_until_half_open = seconds_until_half_open
        super().__init__(
            f"Circuit breaker '{name}' is open; retry in {seconds_until_half_open:.2f}s"
        )


class CircuitBreaker:
    """Per-service circuit breaker: CLOSED -> OPEN -> HALF_OPEN -> CLOSED.

    Counts consecutive failures. Opens once the failure threshold is
    reached. After the recovery window elapses, a single call is let
    through as a probe in the HALF_OPEN state: success closes the
    breaker, failure reopens it with a fresh recovery window. An
    `asyncio.Lock` guards state/counter transitions so that only the
    task that performs the open->half_open transition becomes the
    probe; every other concurrently-waiting caller fails fast with
    `CircuitOpenError` instead of queueing behind the probe. Cancelling
    that probe reopens the breaker with a fresh recovery window. Results
    from calls admitted before a newer open or explicit reset are ignored
    for breaker state transitions.
    """

    def __init__(self, name: str, settings: HttpSettings) -> None:
        self.name = name
        self._settings = settings
        self._state = "closed"
        self._failure_count = 0
        self._opened_at: float | None = None
        self._lock = asyncio.Lock()
        self._generation = 0

    @property
    def state(self) -> str:
        return self._state

    def reset(self) -> None:
        """Reset the breaker to CLOSED with no recorded failures."""
        self._state = "closed"
        self._failure_count = 0
        self._opened_at = None
        self._generation += 1

    def _open(self) -> None:
        """Start a new recovery window, invalidating older in-flight calls."""
        self._state = "open"
        self._opened_at = time.monotonic()
        self._generation += 1

    def _seconds_until_half_open(self) -> float:
        if self._opened_at is None:
            return 0.0
        elapsed = time.monotonic() - self._opened_at
        remaining = self._settings.breaker_recovery_seconds - elapsed
        return max(0.0, remaining)

    async def call(
        self, fn: Callable[..., Awaitable[T]], *args: Any, **kwargs: Any
    ) -> T:
        is_probe = False
        async with self._lock:
            if self._state == "open":
                if self._seconds_until_half_open() > 0:
                    raise CircuitOpenError(self.name, self._seconds_until_half_open())
                # Recovery window elapsed: this task becomes the sole probe.
                self._state = "half_open"
                is_probe = True
            elif self._state == "half_open":
                # A probe is already in flight; fail fast rather than
                # queueing behind its outcome.
                raise CircuitOpenError(self.name, self._seconds_until_half_open())

            generation = self._generation

        try:
            result = await fn(*args, **kwargs)
        except asyncio.CancelledError:
            async with self._lock:
                if is_probe and generation == self._generation:
                    self._open()
            raise
        except Exception:
            async with self._lock:
                if generation == self._generation:
                    if is_probe:
                        self._open()
                    else:
                        self._failure_count += 1
                        if (
                            self._failure_count
                            >= self._settings.breaker_failure_threshold
                        ):
                            self._open()
            raise
        else:
            async with self._lock:
                if generation == self._generation:
                    self._failure_count = 0
                    self._state = "closed"
                    self._opened_at = None
            return result


_breakers: dict[str, CircuitBreaker] = {}


def get_breaker(name: str, settings: HttpSettings | None = None) -> CircuitBreaker:
    """Return the process-global breaker for `name`, creating it on first use."""
    if name not in _breakers:
        _breakers[name] = CircuitBreaker(name, settings or HttpSettings())
    return _breakers[name]


def reset_breakers() -> None:
    """Clear the process-global breaker registry (for tests)."""
    _breakers.clear()


class RateLimiter:
    """Async token-bucket rate limiter."""

    def __init__(self, rate_per_second: float, burst: float | None = None) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be positive")
        self._rate = rate_per_second
        self._capacity = burst if burst is not None else rate_per_second
        self._tokens = self._capacity
        self._updated_at = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                elapsed = now - self._updated_at
                self._updated_at = now
                self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)

                if self._tokens >= 1:
                    self._tokens -= 1
                    return

                deficit = 1 - self._tokens
                wait_seconds = deficit / self._rate
                await asyncio.sleep(wait_seconds)


async def request_with_retry(
    client: httpx2.AsyncClient,
    method: str,
    url: str,
    *,
    retries: int,
    backoff_base: float,
    retry_statuses: frozenset[int] | set[int] = _DEFAULT_RETRY_STATUSES,
    **kwargs: Any,
) -> httpx2.Response:
    """Issue a request, retrying on named statuses and transport errors.

    Retries with exponential backoff (`backoff_base * 2**attempt`). When
    retries are exhausted, the last response is returned (not raised) if
    the failure was a retryable status; a transport error is re-raised.
    """
    response: httpx2.Response | None = None
    for attempt in range(retries + 1):
        try:
            response = await client.request(method, url, **kwargs)
        except httpx2.TransportError:
            if attempt >= retries:
                raise
            await asyncio.sleep(backoff_base * 2**attempt)
            continue

        if response.status_code not in retry_statuses:
            return response
        if attempt >= retries:
            return response
        await asyncio.sleep(backoff_base * 2**attempt)

    assert response is not None
    return response


def create_client(
    settings: HttpSettings | None = None,
    *,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> httpx2.AsyncClient:
    """Build an `httpx2.AsyncClient` configured from `HttpSettings`."""
    if settings is None:
        settings = HttpSettings()
    return httpx2.AsyncClient(timeout=settings.timeout_seconds, transport=transport)


_rate_limiters: dict[str, RateLimiter] = {}


def _get_rate_limiter(name: str, settings: HttpSettings) -> RateLimiter:
    """Return the process-global rate limiter for `name`, creating it on first use."""
    if name not in _rate_limiters:
        _rate_limiters[name] = RateLimiter(settings.rate_limit_per_second)
    return _rate_limiters[name]


async def request_resilient(
    name: str,
    client: httpx2.AsyncClient,
    method: str,
    url: str,
    *,
    settings: HttpSettings | None = None,
    retry_statuses: frozenset[int] | set[int] = _DEFAULT_RETRY_STATUSES,
    **kwargs: Any,
) -> httpx2.Response:
    """Rate-limited, circuit-broken, retrying request for a named dependency.

    The composed default for outbound calls: resolves `settings` (the
    parameter, or the process-wide platform HTTP settings), waits for the
    shared per-`name` rate limiter, then runs `request_with_retry` through
    the per-`name` circuit breaker so a persistently failing dependency
    stops taking traffic (raising `CircuitOpenError`) instead of retrying
    into it forever. Exhausted retryable error statuses raise inside the
    breaker; other statuses remain available to provider-specific handling.
    """
    resolved_settings = settings or get_platform_settings().http
    await _get_rate_limiter(name, resolved_settings).acquire()
    breaker = get_breaker(name, resolved_settings)

    async def _attempt() -> httpx2.Response:
        response = await request_with_retry(
            client,
            method,
            url,
            retries=resolved_settings.retries,
            backoff_base=resolved_settings.backoff_base_seconds,
            retry_statuses=retry_statuses,
            **kwargs,
        )
        if response.status_code in retry_statuses:
            response.raise_for_status()
        return response

    return await breaker.call(_attempt)
