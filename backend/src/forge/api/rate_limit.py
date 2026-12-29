from __future__ import annotations

import ipaddress
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from threading import Lock
from time import monotonic
from typing import Any, Protocol
from uuid import uuid4

IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


def client_address(
    peer: str | None,
    forwarded_for: Iterable[str],
    trusted_proxies: Sequence[IPNetwork],
) -> str:
    """Return the address to rate-limit a request by.

    The connecting address is used unless it belongs to a trusted proxy. Then
    X-Forwarded-For is read right to left, skipping further trusted proxies,
    and the first other address is the client. Entries left of it were
    written by the client and are ignored. Anything unparsable falls back to
    the last address that could be trusted.
    """
    if not peer:
        return "unknown"
    if not trusted_proxies or not _is_trusted(peer, trusted_proxies):
        return peer
    hops = [hop.strip() for header in forwarded_for for hop in header.split(",")]
    client = peer
    for hop in reversed(hops):
        try:
            address = str(ipaddress.ip_address(hop))
        except ValueError:
            break
        client = address
        if not _is_trusted(address, trusted_proxies):
            break
    return client


def _is_trusted(address: str, trusted_proxies: Sequence[IPNetwork]) -> bool:
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        return False
    return any(parsed in network for network in trusted_proxies)


class RateLimiterUnavailableError(Exception):
    """The shared limiter could not be consulted, so the request is refused."""


class RateLimiter(Protocol):
    async def allow(self, client_id: str) -> tuple[bool, int]:
        """Record a request; return whether it is allowed and the retry delay in seconds.

        Raises RateLimiterUnavailableError when the decision cannot be made.
        """
        ...

    async def aclose(self) -> None: ...


class SlidingWindowRateLimiter:
    """A bounded, process-local sliding-window request limiter.

    Clients with no request in the current window are forgotten, so memory
    follows recent clients rather than every address ever seen. Limits apply
    per process: several workers or instances each keep their own counts.
    Use RedisSlidingWindowRateLimiter to share one quota between them.
    """

    def __init__(
        self,
        limit: int,
        window_seconds: int,
        *,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._clock = clock
        self._requests: dict[str, deque[float]] = {}
        self._lock = Lock()
        self._next_sweep = clock() + window_seconds

    def check(self, client_id: str) -> tuple[bool, int]:
        """Record a request and return whether it is allowed and retry delay."""
        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            if now >= self._next_sweep:
                self._sweep(cutoff)
                self._next_sweep = now + self.window_seconds

            requests = self._requests.setdefault(client_id, deque())
            while requests and requests[0] <= cutoff:
                requests.popleft()

            if len(requests) >= self.limit:
                retry_after = max(1, int(requests[0] + self.window_seconds - now) + 1)
                return False, retry_after

            requests.append(now)
            return True, 0

    async def allow(self, client_id: str) -> tuple[bool, int]:
        return self.check(client_id)

    async def aclose(self) -> None:
        return None

    def tracked_clients(self) -> int:
        with self._lock:
            return len(self._requests)

    def _sweep(self, cutoff: float) -> None:
        stale = [key for key, requests in self._requests.items() if not requests or requests[-1] <= cutoff]
        for key in stale:
            del self._requests[key]


# One atomic step per request: drop entries older than the window, count the
# rest, and record this request only if it fits. Time comes from the Redis
# server, so instances with skewed clocks still share one window. The result
# is {allowed, milliseconds until the oldest entry leaves the window}.
_SLIDING_WINDOW_SCRIPT = """
local key = KEYS[1]
local limit = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local member = ARGV[3]
local clock = redis.call('TIME')
local now_ms = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
redis.call('ZREMRANGEBYSCORE', key, '-inf', now_ms - window_ms)
if redis.call('ZCARD', key) >= limit then
  local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
  return {0, tonumber(oldest[2]) + window_ms - now_ms}
end
redis.call('ZADD', key, now_ms, member)
redis.call('PEXPIRE', key, window_ms)
return {1, 0}
"""


class RedisSlidingWindowRateLimiter:
    """The same sliding window as SlidingWindowRateLimiter, shared through Redis.

    Every worker and instance pointed at one Redis (and key prefix) draws on
    one quota per client. Each client's key expires one window after its last
    allowed request. If Redis cannot be reached the request is refused rather
    than let through unlimited, because the limit exists to bound cost.
    """

    def __init__(self, client: Any, limit: int, window_seconds: int, *, key_prefix: str) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._client = client
        self._key_prefix = key_prefix
        self._script = client.register_script(_SLIDING_WINDOW_SCRIPT)

    @classmethod
    def from_url(cls, url: str, limit: int, window_seconds: int, *, key_prefix: str) -> RedisSlidingWindowRateLimiter:
        try:
            from redis.asyncio import Redis
        except ImportError as exc:  # pragma: no cover - depends on installed extras
            raise RuntimeError(
                "RATE_LIMIT_BACKEND=redis needs the redis extra: uv sync --extra redis"
            ) from exc
        # Short timeouts: a stalled Redis must not hold every request open.
        client = Redis.from_url(url, socket_timeout=1.0, socket_connect_timeout=1.0)
        return cls(client, limit, window_seconds, key_prefix=key_prefix)

    async def allow(self, client_id: str) -> tuple[bool, int]:
        try:
            allowed, retry_ms = await self._script(
                keys=[f"{self._key_prefix}{client_id}"],
                args=[self.limit, self.window_seconds * 1000, uuid4().hex],
            )
        except Exception as exc:
            # redis.RedisError, OSError and timeouts all mean no decision.
            raise RateLimiterUnavailableError("Rate limiter backend is unavailable") from exc
        if int(allowed):
            return True, 0
        return False, max(1, int(retry_ms) // 1000 + 1)

    async def aclose(self) -> None:
        await self._client.aclose()
