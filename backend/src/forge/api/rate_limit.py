from __future__ import annotations

import ipaddress
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from threading import Lock
from time import monotonic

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


class SlidingWindowRateLimiter:
    """A bounded, process-local sliding-window request limiter.

    Clients with no request in the current window are forgotten, so memory
    follows recent clients rather than every address ever seen. Limits apply
    per process: several workers or instances each keep their own counts.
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

    def tracked_clients(self) -> int:
        with self._lock:
            return len(self._requests)

    def _sweep(self, cutoff: float) -> None:
        stale = [key for key, requests in self._requests.items() if not requests or requests[-1] <= cutoff]
        for key in stale:
            del self._requests[key]
