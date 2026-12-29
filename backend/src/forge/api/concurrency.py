"""Per-process caps on requests that hold a model provider or an SSE stream.

Rate limits bound how many requests one client starts per window; these caps
bound how many run at once, whoever sent them, so slow provider calls and
long-lived streams cannot exhaust a worker. A slot is held for the whole ASGI
call, including a streamed body, and is released when the response ends,
fails, or the client disconnects.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Collection, MutableMapping
from typing import Any

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

GENERATION_PATHS = frozenset({
    "/api/v1/generate",
    "/api/v1/agent/tasks",
    "/api/v1/agent/tasks/stream",
})
STREAM_PATHS = frozenset({"/api/v1/agent/tasks/stream"})


class ConcurrencyCap:
    """A non-blocking counter: a request either gets a slot now or is refused."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.active = 0

    def try_acquire(self) -> bool:
        # No await between the check and the increment, so this is atomic
        # on the event loop.
        if self.active >= self.limit:
            return False
        self.active += 1
        return True

    def release(self) -> None:
        self.active -= 1


class ConcurrencyLimitMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        generation_cap: ConcurrencyCap,
        stream_cap: ConcurrencyCap,
        generation_paths: Collection[str] = GENERATION_PATHS,
        stream_paths: Collection[str] = STREAM_PATHS,
    ) -> None:
        self.app = app
        self.generation_cap = generation_cap
        self.stream_cap = stream_cap
        self.generation_paths = generation_paths
        self.stream_paths = stream_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") == "OPTIONS":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        caps = [
            cap
            for cap, paths in ((self.generation_cap, self.generation_paths), (self.stream_cap, self.stream_paths))
            if path in paths
        ]
        held: list[ConcurrencyCap] = []
        try:
            for cap in caps:
                if not cap.try_acquire():
                    await _busy(send)
                    return
                held.append(cap)
            await self.app(scope, receive, send)
        finally:
            for cap in held:
                cap.release()


async def _busy(send: Send) -> None:
    body = json.dumps({
        "error": {"code": "server_busy", "message": "The server is at capacity. Please try again shortly."}
    }).encode()
    await send({
        "type": "http.response.start",
        "status": 503,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            (b"retry-after", b"1"),
        ],
    })
    await send({"type": "http.response.body", "body": body})
