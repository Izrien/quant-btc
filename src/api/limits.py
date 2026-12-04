"""A cap on the request body (ADR-014).

Starlette and uvicorn read a body of any size. :class:`BodySizeLimit` reads
the whole body itself, counting bytes as they arrive, and answers 413 as soon
as the count passes the cap, whether or not the client declared a
``Content-Length``. The body is counted here rather than inside FastAPI
because FastAPI turns any error raised while it reads a body into a 400.

The cap is 1 MiB. The longest request the contract admits, 8,785 closes, is
1,010,324 bytes even pretty-printed with ``indent=4``, ``+00:00`` offsets and
17-digit closes, and 562,271 bytes compact.
"""

from __future__ import annotations

from starlette import status
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_BODY_BYTES: int = 1 << 20
"""1 MiB: the largest body ``/forecast`` reads."""


class BodySizeLimit:
    """Pure ASGI middleware: 413 for an HTTP body over ``max_bytes``.

    Attributes:
        app: The wrapped application.
        max_bytes: The cap, in bytes.
    """

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_BODY_BYTES) -> None:
        """Wrap ``app``.

        Args:
            app: The ASGI application to protect.
            max_bytes: The cap, in bytes.
        """
        self.app = app
        self.max_bytes = max_bytes

    async def _too_large(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse(
            {"detail": f"request body exceeds {self.max_bytes} bytes"},
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
        )
        await response(scope, receive, send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Buffer an HTTP request's body up to the cap, then hand it on.

        Args:
            scope: The ASGI connection scope.
            receive: The ASGI receive channel.
            send: The ASGI send channel.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length")
        if (
            declared is not None
            and declared.isdigit()
            and int(declared) > self.max_bytes
        ):
            await self._too_large(scope, receive, send)
            return

        chunks: list[bytes] = []
        size = 0
        more = True
        while more:
            message = await receive()
            if message["type"] != "http.request":  # the client went away
                return
            chunk: bytes = message.get("body", b"")
            size += len(chunk)
            if size > self.max_bytes:
                await self._too_large(scope, receive, send)
                return
            chunks.append(chunk)
            more = bool(message.get("more_body", False))

        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {
                    "type": "http.request",
                    "body": b"".join(chunks),
                    "more_body": False,
                }
            return await receive()

        await self.app(scope, replay, send)
