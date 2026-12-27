"""Bound raw request bytes before JSON parsing and sanitize unexpected failures."""
import asyncio
import logging

from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)


class HTTPProtectionMiddleware:
    def __init__(self, app, *, max_body_bytes, body_timeout_seconds):
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.body_timeout_seconds = body_timeout_seconds

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = False
        async def protected_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "no-store"
                headers["X-Content-Type-Options"] = "nosniff"
            await send(message)

        async def reject(status, detail):
            await JSONResponse({"detail": detail}, status_code=status)(
                scope, receive, protected_send
            )

        try:
            if scope["method"] in {"POST", "PUT", "PATCH", "DELETE"}:
                lengths = [v for k, v in scope["headers"]
                           if k.lower() == b"content-length"]
                if len(lengths) > 1 or (lengths and not lengths[0].isdigit()):
                    await reject(400, "Invalid request framing.")
                    return
                # Avoid converting absurdly long integer strings.
                if lengths and len(lengths[0].lstrip(b"0")) > 12:
                    await reject(413, "Request body too large.")
                    return
                declared = int(lengths[0].lstrip(b"0") or b"0") if lengths else None
                if declared is not None and declared > self.max_body_bytes:
                    await reject(413, "Request body too large.")
                    return
                body = bytearray()
                try:
                    async with asyncio.timeout(self.body_timeout_seconds):
                        while True:
                            part = await receive()
                            if part["type"] == "http.disconnect":
                                return
                            chunk = part.get("body", b"")
                            if len(body) + len(chunk) > self.max_body_bytes:
                                await reject(413, "Request body too large.")
                                return
                            body.extend(chunk)
                            if not part.get("more_body", False):
                                break
                except TimeoutError:
                    await reject(408, "Request body timeout.")
                    return
                if declared is not None and declared != len(body):
                    await reject(400, "Invalid request framing.")
                    return
                # Replay bounded body exactly once; then relay disconnect.
                replayed = False
                async def bounded_receive():
                    nonlocal replayed
                    if not replayed:
                        replayed = True
                        return {"type": "http.request", "body": bytes(body),
                                "more_body": False}
                    return await receive()
                await self.app(scope, bounded_receive, protected_send)
            else:
                await self.app(scope, receive, protected_send)
        except Exception:
            if started:
                raise
            logger.error("Unhandled HTTP application failure")
            await reject(500, "Internal server error.")
