"""ASGI request tracing, bounded body reading and sanitized HTTP errors."""

from ipaddress import IPv6Address, ip_address, ip_network
import json
import logging
from time import perf_counter
from uuid import uuid4

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .api_schemas import ErrorCode, ErrorResponse, ReadinessError


LOGGER = logging.getLogger("uvicorn.error.devresolve")
BODY_LIMIT = 65536
REQUEST_ID_HEADER = "X-Request-ID"
INVESTIGATION_PATH = "/v1/investigations"
CATALOG_PATH = "/v1/catalog"
CATALOG_ENTRY_PATH = CATALOG_PATH + "/{entry_id}"
KNOWN_PATHS = {"/healthz", "/readyz", "/v1/versions", INVESTIGATION_PATH, CATALOG_PATH, CATALOG_ENTRY_PATH,
               "/docs", "/redoc", "/openapi.json"}
ERRORS = {
    "validation_error": (422, "Provide a valid JSON investigation with a nonempty report of at most 4000 characters."),
    "body_too_large": (413, "Request body exceeds 65536 bytes."),
    "rate_limited": (429, "Too many investigation requests. Retry after the indicated interval."),
    "index_unavailable": (503, "Required documentation is unavailable. Retry when the service is ready."),
    "catalog_unavailable": (503, "The change catalog is unavailable. Other endpoints are not affected."),
    "internal_error": (500, "An unexpected server error occurred."),
    "cors_preflight_denied": (400, "The requested CORS preflight is not allowed."),
    "bad_request": (400, "The request could not be processed."),
    "not_found": (404, "The requested endpoint does not exist."),
    "method_not_allowed": (405, "This method is not allowed for the endpoint."),
}
# The same codes with the words that help a caller of the catalog.
CATALOG_MESSAGES = {
    "validation_error": "Use a valid entry id, or each of name, family, status, page and page_size at most once.",
    "rate_limited": "Too many catalog requests. Retry after the indicated interval.",
    "not_found": "The catalog has no entry with this id.",
}


def in_catalog(path: str) -> bool:
    return path == CATALOG_PATH or path.startswith(CATALOG_PATH + "/")


def error_response(scope: Scope, code: ErrorCode, *, headers: dict[str, str] | None = None,
                   readiness: dict[str, str] | None = None) -> JSONResponse:
    status, message = ERRORS[code]
    if in_catalog(scope["path"]):
        message = CATALOG_MESSAGES.get(code, message)
    fields = {"request_id": scope["state"]["request_id"], "code": code, "message": message}
    body = ReadinessError(**fields, **readiness) if readiness is not None else ErrorResponse(**fields)
    return JSONResponse(body.model_dump(), status_code=status, headers=headers)


def visitor_address(scope: Scope, header: str) -> str | None:
    """Return the limiter form of one valid host-supplied address, otherwise None."""
    values = Headers(scope=scope).getlist(header)
    if len(values) != 1 or len(values[0]) > 45:  # The longest textual IPv6 address.
        return None
    try:
        address = ip_address(values[0])
    except ValueError:
        return None
    if isinstance(address, IPv6Address):
        if address.scope_id is not None:
            return None
        if address.ipv4_mapped is not None:
            return str(address.ipv4_mapped)
        # One visitor can hold a whole /64 and rotate through its addresses.
        return str(ip_network((address, 64), strict=False))
    return str(address)


def limiter_client(scope: Scope, header: str) -> tuple[str, str]:
    """Return the private limiter key and the safe name of where it came from."""
    visitor = visitor_address(scope, header) if header else None
    if visitor is not None:
        return f"visitor:{visitor}", "header"
    peer = scope.get("client")
    return f"peer:{peer[0] if peer else 'unknown'}", "peer"


class RequestTraceMiddleware:
    """Assign a server ID even to preflights, validation and transport errors."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        state = scope.setdefault("state", {})
        request_id = uuid4().hex
        state["request_id"] = request_id
        start = perf_counter()
        status = 500
        preflight_error = None
        is_preflight = scope["method"] == "OPTIONS" and "access-control-request-method" in Headers(scope=scope)

        async def traced_send(message: Message):
            nonlocal status, preflight_error
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers[REQUEST_ID_HEADER] = request_id
                if is_preflight and status == 400:
                    preflight_error = error_response(scope, "cors_preflight_denied").body
                    headers["content-type"] = "application/json"
                    headers["content-length"] = str(len(preflight_error))
            elif message["type"] == "http.response.body" and preflight_error is not None:
                message = {"type": "http.response.body", "body": preflight_error}
            await send(message)

        try:
            await self.app(scope, receive, traced_send)
        finally:
            route = getattr(scope.get("route"), "path", None)
            if route not in KNOWN_PATHS:
                # A limited request never reaches a route. Its id stays out of the log.
                route = (scope["path"] if scope["path"] in KNOWN_PATHS else
                         CATALOG_ENTRY_PATH if in_catalog(scope["path"]) else "unmatched")
            LOGGER.info("%s", json.dumps({
                "request_id": request_id, "route": route, "http_status": status,
                "duration_ms": round((perf_counter() - start) * 1000, 3),
                **({"client_source": state["client_source"]} if "client_source" in state else {}),
                **state.get("investigation_diagnostics", {}),
            }, separators=(",", ":")))


class RequestGuardMiddleware:
    """Limit investigation and catalog traffic before any work and sanitize failures."""

    def __init__(self, app: ASGIApp, client_ip_header: str = ""):
        self.app = app
        self.client_ip_header = client_ip_header

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def guarded_send(message: Message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            investigation = scope["method"] == "POST" and scope["path"] == INVESTIGATION_PATH
            if investigation or scope["method"] == "GET" and in_catalog(scope["path"]):
                key, scope["state"]["client_source"] = limiter_client(scope, self.client_ip_header)
                # Two limiters, so that browsing the catalog never uses up the investigations of a visitor.
                state = scope["app"].state
                retry = (state.rate_limiter if investigation else state.catalog_rate_limiter).retry_after(key)
                if retry is not None:
                    await error_response(scope, "rate_limited", headers={"Retry-After": str(retry)})(scope, receive, guarded_send)
                    return
            if investigation:
                body = await self._read_body(scope, receive, guarded_send)
                if body is None:
                    return
                original_receive = receive

                async def replay():
                    nonlocal body
                    if body is not None:
                        message = {"type": "http.request", "body": body, "more_body": False}
                        body = None
                        return message
                    return await original_receive()

                receive = replay
            await self.app(scope, receive, guarded_send)
        except Exception:
            if started:
                # The API emits finite JSON responses. A transport failure after
                # headers have been sent cannot be replaced by another response.
                raise RuntimeError("Response delivery failed.") from None
            await error_response(scope, "internal_error")(scope, receive, guarded_send)

    @staticmethod
    async def _read_body(scope: Scope, receive: Receive, send: Send) -> bytes | None:
        length = Headers(scope=scope).get("content-length")
        if length is not None:
            try:
                declared = int(length)
            except ValueError:
                await error_response(scope, "validation_error")(scope, receive, send)
                return None
            if declared < 0:
                await error_response(scope, "validation_error")(scope, receive, send)
                return None
            if declared > BODY_LIMIT:
                await error_response(scope, "body_too_large")(scope, receive, send)
                return None
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return None
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > BODY_LIMIT:
                await error_response(scope, "body_too_large")(scope, receive, send)
                return None
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        try:
            body.decode("utf-8")
        except UnicodeDecodeError:
            await error_response(scope, "validation_error")(scope, receive, send)
            return None
        return bytes(body)
