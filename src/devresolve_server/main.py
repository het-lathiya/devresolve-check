"""FastAPI transport for the shared DevResolve investigation service."""

from contextlib import asynccontextmanager
import os
from time import monotonic
from typing import Annotated, Callable

from fastapi import Body, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException
from starlette.middleware.cors import CORSMiddleware

from .api_config import ApiSettings
from .api_schemas import ErrorResponse, HealthResponse, ReadinessError, ReadinessResponse, VersionsResponse
from .catalog_api import CatalogEntry, CatalogPage, CatalogQuery, catalog_query, no_query, open_catalog
from .environment import root_environment
from .http_boundary import (
    CATALOG_ENTRY_PATH, CATALOG_PATH, INVESTIGATION_PATH, LOGGER, REQUEST_ID_HEADER, RequestGuardMiddleware,
    RequestTraceMiddleware, error_response,
)
from .index_readiness import INDEX_VERSION, IndexReadiness
from .investigation import InvestigationService
from .investigation_schemas import InvestigationInput, InvestigationResponse
from .public_catalog import Slug
from .rate_limit import RateLimiter
from .sources import TARGETS


REQUEST_EXAMPLES = {
    "rmse": {"summary": "Preserve RMSE after upgrade", "value": {
        "report": "mean_squared_error(squared=False) needs RMSE", "target": "1.8.0", "prior": "1.3.2"}},
    "missing_target": {"summary": "Ask for the imported version", "value": {"report": "OneHotEncoder(sparse=False)"}},
    "unsupported_target": {"summary": "Unsupported exact patch", "value": {
        "report": "OneHotEncoder(sparse=False)", "target": "1.3.1"}},
}
EXAMPLE_BASE = {"request_id": "example-request-id", "mode": "local", "tool_calls": 0,
                "action": None, "claims": [], "sources": [], "question": None, "reason": None, "check": None}
RESPONSE_EXAMPLES = {
    "answer": {"value": {
        **EXAMPLE_BASE, "status": "answer", "target": "1.8.0",
        "action": {"kind": "replace_function", "symbol": "mean_squared_error",
                   "new": "root_mean_squared_error", "drop": ["squared"]},
        "claims": [
            {"text": "On 1.8.0 mean_squared_error has no squared keyword and computes ordinary MSE in squared units.",
             "evidence_ids": ["sklearn-1.8.0-mean_squared_error-signature"]},
            {"text": "Use root_mean_squared_error without squared to preserve RMSE in the original units.",
             "evidence_ids": ["sklearn-1.8.0-root_mean_squared_error-signature"]},
        ],
        "sources": [
            {"id": "sklearn-1.8.0-mean_squared_error-signature", "version": "1.8.0",
             "url": "https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.mean_squared_error.html#sklearn.metrics.mean_squared_error"},
            {"id": "sklearn-1.8.0-root_mean_squared_error-signature", "version": "1.8.0",
             "url": "https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.root_mean_squared_error.html#sklearn.metrics.root_mean_squared_error"},
        ],
        "check": "For actual [0, 0] and predicted [0, 4], verify RMSE is approximately 2.828427; ordinary MSE is 8.0.",
    }},
    "ask": {"value": {
        **EXAMPLE_BASE, "status": "ask", "target": None,
        "question": "What exact scikit-learn version is imported by the failing Python interpreter?",
    }},
    "abstain": {"value": {
        **EXAMPLE_BASE, "status": "abstain", "target": "1.3.1",
        "reason": "Unsupported exact version. Supported targets are 1.3.2 and 1.8.0.",
    }},
}
INVESTIGATION_ERRORS = {
    413: {"model": ErrorResponse, "description": "Transport body too large"},
    422: {"model": ErrorResponse, "description": "Invalid JSON or request fields"},
    429: {"model": ErrorResponse, "description": "Request limit exceeded",
          "headers": {"Retry-After": {"description": "Seconds until retry", "schema": {"type": "integer"}}}},
    503: {"model": ErrorResponse, "description": "Required documentation unavailable"},
    500: {"model": ErrorResponse, "description": "Unexpected server failure"},
}
CATALOG_ERRORS = {
    422: {"model": ErrorResponse, "description": "Invalid entry id, or an invalid, unknown or repeated parameter"},
    429: INVESTIGATION_ERRORS[429],
    503: {"model": ErrorResponse, "description": "Catalog file missing or damaged"},
    500: INVESTIGATION_ERRORS[500],
}
TRACE_HEADER = {REQUEST_ID_HEADER: {"description": "Server-generated request identifier", "schema": {"type": "string"}}}


def documented_responses(responses: dict) -> dict:
    return {status: {**value, "headers": {**TRACE_HEADER, **value.get("headers", {})}}
            for status, value in responses.items()}


def create_app(settings: ApiSettings | None = None, *,
               service_factory: Callable[[ApiSettings], InvestigationService] | None = None,
               clock: Callable[[], float] = monotonic) -> FastAPI:
    # Explicit settings isolate local .env credentials. The normal Uvicorn
    # entry point loads the fixed root file once at startup.
    env = dict(os.environ) if settings is not None else root_environment()
    config = settings if settings is not None else ApiSettings.from_environment(env)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        service = (service_factory(config) if service_factory is not None else
                   InvestigationService.from_environment(config.index, budget_seconds=config.investigation_budget_seconds,
                                                         hosted_budget_seconds=config.hosted_investigation_budget_seconds,
                                                         env=env))
        application.state.service = service
        application.state.readiness = IndexReadiness(service.index, service.reviewed)
        application.state.rate_limiter = RateLimiter(config.rate_limit_requests, config.rate_limit_window_seconds,
                                                     config.rate_limit_max_clients, clock)
        application.state.catalog_rate_limiter = RateLimiter(
            config.catalog_rate_limit_requests, config.rate_limit_window_seconds, config.rate_limit_max_clients, clock)
        application.state.catalog = open_catalog(config.catalog)
        if application.state.catalog is None:
            LOGGER.warning("The public catalog is missing or damaged. Only its endpoints are unavailable.")
        yield

    # A redirect for a last slash would repeat the Host header of the request as an address.
    application = FastAPI(title="DevResolve API", version="0.6.0", lifespan=lifespan, redirect_slashes=False,
                          description="Exact-version, evidence-backed scikit-learn migration investigations.")
    application.add_middleware(RequestGuardMiddleware, client_ip_header=config.client_ip_header)
    application.add_middleware(CORSMiddleware, allow_origins=list(config.allowed_origins),
                               allow_credentials=False, allow_methods=["GET", "POST"],
                               allow_headers=["Content-Type"], expose_headers=[REQUEST_ID_HEADER, "Retry-After"])
    application.add_middleware(RequestTraceMiddleware)

    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return error_response(request.scope, "validation_error")

    @application.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        code = {400: "bad_request", 404: "not_found", 405: "method_not_allowed",
                422: "validation_error"}.get(exc.status_code, "internal_error")
        if exc.status_code == 400 and request.url.path == INVESTIGATION_PATH and request.method == "POST":
            code = "validation_error"
        headers = {"Allow": exc.headers["Allow"]} if exc.status_code == 405 and exc.headers and "Allow" in exc.headers else None
        return error_response(request.scope, code, headers=headers)

    @application.get("/healthz", response_model=HealthResponse,
                     responses=documented_responses({200: {}, 500: {"model": ErrorResponse}}))
    def health():
        """Process health, independent of index or provider availability."""
        return HealthResponse(build_id=config.build_id)

    @application.get("/readyz", response_model=ReadinessResponse,
                     responses=documented_responses({200: {}, 503: {"model": ReadinessError, "description": "Required documentation unavailable"},
                                                     500: {"model": ErrorResponse}}))
    def ready(request: Request):
        """Check the reviewed index and exact-version retrieval probes."""
        if not request.app.state.readiness.available():
            return error_response(request.scope, "index_unavailable",
                                  readiness={"build_id": config.build_id, "index_version": INDEX_VERSION})
        return ReadinessResponse(build_id=config.build_id, index_version=INDEX_VERSION, versions=list(TARGETS))

    @application.get("/v1/versions", response_model=VersionsResponse,
                     responses=documented_responses({200: {}, 500: {"model": ErrorResponse}}))
    def versions():
        return VersionsResponse(versions=list(TARGETS))

    @application.get(CATALOG_PATH, response_model=CatalogPage,
                     responses=documented_responses({**CATALOG_ERRORS, 200: {}}))
    def catalog(request: Request, query: Annotated[CatalogQuery, Depends(catalog_query)]):
        """List known changes from 1.3.2 to 1.8.0, sorted by id. A page after the last one is empty."""
        reader = request.app.state.catalog
        return reader.page(query) if reader is not None else error_response(request.scope, "catalog_unavailable")

    @application.get(CATALOG_ENTRY_PATH, response_model=CatalogEntry, dependencies=[Depends(no_query)],
                     responses=documented_responses({**CATALOG_ERRORS, 200: {}, 404: {
                         "model": ErrorResponse, "description": "No entry with this id"}}))
    def catalog_entry(request: Request, entry_id: Slug):
        """One entry with its documentation and the runs that support it."""
        reader = request.app.state.catalog
        if reader is None:
            return error_response(request.scope, "catalog_unavailable")
        return reader.entry(entry_id) or error_response(request.scope, "not_found")

    @application.post(INVESTIGATION_PATH, response_model=InvestigationResponse,
                      responses=documented_responses({**INVESTIGATION_ERRORS, 200: {
                          "description": "Answer, clarification or abstention",
                      }}))
    def investigate(request: Request,
                    payload: Annotated[InvestigationInput, Body(openapi_examples=REQUEST_EXAMPLES)]):
        """Validate the request and delegate all migration decisions to the shared service."""
        if payload.target in TARGETS and not request.app.state.readiness.available():
            return error_response(request.scope, "index_unavailable")
        run = request.app.state.service.run(payload, request_id=request.state.request_id)
        diag = run.diagnostics
        request.state.investigation_diagnostics = {
            "investigation_status": diag.status, "target": diag.target, "mode": diag.mode,
            "tool_calls": diag.tool_calls, "attempts": diag.attempts, "fallback_reason": diag.fallback_reason,
        }
        if diag.fallback_reason == "evidence_unavailable_or_conflicting":
            return error_response(request.scope, "index_unavailable")
        return run.response

    generate_openapi = application.openapi

    def openapi():
        schema = generate_openapi()
        # FastAPI's schema encoder omits None values in examples. Restore
        # required nullable response fields for the frontend's example JSON.
        content = schema["paths"][INVESTIGATION_PATH]["post"]["responses"]["200"]["content"]
        content["application/json"]["examples"] = RESPONSE_EXAMPLES
        return schema

    application.openapi = openapi
    return application


app = create_app()
