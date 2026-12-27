"""Public HTTP-specific schemas alongside the reusable investigation contract."""

from typing import Literal

from .investigation_schemas import StrictModel


class HealthResponse(StrictModel):
    status: Literal["ok"] = "ok"
    build_id: str


class ReadinessResponse(StrictModel):
    status: Literal["ready"] = "ready"
    build_id: str
    index_version: str
    versions: list[str]


class VersionsResponse(StrictModel):
    versions: list[str]


ErrorCode = Literal["validation_error", "body_too_large", "rate_limited", "index_unavailable", "catalog_unavailable",
                    "internal_error", "cors_preflight_denied", "bad_request", "not_found", "method_not_allowed"]


class ErrorResponse(StrictModel):
    request_id: str
    code: ErrorCode
    message: str


class ReadinessError(ErrorResponse):
    build_id: str
    index_version: str
