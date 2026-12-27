"""Server-only configuration for the HTTP application."""

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Mapping
from urllib.parse import urlsplit

from .public_catalog import PUBLIC_CATALOG
from .retrieval import INDEX


# The only host-supplied visitor address the limiter may use. A visitor can
# prepend entries to X-Forwarded-For, so that header is never an option.
VISITOR_HEADER = "cf-connecting-ip"


def reported_build(settings: Mapping[str, str]) -> str:
    """Prefer the commit the host built from. A typed BUILD_ID can be stale."""
    commit = settings.get("RENDER_GIT_COMMIT", "")
    return commit if re.fullmatch(r"[0-9a-f]{40}", commit) else settings.get("BUILD_ID", "local")


@dataclass(frozen=True)
class ApiSettings:
    index: Path = INDEX
    catalog: Path = PUBLIC_CATALOG
    allowed_origins: tuple[str, ...] = ("http://localhost:5173",)
    build_id: str = "local"
    rate_limit_requests: int = 30
    catalog_rate_limit_requests: int = 120
    rate_limit_window_seconds: int = 60
    rate_limit_max_clients: int = 1024
    client_ip_header: str = ""
    investigation_budget_seconds: float = 2.0
    hosted_investigation_budget_seconds: float = 12.0

    def __post_init__(self):
        for origin in self.allowed_origins:
            try:
                parsed = urlsplit(origin)
                port = parsed.port
                if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                        or parsed.username is not None or parsed.password is not None
                        or parsed.path or "?" in origin or "#" in origin
                        or "*" in origin or any(c.isspace() for c in origin)
                        or (port is not None and port <= 0)):
                    raise ValueError
            except ValueError:
                raise ValueError("ALLOWED_ORIGINS must contain explicit HTTP(S) origins.") from None
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", self.build_id):
            raise ValueError("BUILD_ID must be a short nonsecret identifier.")
        if not (1 <= self.rate_limit_requests <= 10000
                and 1 <= self.catalog_rate_limit_requests <= 10000
                and 1 <= self.rate_limit_window_seconds <= 86400
                and 1 <= self.rate_limit_max_clients <= 10000):
            raise ValueError("Invalid request-limit configuration.")
        if self.client_ip_header.lower() not in {"", VISITOR_HEADER}:
            raise ValueError("CLIENT_IP_HEADER must be empty or CF-Connecting-IP.")
        if not (0 < self.investigation_budget_seconds <= 30 and
                0 < self.hosted_investigation_budget_seconds <= 30):
            raise ValueError("Invalid investigation deadline configuration.")

    @classmethod
    def from_environment(cls, env: Mapping[str, str] | None = None):
        settings = os.environ if env is None else env
        origins = tuple(dict.fromkeys(origin.strip() for origin in
                                      settings.get("ALLOWED_ORIGINS", "http://localhost:5173").split(",")
                                      if origin.strip()))
        try:
            return cls(
                index=Path(settings.get("DEVRESOLVE_INDEX", str(INDEX))),
                catalog=Path(settings.get("DEVRESOLVE_CATALOG", str(PUBLIC_CATALOG))),
                allowed_origins=origins,
                build_id=reported_build(settings),
                rate_limit_requests=int(settings.get("RATE_LIMIT_REQUESTS", "30")),
                catalog_rate_limit_requests=int(settings.get("CATALOG_RATE_LIMIT_REQUESTS", "120")),
                rate_limit_window_seconds=int(settings.get("RATE_LIMIT_WINDOW_SECONDS", "60")),
                rate_limit_max_clients=int(settings.get("RATE_LIMIT_MAX_CLIENTS", "1024")),
                client_ip_header=settings.get("CLIENT_IP_HEADER", ""),
                investigation_budget_seconds=float(settings.get("INVESTIGATION_BUDGET_SECONDS", "2")),
                hosted_investigation_budget_seconds=float(settings.get("HOSTED_INVESTIGATION_BUDGET_SECONDS", "12")),
            )
        except ValueError:
            raise ValueError("Invalid API configuration. Check server settings.") from None
