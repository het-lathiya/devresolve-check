"""Bounded HTTP acquisition for explicit offline collection commands."""

import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Redirect rejected; acquisition requires the approved canonical URL.")


def fetch(url: str, allowed: set[str], limit: int = 2_000_000) -> tuple[bytes, dict[str, str]]:
    if url not in allowed:
        raise ValueError("URL is outside the acquisition allowlist.")
    request = Request(url, headers={"User-Agent": "DevResolve-offline-audit/1.0", "Accept": "*/*"})
    for attempt in range(2):
        try:
            with build_opener(NoRedirect()).open(request, timeout=25) as response:
                payload = response.read(limit + 1)
                if len(payload) > limit:
                    raise ValueError("Acquisition response exceeded size limit.")
                return payload, {key.lower(): value for key, value in response.headers.items()}
        except HTTPError as exc:
            if attempt or exc.code not in {502, 503, 504}:
                remaining = exc.headers.get("X-RateLimit-Remaining", "unknown")
                raise ValueError(f"HTTP {exc.code}; rate-limit remaining {remaining}.") from exc
        except (URLError, TimeoutError) as exc:
            if attempt:
                raise ValueError("Acquisition connection failed or timed out.") from exc
        time.sleep(1)
    raise RuntimeError("Acquisition retry exhausted.")
