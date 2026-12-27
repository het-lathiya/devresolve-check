"""Send the finished trace of one question to LangSmith, only when somebody asks for it.

The automatic tracing of LangGraph is not used, because it would send the whole state with the thought signatures.
Here a small tree of steps is built from the finished result, cleaned, and sent in one request. It comes after the
run, so it cannot change one. A missing key, a missing package or a failure gives False and nothing else.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import logging
import os
import re
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from devresolve_server.environment import root_environment
from devresolve.catalog.schema import LOCAL_PATH

from .loop import trace_of

PROJECT = "devresolve-agent"
ADDRESS = "https://api.smith.langchain.com"
TIMEOUT = (5_000, 15_000)
PREFIXES = ("LANGSMITH_", "LANGCHAIN_")
SECRET_NAME = re.compile(r"(?i)key|token|secret|passw|credential")
LEFT_OUT = "[left out]"
# A step of the result keeps only these fields.
FIELDS = ("round", "number", "only_answer", "outcome", "reason", "calls", "tries", "tokens_in", "tokens_out",
          "tokens_thought", "seconds", "query", "version", "program", "comparison", "agree", "problems", "over_limit")
KINDS = {"model": "llm", "search_documentation": "retriever", "run_comparison": "tool", "unknown_tool": "tool",
         "check": "chain"}


def key_from_settings() -> str | None:
    """The key of the local settings, or None. Only this process reads them."""
    os.environ["DEVRESOLVE_LOAD_ENV"] = "true"
    return root_environment().get("LANGSMITH_API_KEY") or None


def secrets_of(key: str) -> list[str]:
    """The key itself and every setting of this process whose name says that it is a secret."""
    return [key, *(value for name, value in os.environ.items() if SECRET_NAME.search(name) and len(value) >= 8)]


def clean(value: Any, secrets: list[str]) -> Any:
    """A copy without signatures. A text with a local path or a secret is left out as a whole."""
    if isinstance(value, dict):
        return {name: clean(item, secrets) for name, item in value.items() if name != "thoughtSignature"}
    if isinstance(value, (list, tuple)):
        return [clean(item, secrets) for item in value]
    if isinstance(value, str) and (LOCAL_PATH.search(value) or any(secret in value for secret in secrets)):
        return LEFT_OUT
    return value


def runs_of(result: dict[str, Any], secrets: list[str]) -> list[dict[str, Any]]:
    """The question as the root and one child for each step. The same result always gives the same ids."""
    started = datetime.strptime(result["time"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    trace = uuid5(NAMESPACE_URL, trace_of(result).trace_id + result["thread"])

    def run(number: int, name: str, kind: str, begin: datetime, end: datetime, given: Any,
            found: Any) -> dict[str, Any]:
        own: UUID = trace if number == 0 else uuid5(trace, str(number))
        place = f"{begin:%Y%m%dT%H%M%S%fZ}{own}"
        root = f"{started:%Y%m%dT%H%M%S%fZ}{trace}"
        return {"id": str(own), "trace_id": str(trace), "dotted_order": place if number == 0 else f"{root}.{place}",
                **({"parent_run_id": str(trace)} if number else {}), "session_name": PROJECT, "name": name,
                "run_type": kind, "start_time": begin.isoformat(), "end_time": end.isoformat(),
                "inputs": clean(given, secrets), "outputs": clean(found, secrets)}

    children, moment = [], started
    for number, step in enumerate(result["steps"], 1):
        end = moment + timedelta(seconds=step["seconds"])
        found: dict[str, Any] = {name: step[name] for name in FIELDS if name in step}
        given: dict[str, Any] = {name: found.pop(name) for name in ("query", "version", "program") if name in found}
        if step["step"] == "search_documentation" and "passages" in step:
            found["passages"] = [{"id": name, "text": result["passages"].get(name, "")} for name in step["passages"]]
        if "comparison" in step:
            found["result"] = result["comparisons"].get(step["comparison"])
        children.append(run(number, step["step"], KINDS[step["step"]], moment, end, given, found))
        moment = end
    outputs = {name: result[name] for name in ("answer", "supported", "problems", "status", "requests", "repeats",
                                               "tool_calls", "refused", "tokens_in", "tokens_out", "seconds")}
    return [run(0, "question", "chain", started, moment, {"question": result["question"]}, outputs), *children]


@contextmanager
def without_settings() -> Iterator[None]:
    """The package reads many variables by itself: other addresses, a workspace, a sampling rate. None may count."""
    taken = {name: os.environ.pop(name) for name in list(os.environ) if name.upper().startswith(PREFIXES)}
    log = logging.getLogger("langsmith")
    # Its warnings can repeat a part of the key.
    before, log.disabled = log.disabled, True
    client_log = logging.getLogger("langsmith.client")
    client_before, client_log.disabled = client_log.disabled, True
    try:
        yield
    finally:
        os.environ.update(taken)
        log.disabled, client_log.disabled = before, client_before


def send(result: dict[str, Any], key: str | None, session: Any = None) -> bool:
    """True when LangSmith has taken the trace. `session` is a stand-in for tests."""
    if not key:
        return False
    try:
        import requests
        from langsmith import Client
        from langsmith.anonymizer import create_secret_anonymizer
        from langsmith.utils import get_env_var

        runs = runs_of(result, secrets_of(key))
        taken: list[bool] = []

        session = session or requests.Session()
        # No proxy and no login file of this computer.
        session.trust_env = False
        ask = session.request

        def watched(*given: Any, **more: Any) -> Any:
            # The package reports a failure only in its log. A redirect could carry the key to another address.
            response = ask(*given, **{**more, "allow_redirects": False})
            # 409 means that this trace is already there.
            taken.append(response.status_code < 300 or response.status_code == 409)
            return response

        session.request = watched
        with without_settings():
            get_env_var.cache_clear()
            client = Client(api_url=ADDRESS, api_key=key, session=session, timeout_ms=TIMEOUT, info={},
                            auto_batch_tracing=False, anonymizer=create_secret_anonymizer(),
                            omit_traced_runtime_info=True, tracing_mode="langsmith", tracing_sampling_rate=1.0,
                            disable_prompt_cache=True)
            client.batch_ingest_runs(create=runs)
            get_env_var.cache_clear()
        return bool(taken) and taken[-1]
    except Exception:
        # Whatever goes wrong here, the run is finished and stays as it is.
        return False
