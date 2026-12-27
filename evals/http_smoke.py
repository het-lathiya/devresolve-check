"""Real loopback HTTP checks against Uvicorn, with isolated failure settings."""

from contextlib import contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic, sleep

from devresolve_server.http_boundary import BODY_LIMIT
from devresolve_server.retrieval import INDEX, ROOT


PATH = "/v1/investigations"
RMSE = {"report": "mean_squared_error(squared=False) needs RMSE", "target": "1.8.0", "prior": "1.3.2"}
ENCODER = {"report": "OneHotEncoder(sparse=False)", "target": "1.8.0"}
CANARY = "SYNTHETIC-HTTP-PRIVACY-CANARY-e1534"


def available_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def request(port, method, path, *, payload=None, raw=None, headers=None):
    headers = dict(headers or {})
    if payload is not None:
        raw = json.dumps(payload).encode("utf-8")
    if raw is not None:
        headers.setdefault("Content-Type", "application/json")
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, body=raw, headers=headers)
        response = connection.getresponse()
        body = response.read()
        data = json.loads(body) if response.getheader("Content-Type", "").startswith("application/json") else body.decode("utf-8")
        return response.status, dict((key.lower(), value) for key, value in response.getheaders()), data
    finally:
        connection.close()


@contextmanager
def server(*, index: Path = INDEX, settings: dict | None = None, entrypoint: str = "devresolve_server.main:app",
           private: tuple[str, ...] = (), logged: tuple[str, ...] = ()):
    port = available_port()
    # Keep real provider credentials and unrelated environment configuration
    # out of the subprocess. Only the local loopback server is exercised.
    allowed = {"SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "COMSPEC", "PATHEXT",
               "SYSTEMDRIVE", "PROCESSOR_IDENTIFIER", "NUMBER_OF_PROCESSORS",
               "LOCALAPPDATA", "APPDATA", "USERPROFILE", "HOME", "LANG"}
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    env.update({"DEVRESOLVE_LOAD_ENV": "false", "MODEL_MODE": "local", "MODEL_ENABLED": "false", "BUILD_ID": "http-smoke",
                "DEVRESOLVE_INDEX": str(index), "ALLOWED_ORIGINS": "http://localhost:5173",
                "PYTHONNOUSERSITE": "1", **(settings or {})})
    args = [sys.executable, "-m", "uvicorn", entrypoint]
    if entrypoint == "devresolve_server.main:app":
        args.extend(["--app-dir", "src"])
    args.extend(["--host", "127.0.0.1", "--port", str(port), "--no-access-log", "--no-proxy-headers",
                 "--lifespan", "on", "--timeout-graceful-shutdown", "3"])
    print("Start:", "python " + " ".join(args[1:]), flush=True)
    with TemporaryFile() as logs:
        process = subprocess.Popen(args, cwd=ROOT, env=env, stdout=logs, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
                                   start_new_session=os.name != "nt")
        try:
            deadline = monotonic() + 15
            while monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("Local server stopped during startup.")
                try:
                    if request(port, "GET", "/healthz")[0] == 200:
                        break
                except OSError:
                    sleep(.1)
            else:
                raise RuntimeError("Local server did not become healthy.")
            yield port
        finally:
            if process.poll() is None:
                try:
                    process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
                    process.wait(timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    process.kill()
                    process.wait()
                    raise RuntimeError("Local server did not shut down gracefully.") from None
            logs.seek(0)
            captured = logs.read().decode("utf-8", errors="replace")
            assert CANARY not in captured, "Synthetic canary leaked into server logs."
            assert not any(value in captured for value in private), "A visitor address leaked into server logs."
            assert all(value in captured for value in logged), "An expected log field was not observed."
            assert "Application shutdown complete" in captured, "Graceful lifespan shutdown was not observed."
            assert '"request_id":' in captured, "Structured HTTP diagnostics were not observed."
            print(f"Server stopped (process exit {process.returncode}); graceful shutdown and canary-free logs verified.", flush=True)


def verify(port, label, method, path, expected, *, payload=None, raw=None, headers=None):
    status, response_headers, data = request(port, method, path, payload=payload, raw=raw, headers=headers)
    assert status == expected, (label, status)
    request_id = response_headers["x-request-id"]
    assert len(request_id) == 32
    if isinstance(data, dict) and "request_id" in data:
        assert data["request_id"] == request_id
    assert CANARY not in json.dumps(data)
    if isinstance(data, dict):
        excerpt = {key: data[key] for key in ("status", "mode", "target", "action", "check", "question", "reason",
                                             "code", "message", "build_id", "index_version", "versions") if key in data}
        if "sources" in data:
            excerpt["sources"] = len(data["sources"])
    else:
        excerpt = {"body": data}
    selected_headers = {key: value for key, value in response_headers.items()
                        if key in {"x-request-id", "retry-after", "access-control-allow-origin",
                                   "access-control-allow-methods", "access-control-allow-headers",
                                   "access-control-expose-headers"}}
    print(json.dumps({"case": label, "http": status, "headers": selected_headers, "response": excerpt}), flush=True)
    return response_headers, data


def main():
    with server() as port:
        verify(port, "health", "GET", "/healthz", 200)
        verify(port, "ready", "GET", "/readyz", 200)
        verify(port, "versions", "GET", "/v1/versions", 200)
        verify(port, "catalog", "GET", "/v1/catalog?name=kmeans&page_size=1", 200)
        verify(port, "catalog entry", "GET", "/v1/catalog/adaboost-classifier-algorithm", 200)
        verify(port, "unknown catalog entry", "GET", "/v1/catalog/no-such-entry", 404)
        verify(port, "unknown catalog filter", "GET", "/v1/catalog?" + CANARY + "=1", 422)
        headers, data = verify(port, "RMSE migration", "POST", PATH + "?debug=" + CANARY, 200,
                               payload={**RMSE, "report": RMSE["report"] + " " + CANARY},
                               headers={"X-Request-ID": CANARY})
        assert data["mode"] == "local" and data["action"]["new"] == "root_mean_squared_error"
        verify(port, "older RMSE", "POST", PATH, 200, payload={**RMSE, "target": "1.3.2"})
        verify(port, "dense encoder", "POST", PATH, 200, payload=ENCODER)
        verify(port, "Manhattan clustering", "POST", PATH, 200,
               payload={"report": "AgglomerativeClustering(affinity='manhattan', linkage='average')", "target": "1.8.0"})
        _, ask = verify(port, "missing target", "POST", PATH, 200, payload={"report": ENCODER["report"]})
        assert ask["status"] == "ask"
        _, abstain = verify(port, "unsupported target", "POST", PATH, 200, payload={**ENCODER, "target": "1.3.1"})
        assert abstain["status"] == "abstain" and not abstain["sources"]
        verify(port, "malformed JSON", "POST", PATH, 422, raw=b"{")
        verify(port, "invalid input with canary", "POST", PATH, 422, payload={"report": [CANARY], CANARY: CANARY})
        for size, expected in ((3999, 200), (4000, 200), (4001, 422)):
            verify(port, f"report {size} characters", "POST", PATH, expected, payload={**ENCODER, "report": ENCODER["report"].ljust(size)})
        verify(port, "oversized transport", "POST", PATH, 413, raw=b"x" * (BODY_LIMIT + 1))
        preflight = {"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
                     "Access-Control-Request-Headers": "Content-Type"}
        headers, _ = verify(port, "allowed preflight", "OPTIONS", PATH, 200, headers=preflight)
        assert headers["access-control-allow-origin"] == preflight["Origin"]
        assert "content-type" in headers["access-control-allow-headers"].lower()
        headers, _ = verify(port, "denied preflight", "OPTIONS", PATH, 400,
                            headers={**preflight, "Origin": "https://unapproved.invalid"})
        assert "access-control-allow-origin" not in headers
        headers, _ = verify(port, "allowed POST", "POST", PATH, 200, payload=ENCODER,
                            headers={"Origin": preflight["Origin"]})
        assert "x-request-id" in headers["access-control-expose-headers"].lower()
        schema_status, _, schema = request(port, "GET", "/openapi.json")
        assert schema_status == 200 and PATH in schema["paths"]
        print("OpenAPI: HTTP 200, investigation contract present.", flush=True)

    with TemporaryDirectory(prefix="devresolve-http-index-") as directory:
        missing = Path(directory) / "missing.sqlite"
        with server(index=missing) as port:
            verify(port, "missing index health", "GET", "/healthz", 200)
            verify(port, "missing index readiness", "GET", "/readyz", 503)
            verify(port, "missing index investigation", "POST", PATH, 503, payload=ENCODER)
        corrupt = Path(directory) / "corrupt.sqlite"
        corrupt.write_bytes(b"not sqlite")
        with server(index=corrupt) as port:
            verify(port, "corrupt index health", "GET", "/healthz", 200)
            verify(port, "corrupt index readiness", "GET", "/readyz", 503)
            verify(port, "corrupt index investigation", "POST", PATH, 503, payload=ENCODER)
        with server(settings={"DEVRESOLVE_CATALOG": str(Path(directory) / "absent.json")}) as port:
            verify(port, "missing catalog", "GET", "/v1/catalog", 503)
            verify(port, "missing catalog readiness", "GET", "/readyz", 200)

    with server(settings={"MODEL_MODE": "hosted", "MODEL_ENABLED": "true",
                          "RATE_LIMIT_REQUESTS": "1", "RATE_LIMIT_WINDOW_SECONDS": "2"},
                entrypoint="devresolve_server.main:app") as port:
        verify(port, "provider unavailable readiness", "GET", "/readyz", 200)
        _, result = verify(port, "missing-provider fallback", "POST", PATH, 200, payload=ENCODER)
        assert result["mode"] == "fallback" and result["status"] == "answer"
        headers, _ = verify(port, "rate limited", "POST", PATH, 429, payload=ENCODER,
                            headers={"Origin": "http://localhost:5173", "X-Forwarded-For": "192.0.2.99"})
        assert "retry-after" in headers
        verify(port, "health while rate limited", "GET", "/healthz", 200)
        sleep(int(headers["retry-after"]) + .05)
        _, recovered = verify(port, "rate limit recovery", "POST", PATH, 200, payload=ENCODER)
        assert recovered["mode"] == "fallback"

    visitors = ("198.51.100.21", "198.51.100.22")
    with server(settings={"CLIENT_IP_HEADER": "CF-Connecting-IP", "RATE_LIMIT_REQUESTS": "1"}, private=visitors,
                logged=('"client_source":"header"', '"client_source":"peer"')) as port:
        for label, address, expected in (("first visitor", visitors[0], 200), ("second visitor", visitors[1], 200),
                                         ("first visitor limited", visitors[0], 429)):
            headers, data = verify(port, label, "POST", PATH, expected, payload=ENCODER,
                                   headers={"CF-Connecting-IP": address})
            assert address not in json.dumps([headers, data])
        verify(port, "connection fallback", "POST", PATH, 200, payload=ENCODER, headers={"X-Forwarded-For": visitors[0]})
        verify(port, "invalid visitor limited", "POST", PATH, 429, payload=ENCODER,
               headers={"CF-Connecting-IP": ", ".join(visitors)})

    print("All real loopback HTTP smoke checks passed.", flush=True)


if __name__ == "__main__":
    main()
