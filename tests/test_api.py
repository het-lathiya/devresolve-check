"""Offline HTTP integration tests with real application lifespan."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event, Lock
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from devresolve_server.api_config import ApiSettings
from devresolve_server.execution import BoundedExecutor
from devresolve_server.generation_provider import MockProvider
from devresolve_server.http_boundary import BODY_LIMIT, LOGGER
from devresolve_server.investigation import InvestigationService
from devresolve_server.investigation_schemas import InvestigationResponse
from devresolve_server.main import create_app
from devresolve_server.rate_limit import RateLimiter
from devresolve_server.retrieval import build_index, search
from devresolve_server.sources import TARGETS


PATH = "/v1/investigations"
ENCODER = {"report": "OneHotEncoder(sparse=False) needs dense output", "target": "1.8.0"}
RMSE = {"report": "mean_squared_error(squared=False) needs RMSE", "target": "1.8.0"}
CLUSTER = {"report": "AgglomerativeClustering(affinity='manhattan', linkage='average')", "target": "1.8.0"}
CANARY = "SYNTHETIC-T06-CANARY-91cf3"


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.index = cls.root / "index.sqlite"
        build_index(index=cls.index)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.settings = ApiSettings(index=self.index, rate_limit_requests=100, build_id="test-build")

    def client(self, *, settings=None, factory=None, clock=None):
        # Prevent developer-machine model configuration from affecting tests.
        if factory is None:
            factory = lambda config: InvestigationService(config.index, budget_seconds=config.investigation_budget_seconds)
        kwargs = {"settings": settings or self.settings, "service_factory": factory}
        if clock is not None:
            kwargs["clock"] = clock
        return TestClient(create_app(**kwargs))

    def assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        data = response.json()
        self.assertEqual(data["code"], code)
        self.assertTrue(data["message"])
        self.assertEqual(data["request_id"], response.headers["X-Request-ID"])
        self.assertRegex(data["request_id"], r"^[0-9a-f]{32}$")
        self.assertNotIn(CANARY, response.text)
        self.assertNotIn(str(self.root), response.text)
        return data

    def assert_outcome(self, response, status, mode="local"):
        self.assertEqual(response.status_code, 200, response.text)
        data = InvestigationResponse.model_validate_json(response.content)
        self.assertEqual(data.status, status)
        self.assertEqual(data.mode, mode)
        self.assertEqual(data.request_id, response.headers["X-Request-ID"])
        if status == "answer":
            self.assertTrue(data.sources)
            self.assertTrue(all(source.version == data.target for source in data.sources))
        else:
            self.assertIsNone(data.action)
            self.assertIsNone(data.check)
            self.assertEqual(data.sources, [])
        return data

    def test_health_ready_versions(self):
        with self.client() as client:
            health = client.get("/healthz")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json(), {"status": "ok", "build_id": "test-build"})
            ready = client.get("/readyz")
            self.assertEqual(ready.status_code, 200)
            self.assertEqual(ready.json()["status"], "ready")
            self.assertEqual(ready.json()["versions"], list(TARGETS))
            self.assertTrue(ready.json()["index_version"])
            versions = client.get("/v1/versions")
            self.assertEqual(versions.json(), {"versions": list(TARGETS)})
            self.assertEqual(len({r.headers["X-Request-ID"] for r in (health, ready, versions)}), 3)

    def test_missing_index_health_readiness_and_investigation(self):
        missing = self.root / "absent.sqlite"
        with self.client(settings=replace(self.settings, index=missing)) as client:
            self.assertEqual(client.get("/healthz").status_code, 200)
            error = self.assert_error(client.get("/readyz"), 503, "index_unavailable")
            self.assertEqual(error["build_id"], "test-build")
            self.assertTrue(error["index_version"])
            self.assert_error(client.post(PATH, json=ENCODER), 503, "index_unavailable")
            self.assert_outcome(client.post(PATH, json={"report": "OneHotEncoder sparse"}), "ask")
            self.assert_outcome(client.post(PATH, json={**ENCODER, "target": "1.3.1"}), "abstain")
        self.assertFalse(missing.exists())

    def test_corrupt_incompatible_and_tampered_index(self):
        corrupt = self.root / "corrupt.sqlite"
        corrupt.write_bytes(b"not sqlite")
        incompatible = self.root / "incompatible.sqlite"
        with sqlite3.connect(incompatible) as db:
            db.execute("CREATE TABLE wrong_table (x TEXT)")
        db.close()
        tampered = self.root / "tampered.sqlite"
        shutil.copyfile(self.index, tampered)
        with sqlite3.connect(tampered) as db:
            db.execute("UPDATE passages SET text = ? WHERE passage_id = ?", (CANARY, "sklearn-1.8.0-OneHotEncoder-signature"))
        db.close()
        for index in (corrupt, incompatible, tampered):
            with self.subTest(index=index.name), self.client(settings=replace(self.settings, index=index)) as client:
                self.assertEqual(client.get("/healthz").status_code, 200)
                self.assert_error(client.get("/readyz"), 503, "index_unavailable")
                self.assert_error(client.post(PATH, json=ENCODER), 503, "index_unavailable")

    def test_index_removed_after_startup(self):
        copy = self.root / "removed.sqlite"
        shutil.copyfile(self.index, copy)
        with self.client(settings=replace(self.settings, index=copy)) as client:
            self.assertEqual(client.get("/readyz").status_code, 200)
            copy.unlink()
            self.assert_error(client.get("/readyz"), 503, "index_unavailable")
            self.assert_error(client.post(PATH, json=RMSE), 503, "index_unavailable")

    def test_rmse_newer(self):
        with self.client() as client:
            result = self.assert_outcome(client.post(PATH, json=RMSE), "answer")
            self.assertEqual(result.action.new, "root_mean_squared_error")
            self.assertEqual(result.action.drop, ["squared"])
            self.assertIn("2.828427", result.check)
            self.assertIn("8.0", result.check)

    def test_rmse_older(self):
        with self.client() as client:
            result = self.assert_outcome(client.post(PATH, json={**RMSE, "target": "1.3.2"}), "answer")
            self.assertEqual(result.action.arguments, {"squared": False})

    def test_dense_encoder_and_clustering(self):
        with self.client() as client:
            encoder = self.assert_outcome(client.post(PATH, json=ENCODER), "answer")
            self.assertEqual(encoder.action.new, "sparse_output")
            self.assertIs(encoder.action.value, False)
            cluster = self.assert_outcome(client.post(PATH, json=CLUSTER), "answer")
            self.assertEqual(cluster.action.value, "manhattan")
            self.assertEqual(cluster.action.linkage, "average")

    def test_missing_target_unsupported_target_library_and_insufficient_evidence(self):
        cases = [
            ({"report": "OneHotEncoder(sparse=False)"}, "ask"),
            ({**ENCODER, "target": None}, "ask"),
            ({**ENCODER, "target": "1.3.1"}, "abstain"),
            ({"report": "pandas.read_csv", "target": "1.8.0"}, "abstain"),
            ({"report": "KMeans implementation details", "target": "1.8.0"}, "abstain"),
        ]
        with self.client() as client:
            for payload, status in cases:
                with self.subTest(status=status, payload=payload):
                    result = self.assert_outcome(client.post(PATH, json=payload), status)
                    self.assertTrue(result.question if status == "ask" else result.reason)

    def test_report_character_boundaries(self):
        with self.client() as client:
            for size in (3999, 4000, 4001):
                report = RMSE["report"].ljust(size)
                response = client.post(PATH, json={**RMSE, "report": report})
                if size <= 4000:
                    self.assert_outcome(response, "answer")
                else:
                    self.assert_error(response, 422, "validation_error")

    def test_multilingual_body_limit(self):
        report = ENCODER["report"] + "🙂" * (4000 - len(ENCODER["report"]))
        self.assertEqual(len(report), 4000)
        with self.client() as client:
            for escape in (False, True):
                body = json.dumps({**ENCODER, "report": report}, ensure_ascii=escape).encode("utf-8")
                self.assertLess(len(body), BODY_LIMIT)
                self.assert_outcome(client.post(PATH, content=body, headers={"Content-Type": "application/json"}), "answer")

    def test_invalid_payloads(self):
        invalid = [
            {"report": ""}, {"report": "   "}, {"report": None}, {"report": 3}, {},
            {"report": "text", "target": 1.8}, {"report": "text", "prior": False},
            {"report": "text", "target": ""}, {"report": "text", CANARY: CANARY},
            {"report": "text", "provider": CANARY}, {"report": "text", "tool_budget": 9},
            {"report": "\ud800"}, [], "text", 1, None,
        ]
        with self.client() as client:
            for payload in invalid:
                with self.subTest(payload=repr(payload)[:80]):
                    body = json.dumps(payload).encode("utf-8")
                    self.assert_error(client.post(PATH, content=body, headers={"Content-Type": "application/json"}),
                                      422, "validation_error")

    def test_malformed_json_and_invalid_utf8(self):
        with self.client() as client:
            for content in (b"", b'{"report": "', b'{"report":"\xff"}'):
                self.assert_error(client.post(PATH, content=content, headers={"Content-Type": "application/json"}),
                                  422, "validation_error")

    def test_transport_body_limit_with_and_without_length(self):
        large = b"x" * (BODY_LIMIT + 1)
        with self.client() as client:
            self.assert_error(client.post(PATH, content=large), 413, "body_too_large")
            self.assert_error(client.post(PATH, content=iter([large[:40000], large[40000:]])),
                              413, "body_too_large")

    def test_underreported_body_length_asgi(self):
        """A transport that supplies inconsistent length still cannot bypass counting."""
        with self.client() as client:
            scope = {
                "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                "method": "POST", "scheme": "http", "path": PATH, "raw_path": PATH.encode(),
                "root_path": "", "query_string": b"", "client": ("test-peer", 1),
                "server": ("testserver", 80), "headers": [(b"content-length", b"1")],
            }
            messages = iter([
                {"type": "http.request", "body": b"x" * 40000, "more_body": True},
                {"type": "http.request", "body": b"x" * 30000, "more_body": False},
            ])
            sent = []

            async def receive():
                return next(messages)

            async def send(message):
                sent.append(message)

            asyncio.run(client.app(scope, receive, send))
            self.assertEqual(sent[0]["status"], 413)
            self.assertEqual(json.loads(sent[1]["body"])["code"], "body_too_large")

    def test_request_ids_and_no_client_override(self):
        with self.client() as client:
            first = client.post(PATH, json=ENCODER, headers={"X-Request-ID": CANARY})
            second = client.post(PATH, json=ENCODER, headers={"X-Request-ID": CANARY})
            a = self.assert_outcome(first, "answer")
            b = self.assert_outcome(second, "answer")
            self.assertNotEqual(a.request_id, b.request_id)
            self.assertNotIn(CANARY, first.text)
            self.assertNotEqual(first.headers["X-Request-ID"], CANARY)

    def test_cors_preflight_and_exposed_headers(self):
        headers = {"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
                   "Access-Control-Request-Headers": "Content-Type"}
        with self.client() as client:
            allowed = client.options(PATH, headers=headers)
            self.assertEqual(allowed.status_code, 200)
            self.assertEqual(allowed.headers["Access-Control-Allow-Origin"], headers["Origin"])
            self.assertIn("POST", allowed.headers["Access-Control-Allow-Methods"])
            self.assertIn("content-type", allowed.headers["Access-Control-Allow-Headers"].lower())
            self.assertIn("X-Request-ID", allowed.headers)
            actual = client.post(PATH, json=ENCODER, headers={"Origin": headers["Origin"]})
            self.assert_outcome(actual, "answer")
            self.assertIn("x-request-id", actual.headers["Access-Control-Expose-Headers"].lower())
            self.assertIn("retry-after", actual.headers["Access-Control-Expose-Headers"].lower())
            self.assertNotIn("Access-Control-Allow-Credentials", actual.headers)
            denied = client.options(PATH, headers={**headers, "Origin": "http://127.0.0.1:5173"})
            self.assert_error(denied, 400, "cors_preflight_denied")
            self.assertNotIn("Access-Control-Allow-Origin", denied.headers)
            method = client.options(PATH, headers={**headers, "Access-Control-Request-Method": "DELETE"})
            self.assert_error(method, 400, "cors_preflight_denied")
            direct = client.post(PATH, json=ENCODER, headers={"Origin": "https://unapproved.invalid"})
            self.assertEqual(direct.status_code, 200)
            self.assertNotIn("Access-Control-Allow-Origin", direct.headers)

    def test_explicit_additional_origin_and_config_validation(self):
        settings = ApiSettings.from_environment({"ALLOWED_ORIGINS": "http://localhost:5173, http://127.0.0.1:5173",
                                                  "DEVRESOLVE_INDEX": str(self.index)})
        with self.client(settings=settings) as client:
            r = client.options(PATH, headers={"Origin": "http://127.0.0.1:5173", "Access-Control-Request-Method": "POST"})
            self.assertEqual(r.status_code, 200)
        for origin in ("*", "https://example.invalid/", "https://user@example.invalid", "https://example.invalid?x=1"):
            with self.assertRaises(ValueError):
                ApiSettings.from_environment({"ALLOWED_ORIGINS": origin})

    def test_rate_limit_recovery_and_spoofed_forwarded_ip(self):
        clock = Clock()
        settings = replace(self.settings, rate_limit_requests=2, rate_limit_window_seconds=10)
        with self.client(settings=settings, clock=clock) as client:
            for _ in range(2):
                self.assert_outcome(client.post(PATH, json=ENCODER), "answer")
            denied = client.post(PATH, json=ENCODER, headers={"X-Forwarded-For": "192.0.2.99",
                                                              "Origin": "http://localhost:5173"})
            self.assert_error(denied, 429, "rate_limited")
            self.assertEqual(denied.headers["Retry-After"], "10")
            self.assertEqual(denied.headers["Access-Control-Allow-Origin"], "http://localhost:5173")
            self.assertEqual(client.get("/healthz").status_code, 200)
            self.assertEqual(client.get("/readyz").status_code, 200)
            clock.now += 10
            self.assert_outcome(client.post(PATH, json=ENCODER), "answer")

    def test_host_commit_is_reported_over_a_typed_build_id(self):
        commit = "0123456789abcdef0123456789abcdef01234567"
        cases = [
            ({"RENDER_GIT_COMMIT": commit}, commit),
            ({"RENDER_GIT_COMMIT": commit, "BUILD_ID": "stale-release"}, commit),
            ({}, "local"),
        ]
        for malformed in ("", commit[:12], commit.upper(), commit + "0", commit + "\n", "g" * 40, CANARY):
            cases += [({"RENDER_GIT_COMMIT": malformed, "BUILD_ID": "typed-release"}, "typed-release"),
                      ({"RENDER_GIT_COMMIT": malformed}, "local")]
        for env, expected in cases:
            process = {"DEVRESOLVE_LOAD_ENV": "false", "DEVRESOLVE_INDEX": str(self.index), **env}
            with self.subTest(env=env), patch.dict("os.environ", process, clear=True):
                with TestClient(create_app()) as client:
                    self.assertEqual(client.get("/healthz").json(), {"status": "ok", "build_id": expected})
                    ready = client.get("/readyz")
                    self.assertEqual(ready.status_code, 200)
                    self.assertEqual(ready.json()["build_id"], expected)
                    self.assertEqual(set(ready.json()), {"status", "build_id", "index_version", "versions"})
        missing = {"DEVRESOLVE_LOAD_ENV": "false", "DEVRESOLVE_INDEX": str(self.root / "no-index.sqlite"),
                   "RENDER_GIT_COMMIT": commit, "BUILD_ID": "stale-release"}
        with patch.dict("os.environ", missing, clear=True), TestClient(create_app()) as client:
            self.assertEqual(self.assert_error(client.get("/readyz"), 503, "index_unavailable")["build_id"], commit)

    def limited(self, *, enabled=True, limit=1):
        """A client whose environment selects the visitor header, with a controlled clock."""
        clock = Clock()
        settings = ApiSettings.from_environment({
            "DEVRESOLVE_INDEX": str(self.index), "RATE_LIMIT_REQUESTS": str(limit), "RATE_LIMIT_WINDOW_SECONDS": "10",
            **({"CLIENT_IP_HEADER": "CF-Connecting-IP"} if enabled else {})})
        return self.client(settings=settings, clock=clock), clock

    def visit(self, client, *addresses, **headers):
        fields = [("CF-Connecting-IP", address) for address in addresses]
        return client.post(PATH, json=ENCODER, headers=fields + list(headers.items()))

    def test_visitors_behind_one_connection_have_separate_allowances(self):
        manager, clock = self.limited(limit=2)
        with manager as client:
            for _ in range(2):
                self.assert_outcome(self.visit(client, "192.0.2.10"), "answer")
            clock.now += 3
            denied = self.visit(client, "192.0.2.10")
            self.assert_error(denied, 429, "rate_limited")
            self.assertEqual(denied.headers["Retry-After"], "7")
            self.assert_outcome(self.visit(client, "192.0.2.11"), "answer")
            clock.now += 7
            self.assert_outcome(self.visit(client, "192.0.2.10"), "answer")

    def test_visitor_header_is_ignored_when_off_and_forwarded_for_always(self):
        for enabled in (False, True):
            manager, _ = self.limited(enabled=enabled)
            with self.subTest(enabled=enabled), manager as client:
                addresses = () if enabled else ("192.0.2.20",)
                self.assert_outcome(self.visit(client, *addresses, **{"X-Forwarded-For": "192.0.2.21"}), "answer")
                addresses = () if enabled else ("192.0.2.22",)
                self.assert_error(self.visit(client, *addresses, **{"X-Forwarded-For": "192.0.2.23"}), 429, "rate_limited")
        manager, _ = self.limited()
        with manager as client:
            self.assert_outcome(self.visit(client, "192.0.2.24", **{"X-Forwarded-For": "192.0.2.25"}), "answer")
            self.assert_error(self.visit(client, "192.0.2.24", **{"X-Forwarded-For": "192.0.2.26"}), 429, "rate_limited")

    def test_unusable_visitor_headers_share_the_connection_allowance(self):
        unusable = [(), ("192.0.2.30", "192.0.2.31"), ("192.0.2.32", "192.0.2.32"), ("192.0.2.33, 192.0.2.34",),
                    ("",), ("not-an-address",), ("192.0.2.256",), ("192.0.2.35:443",), ("[2001:db8::1]",),
                    ("2001:db8::1%eth0",), ("fe80::1%1",), ("2001:db8::/64",), ("3221225985",), ("1" * 5000,)]
        for addresses in unusable:
            manager, clock = self.limited()
            with self.subTest(addresses=str(addresses)[:60]), manager as client:
                self.assert_outcome(self.visit(client), "answer")
                self.assert_error(self.visit(client, *addresses), 429, "rate_limited")
                # A real visitor keeps a separate allowance, and the fallback recovers.
                self.assert_outcome(self.visit(client, "192.0.2.39"), "answer")
                clock.now += 10
                self.assert_outcome(self.visit(client, *addresses), "answer")

    def test_address_forms_of_one_visitor_share_an_allowance(self):
        pairs = [
            ("2001:db8:1:2::1", "2001:db8:1:2:ffff:ffff:ffff:ffff", True),
            ("2001:db8:1:2::1", "2001:DB8:1:2:0::1", True),
            ("2001:db8:1:2::1", "2001:db8:1:3::1", False),
            ("192.0.2.40", "::ffff:192.0.2.40", True),
            ("::ffff:192.0.2.40", "::ffff:c000:228", True),
            ("::ffff:192.0.2.40", "::ffff:192.0.2.41", False),
        ]
        for first, second, shared in pairs:
            manager, _ = self.limited()
            with self.subTest(first=first, second=second), manager as client:
                self.assert_outcome(self.visit(client, first), "answer")
                self.assertEqual(self.visit(client, second).status_code, 429 if shared else 200)

    def test_visitor_and_connection_keys_cannot_collide(self):
        manager, _ = self.limited()
        with manager as client:
            peer = TestClient(client.app, client=("192.0.2.50", 1234))
            self.assert_outcome(self.visit(client, "192.0.2.50"), "answer")
            self.assert_outcome(self.visit(peer), "answer")
            self.assert_error(self.visit(peer), 429, "rate_limited")
            self.assert_error(self.visit(client, "192.0.2.50"), 429, "rate_limited")

    def test_client_source_is_logged_without_the_address(self):
        private = ("198.51.100.77", "2001:db8:77:77::9", "2001:db8:77:77")
        for enabled, address, source in ((True, private[0], "header"), (True, private[1], "header"),
                                         (True, private[0] + ",x", "peer"), (False, private[0], "peer")):
            manager, _ = self.limited(enabled=enabled)
            with self.subTest(enabled=enabled, source=source), manager as client:
                with self.assertLogs(level="DEBUG") as logs:
                    responses = [self.visit(client, address), self.visit(client, address), client.get("/healthz")]
                self.assertEqual([response.status_code for response in responses], [200, 429, 200])
                lines = [json.loads(record.getMessage()) for record in logs.records if record.name == LOGGER.name]
                self.assertEqual([line.get("client_source") for line in lines], [source, source, None])
                visible = "\n".join(logs.output) + "".join(r.text + str(r.headers) for r in responses)
                for value in private:
                    self.assertNotIn(value, visible)

    def test_visitor_header_setting_accepts_one_name(self):
        for value in ("CF-Connecting-IP", "cf-connecting-ip", ""):
            ApiSettings.from_environment({"CLIENT_IP_HEADER": value})
        for value in ("X-Forwarded-For", "true", "CF-Connecting-IP,X-Real-IP", CANARY):
            process = {"DEVRESOLVE_LOAD_ENV": "false", "CLIENT_IP_HEADER": value}
            with self.subTest(value=value), patch.dict("os.environ", process, clear=True):
                with self.assertRaises(ValueError) as caught:
                    create_app()
                self.assertNotIn(value, str(caught.exception))

    def test_rate_limit_state_bound_and_concurrent_access(self):
        clock = Clock()
        limiter = RateLimiter(2, 10, 2, clock)
        with ThreadPoolExecutor(max_workers=6) as tasks:
            results = list(tasks.map(lambda _: limiter.retry_after("peer-a"), range(8)))
        self.assertEqual(results.count(None), 2)
        self.assertEqual(results.count(10), 6)
        self.assertIsNone(limiter.retry_after("peer-b"))
        self.assertEqual(limiter.retry_after("peer-c"), 10)
        self.assertEqual(len(limiter._windows), 2)
        clock.now += 10
        self.assertIsNone(limiter.retry_after("peer-c"))
        self.assertEqual(len(limiter._windows), 1)

    def test_concurrent_requests_and_index_connection_cleanup(self):
        copy = self.root / "concurrent.sqlite"
        shutil.copyfile(self.index, copy)
        before = sha256(copy.read_bytes()).hexdigest()
        payloads = [RMSE, {**RMSE, "target": "1.3.2"}, ENCODER, CLUSTER] * 3
        with self.client(settings=replace(self.settings, index=copy)) as client, ThreadPoolExecutor(max_workers=6) as tasks:
            responses = list(tasks.map(lambda payload: client.post(PATH, json=payload), payloads))
            identities = set()
            for payload, response in zip(payloads, responses):
                result = self.assert_outcome(response, "answer")
                self.assertEqual(result.target, payload["target"])
                expected = ("OneHotEncoder" if payload == ENCODER else "AgglomerativeClustering" if payload == CLUSTER
                            else "mean_squared_error")
                self.assertEqual(result.action.symbol, expected)
                self.assertTrue(all(expected in source.id or (expected == "mean_squared_error" and
                                    "root_mean_squared_error" in source.id) for source in result.sources))
                identities.add(result.request_id)
            self.assertEqual(len(identities), len(payloads))
        self.assertEqual(sha256(copy.read_bytes()).hexdigest(), before)
        # Windows refuses to remove a file if a SQLite handle still owns it.
        copy.unlink()
        self.assertFalse(copy.exists())

    def test_default_local_and_missing_provider_configuration(self):
        for env, expected in (({"MODEL_MODE": "local", "OPENAI_API_KEY": CANARY}, "local"),
                              ({"MODEL_MODE": "hosted", "MODEL_ENABLED": "true"}, "fallback"),
                              ({"MODEL_MODE": "hosted"}, "fallback")):
            with self.subTest(mode=expected), patch.dict("os.environ", env, clear=True):
                with TestClient(create_app(self.settings)) as client:
                    self.assertEqual(client.get("/readyz").status_code, 200)
                    self.assert_outcome(client.post(PATH, json=ENCODER), "answer", expected)

    def test_provider_timeout_exception_invalid_json_and_incorrect_citations(self):
        def timeout(context, seconds):
            raise TimeoutError(CANARY)

        def exception(context, seconds):
            raise RuntimeError(CANARY)

        def invented(context, seconds):
            return json.dumps({"proposal": {"kind": "answer", "target": context.target,
                                             "action": context.action.model_dump(), "evidence_ids": ["invented"]}})

        for provider in (timeout, exception, lambda context, seconds: "invalid json", invented):
            def factory(config):
                return InvestigationService(config.index, provider=MockProvider(provider))
            with self.subTest(provider=provider.__name__), self.client(factory=factory) as client:
                result = self.assert_outcome(client.post(PATH, json=ENCODER), "answer", "fallback")
                self.assertIs(result.action.value, False)

    def test_provider_failure_with_insufficient_evidence(self):
        def incomplete(report, target, index):
            result = search(report, target, index)
            result["sources"] = []
            return result

        def factory(config):
            return InvestigationService(config.index, provider=MockProvider(lambda c, t: "{}"),
                                        strategy="none", retrieve=incomplete)
        with self.client(factory=factory) as client:
            self.assert_outcome(client.post(PATH, json=ENCODER), "abstain", "fallback")

    def test_saturated_provider_slots_and_recovery(self):
        gate = Event()
        all_finished = Event()
        lock = Lock()
        active = calls = peak = 0
        executor = BoundedExecutor(2, "test-provider")

        def blocked(context, timeout):
            nonlocal active, calls, peak
            with lock:
                calls += 1
                active += 1
                peak = max(peak, active)
                all_finished.clear()
            try:
                gate.wait(4)
                return json.dumps({"proposal": {"kind": "answer", "target": context.target,
                    "action": context.action.model_dump(), "evidence_ids": [
                        "sklearn-1.8.0-OneHotEncoder-signature", "sklearn-1.8.0-OneHotEncoder-sparse_output"]}})
            finally:
                with lock:
                    active -= 1
                    if not active:
                        all_finished.set()

        def factory(config):
            return InvestigationService(config.index, provider=MockProvider(blocked),
                                        provider_executor=executor, budget_seconds=.15)
        try:
            with self.client(factory=factory) as client:
                for _ in range(8):
                    self.assert_outcome(client.post(PATH, json=ENCODER), "answer", "fallback")
                self.assertEqual((calls, active, peak), (2, 2, 2))
                self.assertEqual(client.get("/readyz").status_code, 200)
                gate.set()
                self.assertTrue(all_finished.wait(2))
                self.assert_outcome(client.post(PATH, json=ENCODER), "answer", "hosted")
                self.assertEqual(calls, 3)
        finally:
            gate.set()

    def test_privacy_canary_and_provider_context(self):
        contexts = []
        before = {p.name: sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir() if p.is_file()}

        def provider(context, timeout):
            contexts.append(repr(context))
            raise RuntimeError(CANARY)

        def factory(config):
            return InvestigationService(config.index, provider=MockProvider(provider))
        with self.client(factory=factory) as client, self.assertLogs(LOGGER.name, level="INFO") as logs:
            result = client.post(PATH + "?debug=" + CANARY, json={**ENCODER, "report": ENCODER["report"] + " " + CANARY},
                                 headers={"Authorization": CANARY, "X-Request-ID": CANARY})
            self.assert_outcome(result, "answer", "fallback")
            bad = client.post(PATH, json={"report": [CANARY], CANARY: CANARY})
            self.assert_error(bad, 422, "validation_error")
            self.assert_error(client.get("/" + CANARY), 404, "not_found")
        self.assertEqual(len(contexts), 2)
        self.assertNotIn(CANARY, "\n".join(contexts))
        self.assertNotIn(CANARY, "\n".join(logs.output))
        self.assertNotIn(CANARY, result.text)
        self.assertEqual({p.name: sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir() if p.is_file()}, before)

    def test_unexpected_failure_is_sanitized_500(self):
        class BrokenService(InvestigationService):
            def run(self, request, *, request_id=None):
                raise RuntimeError(CANARY)
        with self.client(factory=lambda config: BrokenService(config.index)) as client, self.assertLogs(LOGGER.name, level="INFO") as logs:
            self.assert_error(client.post(PATH, json=ENCODER), 500, "internal_error")
            self.assert_error(client.get(PATH), 405, "method_not_allowed")
        self.assertNotIn(CANARY, "\n".join(logs.output))

    def test_query_parameters_cannot_override_configuration(self):
        with self.client() as client:
            result = self.assert_outcome(client.post(PATH + "?model_mode=hosted&tool_budget=99&provider=external",
                                                     json=ENCODER), "answer")
            self.assertEqual(result.tool_calls, 0)

    def test_openapi_contract(self):
        with self.client() as client:
            response = client.get("/openapi.json")
            self.assertEqual(response.status_code, 200)
            schema = response.json()
            models = schema["components"]["schemas"]
            endpoint = schema["paths"][PATH]["post"]
            self.assertEqual(set(models["InvestigationInput"]["required"]), {"report"})
            self.assertEqual(models["InvestigationInput"]["properties"]["report"]["maxLength"], 4000)
            self.assertFalse(models["InvestigationInput"]["additionalProperties"])
            self.assertEqual(set(models["InvestigationResponse"]["properties"]),
                             set(InvestigationResponse.model_fields))
            action = models["InvestigationResponse"]["properties"]["action"]
            self.assertIn('"propertyName": "kind"', json.dumps(action))
            self.assertEqual(set(models["InvestigationResponse"]["properties"]["mode"]["enum"]),
                             {"local", "hosted", "fallback"})
            for status in ("413", "422", "429", "503", "500"):
                self.assertIn("ErrorResponse", json.dumps(endpoint["responses"][status]))
                self.assertIn("X-Request-ID", endpoint["responses"][status]["headers"])
            self.assertIn("Retry-After", endpoint["responses"]["429"]["headers"])
            examples = endpoint["responses"]["200"]["content"]["application/json"]["examples"]
            for example in examples.values():
                InvestigationResponse.model_validate(example["value"])


if __name__ == "__main__":
    unittest.main()
