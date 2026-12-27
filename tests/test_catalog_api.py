"""The read-only catalog endpoints: every status code, hostile input and separation from the other endpoints."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from urllib.parse import quote

from fastapi.testclient import TestClient

from devresolve_server.api_config import ApiSettings
from devresolve_server.catalog_api import CatalogEntry, CatalogPage
from devresolve_server.http_boundary import LOGGER
from devresolve_server.investigation import InvestigationService
from devresolve_server.main import create_app
from devresolve_server.public_catalog import PUBLIC_CATALOG, ROOT, read_public_catalog
from devresolve_server.retrieval import build_index


PATH = "/v1/catalog"
REPORT = {"report": "OneHotEncoder(sparse=False) needs dense output", "target": "1.8.0"}
CANARY = "SYNTHETIC-CATALOG-CANARY-51d0"
ORIGIN = "http://localhost:5173"


class CatalogApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.index = cls.root / "index.sqlite"
        build_index(index=cls.index)
        cls.catalog = read_public_catalog()
        cls.raw = {entry["id"]: entry for entry in json.loads(PUBLIC_CATALOG.read_bytes())["entries"]}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def client(self, *, clock=None, **settings):
        config = replace(ApiSettings(index=self.index, rate_limit_requests=100, catalog_rate_limit_requests=1000), **settings)
        return TestClient(create_app(config, service_factory=lambda c: InvestigationService(c.index),
                                     **({"clock": clock} if clock else {})))

    def assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        data = response.json()
        self.assertEqual(set(data), {"request_id", "code", "message"})
        self.assertEqual(data["code"], code)
        self.assertEqual(data["request_id"], response.headers["X-Request-ID"])
        self.assertNotIn(CANARY, response.text)
        self.assertNotIn(str(self.root), response.text)
        return data

    def page(self, client, **params):
        response = client.get(PATH, params=params)
        self.assertEqual(response.status_code, 200, response.text)
        CatalogPage.model_validate_json(response.content)
        return response.json()

    def test_pages_cover_every_entry_once_in_a_stable_order(self):
        with self.client() as client:
            first = self.page(client)
            self.assertEqual((first["prior"], first["target"], first["catalog_digest"]),
                             ("1.3.2", "1.8.0", self.catalog.catalog_digest))
            self.assertEqual((first["total"], first["page"], first["page_size"], len(first["entries"])),
                             (len(self.raw), 1, 50, 50))
            for size in (7, 50):
                seen = []
                for number in range(1, len(self.raw) // size + 2):
                    seen += self.page(client, page=number, page_size=size)["entries"]
                self.assertEqual([entry["id"] for entry in seen], sorted(self.raw))
                self.assertTrue(all(entry == self.raw[entry["id"]] for entry in seen))
            for number in (len(self.raw), 10000):
                after = self.page(client, page=number)
                self.assertEqual((after["total"], after["entries"]), (len(self.raw), []))

    def test_filters(self):
        ids = lambda data: {entry["id"] for entry in data["entries"]}
        with self.client() as client:
            for name in ("n_init", "N_INIT", "KMeans", "sklearn.cluster.kmeans", "adaboost-classifier-algorithm", "."):
                expected = {key for key, entry in self.raw.items() if any(
                    name.lower() in text.lower() for text in
                    (key, entry["symbol"], *entry["aliases"], entry["parameter"] or ""))}
                data = self.page(client, name=name)
                self.assertEqual(data["total"], len(expected), name)
                self.assertTrue(expected and ids(data) <= expected)
            alias = next(entry for entry in self.raw.values() if entry["aliases"])
            self.assertIn(alias["id"], ids(self.page(client, name=alias["aliases"][0])))
            family = self.page(client, family="kmeans-n-init")
            self.assertEqual(ids(family), {key for key, entry in self.raw.items() if entry["family"] == "kmeans-n-init"})
            self.assertEqual(self.page(client, family="kmeans-n")["total"], 0)
            self.assertEqual(self.page(client, name="no_such_name")["total"], 0)
            counts = self.catalog.counts
            self.assertEqual(self.page(client, status="verified")["total"], counts.verified)
            other = self.page(client, status="documented_only")
            self.assertEqual(other["total"], counts.documented_only)
            self.assertEqual({entry["status"] for entry in other["entries"]}, {"documented only"})
            both = self.page(client, name="kmeans", family="kmeans-n-init", status="verified", page_size=1)
            self.assertEqual(len(both["entries"]), 1)
            self.assertLessEqual(both["total"], family["total"])

    def test_one_entry_brings_its_runs(self):
        with self.client() as client:
            for key in (next(k for k, e in self.raw.items() if e["run_ids"]),
                        next(k for k, e in self.raw.items() if not e["run_ids"])):
                response = client.get(f"{PATH}/{key}")
                self.assertEqual(response.status_code, 200)
                CatalogEntry.model_validate_json(response.content)
                data = response.json()
                self.assertEqual(data["entry"], self.raw[key])
                self.assertEqual(list(data["runs"]), self.raw[key]["run_ids"])
                for run, summary in data["runs"].items():
                    self.assertEqual(summary, self.catalog.runs[run].model_dump())
            for key in self.raw:
                self.assertEqual(client.get(f"{PATH}/{key}").status_code, 200, key)

    def test_no_answer_holds_private_text(self):
        private = {
            "drive": r"(?<![A-Za-z])[A-Za-z]:[\\/]", "home": r"(?i)/(?:home|users|root|tmp|mnt)/|appdata|~/",
            "address": r"[\w.+-]@[\w-]+\.\w", "file": r"(?i)file:/", "backslash": r"\\",
            "private folder": r"(?i)(?:data|evals)[\\/](?:private|raw|generated)|\.local\b|\.venv|\.env\b|site-packages",
            "repository": r"(?i)\b(?:backend|evals|frontend|tools|docs)[\\/]", "error": r"Traceback|File \"",
            "account": r"(?i)github\.com|localhost|127\.0\.0\.1"}
        def texts(value):
            if isinstance(value, dict):
                return [text for item in value.items() for part in item for text in texts(part)]
            if isinstance(value, list):
                return [text for part in value for text in texts(part)]
            return [value] if isinstance(value, str) else []
        with self.client() as client:
            answers = [client.get(f"{PATH}/{key}").json() for key in self.raw]
            answers += [self.page(client, page=number) for number in range(1, len(self.raw) // 50 + 2)]
        found = [text for answer in answers for text in texts(answer)]
        self.assertGreater(len(found), 10 * len(self.raw))
        for name, pattern in private.items():
            # Only the name of the pattern is shown, not the text.
            self.assertFalse(any(re.search(pattern, text) for text in found), name)
        self.assertTrue(all(text.isprintable() for text in found))
        self.assertEqual({key for answer in answers for key in answer},
                         {"prior", "target", "catalog_digest", "entry", "runs", "total", "page", "page_size", "entries"})

    def test_unknown_and_hostile_ids(self):
        with self.client() as client:
            message = self.assert_error(client.get(PATH + "/no-such-entry"), 404, "not_found")["message"]
            self.assertIn("no entry", message)
            for key in ("..", "../../data/corpus.json", "..\\..\\.env", "/etc/passwd", "a/b", "%2e%2e%2f", "a\x00b", "a b", "KMeans",
                        "a--b", "-a", "a\n", "é", "ａ", "x" * 121, "x" * 5000, CANARY, "a;b", "'or'1'='1", "{entry_id}"):
                with self.subTest(key=key[:30]):
                    response = client.get(f"{PATH}/{quote(key, safe='')}")
                    self.assertIn(response.status_code, (404, 422))
                    self.assert_error(response, response.status_code,
                                      {404: "not_found", 422: "validation_error"}[response.status_code])
            self.assert_error(client.get(PATH + "/x-1", params={"status": "verified"}), 422, "validation_error")

    def test_invalid_queries(self):
        invalid = [
            "name=", "name=" + "a" * 161, "name=" + "a" * 20000, "name=%C3%A9", "name=%F0%9F%99%82", "name=%FF", "name=%00", "name=a%0Ab",
            "name=a%20b", "name=..%2F..%2Fetc", "family=KMeans", "family=", "family=" + "a" * 121, "family=a_b",
            "status=documented%20only", "status=Verified", "status=", "status=untriaged",
            "page=0", "page=-1", "page=10001", "page=1.0", "page=%2B1", "page=%201", "page=1_0", "page=x", "page=", "page=1e2",
            "page=" + "9" * 5000, "page=%D9%A1", "page_size=0", "page_size=51", "page_size=true",
            "page=1&page=2", "name=a&name=a", "status=verified&status=documented_only",
            "names=kmeans", "Name=kmeans", "limit=5", "name[]=a", CANARY + "=" + CANARY, "page=1&" + CANARY]
        with self.client() as client:
            for query in invalid:
                with self.subTest(query=query[:40]):
                    data = self.assert_error(client.get(f"{PATH}?{query}"), 422, "validation_error")
                    self.assertIn("page_size", data["message"])
            for query in ("name=" + "a" * 160, "page=10000", "page_size=50", "page_size=1", "page=01", ""):
                self.assertEqual(client.get(f"{PATH}?{query}").status_code, 200, query[:40])

    def test_no_address_comes_from_the_host_header(self):
        with self.client() as client:
            for path in (PATH + "/", "/healthz/", "/readyz/"):
                response = client.get(path, headers={"Host": "evil.invalid"}, follow_redirects=False)
                self.assertEqual(response.status_code, 404, path)
                self.assertNotIn("location", response.headers)

    def test_host_and_accept_do_not_change_the_answer(self):
        path = f"{PATH}/{next(iter(self.raw))}"
        with self.client() as client:
            expected = client.get(path).json()
            for headers in ({"Host": "evil.invalid"}, {"Host": "a b/<x>"}, {"X-Forwarded-Host": "evil.invalid"},
                            {"Accept": "text/html"}, {"Accept": "application/xml"}, {"Accept": "*/*;q=0"},
                            {"Accept-Language": "xx"}, {"Range": "bytes=0-1"}, {"X-HTTP-Method-Override": "DELETE"}):
                with self.subTest(headers=headers):
                    response = client.get(path, headers=headers)
                    self.assertEqual((response.status_code, response.json()), (200, expected))
                    self.assertEqual(response.headers["Content-Type"], "application/json")
                    self.assertNotIn("evil.invalid", str(response.headers))
                    failed = client.get(PATH + "/no-such-entry", headers=headers)
                    self.assert_error(failed, 404, "not_found")
                    self.assertNotIn("evil.invalid", failed.text)

    def test_another_spelling_of_the_path_does_not_avoid_the_limit(self):
        with self.client(catalog_rate_limit_requests=1) as client:
            self.assertEqual(client.get("/v1%2Fcatalog").status_code, 200)
            for path in (PATH, "/v1%2Fcatalog", "/%761/catalog", PATH + "%2Fkmeans-n-init", PATH + "/", PATH + "/a%2Fb"):
                self.assert_error(client.get(path), 429, "rate_limited")
            for path in ("/V1/CATALOG", "/v1/catalogs", "//v1/catalog"):
                self.assertEqual(client.get(path).status_code, 404, path)

    def test_only_get_is_allowed(self):
        with self.client() as client:
            for path in (PATH, PATH + "/kmeans-n-init"):
                for method in ("POST", "PUT", "PATCH", "DELETE", "HEAD"):
                    response = client.request(method, path)
                    self.assertEqual(response.status_code, 405)
                    self.assertEqual(response.headers["Allow"], "GET")
                    if method != "HEAD":
                        self.assert_error(response, 405, "method_not_allowed")

    def test_unusual_methods_are_refused(self):
        with self.client() as client:
            for path in (PATH, f"{PATH}/{next(iter(self.raw))}"):
                for method in ("OPTIONS", "TRACE", "UNKNOWN"):
                    self.assert_error(client.request(method, path), 405, "method_not_allowed")

    def test_cors_is_like_the_other_endpoints(self):
        with self.client() as client:
            allowed = client.get(PATH, headers={"Origin": ORIGIN})
            self.assertEqual(allowed.headers["Access-Control-Allow-Origin"], ORIGIN)
            self.assertIn("retry-after", allowed.headers["Access-Control-Expose-Headers"].lower())
            self.assertNotIn("Access-Control-Allow-Credentials", allowed.headers)
            other = client.get(PATH, headers={"Origin": "https://unapproved.invalid"})
            self.assertNotIn("Access-Control-Allow-Origin", other.headers)
            preflight = {"Origin": ORIGIN, "Access-Control-Request-Method": "GET"}
            self.assertEqual(client.options(PATH, headers=preflight).status_code, 200)
            self.assert_error(client.options(PATH, headers={**preflight, "Access-Control-Request-Method": "DELETE"}),
                              400, "cors_preflight_denied")

    def test_the_catalog_has_its_own_allowance(self):
        now = [100.0]
        with self.client(clock=lambda: now[0], catalog_rate_limit_requests=2, rate_limit_requests=1,
                         rate_limit_window_seconds=10, client_ip_header="CF-Connecting-IP") as client:
            visitor = {"CF-Connecting-IP": "192.0.2.60"}
            # Invalid and unknown requests count as well.
            self.assertEqual(client.get(PATH + "?page=0", headers=visitor).status_code, 422)
            self.assertEqual(client.get(PATH + "/no-such-entry", headers=visitor).status_code, 404)
            for path in (PATH, PATH + "/kmeans-n-init"):
                denied = client.get(path, headers={**visitor, "Origin": ORIGIN})
                self.assertIn("catalog", self.assert_error(denied, 429, "rate_limited")["message"])
                self.assertEqual((denied.headers["Retry-After"], denied.headers["Access-Control-Allow-Origin"]), ("10", ORIGIN))
            self.assertEqual(client.post("/v1/investigations", json=REPORT, headers=visitor).status_code, 200)
            self.assertEqual(client.post("/v1/investigations", json=REPORT, headers=visitor).status_code, 429)
            self.assertEqual(client.get(PATH, headers={"CF-Connecting-IP": "192.0.2.61"}).status_code, 200)
            self.assertEqual(client.get("/v1/versions", headers=visitor).status_code, 200)
            now[0] += 10
            self.assertEqual(client.get(PATH, headers=visitor).status_code, 200)

    def test_allowance_setting(self):
        self.assertEqual(ApiSettings.from_environment({}).catalog_rate_limit_requests, 120)
        self.assertEqual(ApiSettings.from_environment({"CATALOG_RATE_LIMIT_REQUESTS": "7"}).catalog_rate_limit_requests, 7)
        for value in ("0", "10001", "x", ""):
            with self.assertRaises(ValueError):
                ApiSettings.from_environment({"CATALOG_RATE_LIMIT_REQUESTS": value})

    def test_a_missing_or_damaged_file_stops_only_the_catalog(self):
        content = PUBLIC_CATALOG.read_bytes()
        damaged = {"empty": b"", "cut": content[:5000], "not text": b"\xff\xfe\x00", "nested": b"[" * 200000,
                   "another shape": b'{"entries": []}', "changed": content.replace(b'"verified"', b'"%s"' % CANARY.encode(), 1),
                   "too large": b" " * (4 * 1024 * 1024) + content}
        paths = [self.root / "absent.json", self.root]
        for name, data in damaged.items():
            paths.append(self.root / f"{name}.json")
            paths[-1].write_bytes(data)
        for path in paths:
            with self.subTest(file=path.name), self.assertLogs(LOGGER.name, level="WARNING") as logs:
                with self.client(catalog=path) as client:
                    for route in (PATH, PATH + "/kmeans-n-init"):
                        self.assert_error(client.get(route), 503, "catalog_unavailable")
                    for route in ("/healthz", "/readyz", "/v1/versions", "/openapi.json"):
                        self.assertEqual(client.get(route).status_code, 200)
                    self.assertEqual(client.post("/v1/investigations", json=REPORT).json()["status"], "answer")
                self.assertNotIn(CANARY, "\n".join(logs.output))
                self.assertNotIn(str(self.root), "\n".join(logs.output))

    def test_a_missing_index_does_not_stop_the_catalog(self):
        with self.client(index=self.root / "absent.sqlite") as client:
            self.assertEqual(client.get("/readyz").status_code, 503)
            self.assertEqual(client.get(PATH).status_code, 200)

    def test_the_log_names_the_route_and_not_the_input(self):
        with self.client(catalog_rate_limit_requests=3) as client, self.assertLogs(LOGGER.name, level="INFO") as logs:
            client.get(f"{PATH}?name={CANARY}")
            client.get(f"{PATH}/{CANARY.lower()}")
            client.get(f"{PATH}/{CANARY}")
            client.get(f"{PATH}/{CANARY}")
        lines = [json.loads(record.getMessage()) for record in logs.records]
        self.assertEqual([(line["route"], line["http_status"], line["client_source"]) for line in lines],
                         [(PATH, 200, "peer"), (PATH + "/{entry_id}", 404, "peer"), (PATH + "/{entry_id}", 422, "peer"),
                          (PATH + "/{entry_id}", 429, "peer")])
        self.assertNotIn(CANARY.lower(), "\n".join(logs.output).lower())

    def test_unexpected_failure_is_sanitized(self):
        with self.client() as client:
            client.app.state.catalog = object()
            self.assert_error(client.get(PATH), 500, "internal_error")

    def test_parallel_requests(self):
        with self.client() as client, ThreadPoolExecutor(max_workers=6) as tasks:
            keys = sorted(self.raw)[:60]
            answers = list(tasks.map(lambda key: client.get(f"{PATH}/{key}").json()["entry"]["id"], keys))
        self.assertEqual(answers, keys)

    def test_openapi_contract(self):
        with self.client() as client:
            paths = client.get("/openapi.json").json()["paths"]
        listing, single = paths[PATH], paths[PATH + "/{entry_id}"]
        self.assertEqual((set(listing), set(single)), ({"get"}, {"get"}))
        parameters = {item["name"]: item for item in listing["get"]["parameters"]}
        self.assertEqual(set(parameters), {"name", "family", "status", "page", "page_size"})
        self.assertFalse(any(item["required"] for item in parameters.values()))
        self.assertEqual(parameters["page_size"]["schema"]["maximum"], 50)
        self.assertEqual([item["name"] for item in single["get"]["parameters"]], ["entry_id"])
        self.assertEqual(set(listing["get"]["responses"]), {"200", "422", "429", "500", "503"})
        self.assertEqual(set(single["get"]["responses"]), {"200", "404", "422", "429", "500", "503"})
        for operation in (listing["get"], single["get"]):
            for status, response in operation["responses"].items():
                self.assertIn("X-Request-ID", response["headers"])
                if status != "200":
                    self.assertIn("ErrorResponse", json.dumps(response))

    def test_the_running_app_never_imports_scikit_learn(self):
        code = ("import sys\nfrom fastapi.testclient import TestClient\nfrom devresolve_server.main import create_app\n"
                "with TestClient(create_app()) as client:\n"
                "    assert client.get('/v1/catalog?name=kmeans').json()['total'] > 0\n"
                "    assert client.get('/v1/catalog/' + client.get('/v1/catalog').json()['entries'][0]['id']).status_code == 200\n"
                "    assert client.get('/healthz').status_code == 200\n"
                "print(sorted(name for name in sys.modules if name.split('.')[0] in ('sklearn', 'numpy', 'scipy', 'devresolve')))\n")
        env = {**os.environ, "DEVRESOLVE_LOAD_ENV": "false", "MODEL_MODE": "local", "MODEL_ENABLED": "false",
               "DEVRESOLVE_INDEX": str(self.index), "PYTHONPATH": str(ROOT / "src")}
        done = subprocess.run([sys.executable, "-c", code], cwd=self.root, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "[]"), done.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
