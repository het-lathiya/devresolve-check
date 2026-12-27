import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from devresolve_server.ingestion import digest, parse_page, verify
from devresolve_server.retrieval import CORPUS, SOURCE, build_index, load_evidence, search, unique_passages
from devresolve_server.sources import SOURCES, EXPECTED_IDS


OLD_ENCODER = SOURCES[3]
NEW_ENCODER = SOURCES[4]


def html_fixture(spec, old: bool) -> bytes:
    legacy = '<dt>sparse bool, default=True</dt><dd>Deprecated; use sparse_output.</dd>' if old else ''
    affinity = "sparse='deprecated', " if old else ""
    return f'''<html><head><title>OneHotEncoder — scikit-learn {spec.version} documentation</title></head>
    <body><nav><dt>sparse_output</dt><dd>unrelated sidebar</dd></nav><main>
    <dl class="py class"><dt id="{spec.qualified}">class {spec.qualified}(*, {affinity}sparse_output=True)</dt>
    <dd><p>Encode categories.</p><dl class="field-list"><dt>Parameters</dt><dd><dl>
    {legacy}<dt>sparse_output bool, default=True</dt><dd>False gives dense output.</dd></dl></dd></dl></dd></dl>
    </main><footer>Boilerplate</footer></body></html>'''.encode("utf-8")


class ParsingTests(unittest.TestCase):
    def test_old_layout_and_deprecated_parameter(self):
        result = parse_page(html_fixture(OLD_ENCODER, True), OLD_ENCODER)
        self.assertIn("sparse='deprecated'", result["sections"]["signature"]["text"])
        self.assertIn("Deprecated", result["sections"]["sparse"]["text"])
        self.assertEqual(result["sections"]["sparse_output"]["anchor"], OLD_ENCODER.qualified)
        self.assertNotIn("sidebar", str(result))

    def test_new_layout_and_signature(self):
        result = parse_page(html_fixture(NEW_ENCODER, False), NEW_ENCODER)
        self.assertIn("sparse_output=True", result["sections"]["signature"]["text"])
        self.assertIn("dense output", result["sections"]["sparse_output"]["text"])
        self.assertNotIn("sparse", result["sections"])

    def test_wrong_patch(self):
        with self.assertRaisesRegex(ValueError, "Wrong displayed patch"):
            parse_page(html_fixture(OLD_ENCODER, True), NEW_ENCODER)

    def test_missing_signature(self):
        invalid = html_fixture(NEW_ENCODER, False).replace(NEW_ENCODER.qualified.encode(), b"wrong.symbol")
        with self.assertRaisesRegex(ValueError, "Missing required API signature"):
            parse_page(invalid, NEW_ENCODER)

    def test_empty_extraction_and_missing_parameter(self):
        empty = f'<title>scikit-learn 1.8.0 documentation</title><dl><dt id="{NEW_ENCODER.qualified}">OneHotEncoder()</dt><dd></dd></dl>'
        with self.assertRaisesRegex(ValueError, "Empty extraction"):
            parse_page(empty.encode(), NEW_ENCODER)
        broken = html_fixture(NEW_ENCODER, False).replace(b"False gives dense output.", b"")
        with self.assertRaisesRegex(ValueError, "Missing parameter"):
            parse_page(broken, NEW_ENCODER)

    def test_stable_digest_and_cross_version_boundaries(self):
        one = parse_page(html_fixture(OLD_ENCODER, True), OLD_ENCODER)
        two = parse_page(html_fixture(OLD_ENCODER, True).replace(b"Boilerplate", b"New footer"), OLD_ENCODER)
        self.assertEqual(one, two)
        new = parse_page(html_fixture(NEW_ENCODER, False), NEW_ENCODER)
        self.assertNotEqual(one["source_id"], new["source_id"])
        self.assertNotEqual(one["source_sha256"], new["source_sha256"])

    def test_change_note_historical_context(self):
        spec = SOURCES[-1]
        html = b'<title>Version 1.4 -- scikit-learn 1.8.0 documentation</title><section id="metrics"><ul><li>mean_squared_error squared deprecated</li></ul></section>'
        parsed = parse_page(html, spec)
        self.assertEqual(parsed["version"], "1.8.0")
        self.assertEqual(parsed["sections"]["change"]["anchor"], "metrics")
        with self.assertRaisesRegex(ValueError, "historical release"):
            parse_page(html.replace(b"Version 1.4", b"Version 1.5"), spec)

    def test_source_drift_rejected(self):
        page = parse_page(html_fixture(NEW_ENCODER, False), NEW_ENCODER)
        section = page["sections"]["signature"]
        record = {"source_id": NEW_ENCODER.id, "source_sha256": page["source_sha256"], "parameter": "",
                  "section_type": "signature", "anchor": section["anchor"], "section_sha256": digest(section["text"])}
        with patch("devresolve_server.retrieval.load_evidence", return_value=[record]), patch("devresolve_server.ingestion.extract", return_value=[page]):
            self.assertEqual(verify(), 1)
            page["sections"]["signature"]["text"] += " changed"
            with self.assertRaisesRegex(ValueError, "Source drift"):
                verify()


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.index = Path(self.directory.name) / "index.sqlite"
        self.manifest = Path(self.directory.name) / "manifest.json"
        self.rows = load_evidence(CORPUS)

    def test_expanded_manifest_and_legacy_reconciliation(self):
        self.assertEqual({row["passage_id"] for row in self.rows}, EXPECTED_IDS)
        expanded = {row["passage_id"]: row for row in self.rows}
        for old in load_evidence(SOURCE):
            for key, value in old.items():
                self.assertEqual(expanded[old["passage_id"]][key], value)

    def test_deduplication_and_conflicting_ids(self):
        duplicate = [*self.rows, self.rows[0].copy()]
        self.manifest.write_text(json.dumps(duplicate), encoding="utf-8")
        self.assertEqual(load_evidence(self.manifest), self.rows)
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            unique_passages([self.rows[0], {**self.rows[0], "text": "unexpected"}])
        old = {"passage_id": "old", "version": "1.3.2", "text": "same"}
        new = {**old, "passage_id": "new", "version": "1.8.0"}
        self.assertEqual(unique_passages([old, new]), [old, new])

    def test_expanded_probes_and_repeatability(self):
        self.assertEqual(build_index(CORPUS, self.index), len(self.rows))
        queries = ["mean_squared_error squared=False RMSE", "OneHotEncoder sparse=False", "AgglomerativeClustering affinity=manhattan linkage=average"]
        outputs = [search(query, version, self.index) for version in ("1.3.2", "1.8.0") for query in queries]
        for result in outputs:
            self.assertEqual(result["status"], "retrieved")
            self.assertTrue(all(row["version"] == result["target"] for row in result["sources"]))
            self.assertEqual([row["rank"] for row in result["sources"]], list(range(1, len(result["sources"]) + 1)))
        self.assertTrue({"mean_squared_error", "root_mean_squared_error"}.issubset({row["symbol"] for row in outputs[3]["sources"]}))
        self.assertTrue(any("dense" in row["text"] for row in outputs[4]["sources"]))
        self.assertTrue(any("manhattan" in row["text"] for row in outputs[5]["sources"]))
        build_index(CORPUS, self.index)
        self.assertEqual(outputs, [search(query, version, self.index) for version in ("1.3.2", "1.8.0") for query in queries])
        self.assertEqual(search(queries[0], None, self.index)["status"], "ask")
        self.assertEqual(search(queries[0], "1.3.1", self.index)["sources"], [])

    def test_failed_rebuild_preserves_index(self):
        build_index(CORPUS, self.index)
        previous = self.index.read_bytes()
        result = search("OneHotEncoder sparse=False", "1.8.0", self.index)
        for invalid in ("{broken", json.dumps(self.rows[:-1]), json.dumps([{**self.rows[0], "version": "1.3.1"}, *self.rows[1:]])):
            self.manifest.write_text(invalid, encoding="utf-8")
            with self.assertRaises(ValueError):
                build_index(self.manifest, self.index)
            self.assertEqual(self.index.read_bytes(), previous)
            self.assertEqual(search("OneHotEncoder sparse=False", "1.8.0", self.index), result)

    def test_digest_and_unexpected_identity_rejected(self):
        for changes in ({"text": "wrong"}, {"url": "https://example.com"}, {"source_sha256": "wrong"}):
            self.manifest.write_text(json.dumps([{**self.rows[0], **changes}, *self.rows[1:]]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_evidence(self.manifest)

    def test_failed_temporary_probe_preserves_working_index(self):
        build_index(CORPUS, self.index)
        previous = self.index.read_bytes()
        with patch("devresolve_server.retrieval.search", return_value={"sources": []}):
            with self.assertRaisesRegex(ValueError, "failed retrieval probe"):
                build_index(CORPUS, self.index)
        self.assertEqual(previous, self.index.read_bytes())
        self.assertEqual(search("KMeans", "1.8.0", self.index)["status"], "retrieved")


if __name__ == "__main__":
    unittest.main()
