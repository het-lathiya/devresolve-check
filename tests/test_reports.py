from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from pydantic import ValidationError

from devresolve_server.retrieval import CORPUS, build_index
from devresolve.compatibility import CompatibilityReviewer
from devresolve.reports import (
    MigrationReport, create_report, export_report, generate_report, render_markdown, sample_report,
)
from devresolve.scanner import digest, scan


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.index = Path(cls.temp.name) / "index.sqlite"
        build_index(CORPUS, cls.index)
        cls.sample = sample_report(cls.index)

    def test_sample_counts_and_reproducibility(self):
        report = self.sample
        self.assertEqual(report.summary.reviewed_files, 6)
        self.assertEqual(report.summary.findings, 14)
        self.assertEqual(report.summary.counts, {"ambiguous": 2, "behavior_change": 3,
                                                  "migration_required": 1, "preserved": 7, "unresolved": 1})
        self.assertEqual(report.summary.unresolved, 3)
        self.assertEqual(report, sample_report(self.index))
        self.assertEqual(MigrationReport.model_validate_json(report.model_dump_json()), report)
        self.assertIn("schema_version", MigrationReport.model_json_schema()["properties"])
        self.assertIn("2.828427", render_markdown(report))

    def test_json_and_markdown_export(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            export_report(self.sample, output)
            self.assertEqual(MigrationReport.model_validate_json((output / "review.json").read_bytes()), self.sample)
            self.assertEqual((output / "review.md").read_text(encoding="utf-8"), render_markdown(self.sample))

    def test_tampered_counts_and_wrong_schema(self):
        for key, value in (("schema_version", "invalid"), ("summary", {**self.sample.summary.model_dump(), "findings": 100})):
            raw = self.sample.model_dump(mode="json")
            raw[key] = value
            with self.assertRaises(ValidationError):
                MigrationReport.model_validate_json(json.dumps(raw))

    def test_canonical_link_validation_even_with_rehashed_identity(self):
        raw = self.sample.model_dump(mode="json")
        next(f["sources"] for f in raw["findings"] if f["sources"])[0]["url"] = "https://example.invalid"
        raw["report_id"] = digest({k: v for k, v in raw.items() if k not in ("report_id", "review_disposition", "review_origin", "decisions")})
        with self.assertRaises(ValidationError):
            MigrationReport.model_validate_json(json.dumps(raw))

    def test_valid_citation_cannot_validate_contradictory_claim_or_action(self):
        for field in ("claims", "action", "expected_behavior", "observed_change"):
            with self.subTest(field=field):
                raw = self.sample.model_dump(mode="json")
                finding = next(f for f in raw["findings"] if f["status"] == "behavior_change"
                               and f["action"]["kind"] == "replace_function")
                if field == "claims":
                    finding[field][0]["text"] = "Ordinary MSE returns RMSE in original units."
                elif field == "action":
                    finding[field] = {"kind": "explain", "symbol": "mean_squared_error", "arguments": {}, "drop": ["squared"]}
                else:
                    finding[field] = "Ordinary MSE returns RMSE in original units."
                raw["report_id"] = digest({k: v for k, v in raw.items() if k not in (
                    "report_id", "review_disposition", "review_origin", "decisions")})
                with self.assertRaises(ValidationError):
                    MigrationReport.model_validate_json(json.dumps(raw))

    def test_relative_paths_and_escaping(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            name = "long_" + "x" * 130 + "_[link].py"
            (root / name).write_text("from sklearn.preprocessing import OneHotEncoder\nOneHotEncoder(sparse=False)")
            result = scan(root)
            row = CompatibilityReviewer(self.index).review(result.calls[0], "1.3.2", "1.8.0")
            row = row.model_copy(update={"title": "<script> [fake](https://evil.invalid) www.evil.invalid @person"})
            report = create_report(result, None, [row], "1.3.2", "1.8.0")
            rendered = render_markdown(report)
            self.assertNotIn("<script>", rendered)
            self.assertIn("&lt;script&gt;", rendered)
            self.assertNotIn("[fake](https://evil.invalid)", rendered)
            for text in ("https://evil.invalid", "www.evil.invalid", "@person"):
                self.assertNotIn(text, rendered)
            self.assertTrue(report.findings[0].before.path.endswith(name))
            row = row.model_copy(update={"before": replace(row.before, path="../outside.py")})
            with self.assertRaises(ValidationError):
                create_report(result, None, [row], "1.3.2", "1.8.0")

    def test_private_canary_and_unknown(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "credential-canary.py").write_text(
                "from sklearn.preprocessing import OneHotEncoder\n"
                "OneHotEncoder(sparse='PRIVATE_CREDENTIAL_CANARY_VALUE')\n")
            report = generate_report(root=root, prior="1.3.2", target="1.8.0", index=self.index)
            self.assertEqual(report.summary.unresolved, 1)
            self.assertNotIn("PRIVATE_CREDENTIAL_CANARY_VALUE", report.model_dump_json())
            self.assertNotIn("credential-canary", report.model_dump_json())
            self.assertNotIn(str(root), report.model_dump_json())
            self.assertIsNone(report.findings[0].action)
            invalid = generate_report(root=root, prior="1.3.2", target="PRIVATE_CREDENTIAL_CANARY_VALUE", index=self.index)
            self.assertEqual(invalid.target, "unsupported")
            self.assertNotIn("PRIVATE_CREDENTIAL_CANARY_VALUE", invalid.model_dump_json())

    def test_no_matches_vs_failed_scan(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "nothing.py").write_text("x=1")
            self.assertEqual(generate_report(root=root, prior=None, target="1.8.0", index=self.index).summary.result,
                             "no_relevant_calls")
            self.assertEqual(generate_report(root=root / "absent", prior=None, target="1.8.0", index=self.index).summary.result,
                             "scan_failed")
            (root / "bad.py").write_text("def (")
            self.assertEqual(generate_report(root=root, prior=None, target="1.8.0", index=self.index).summary.result,
                             "partial_analysis")
