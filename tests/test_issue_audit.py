import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from devresolve_server.acquisition import fetch
from devresolve_server.issue_audit import IssueSample, audit, discover_labels, pages, sanitize


LABELS = {module: f"module:{module}" for module in ("metrics", "preprocessing", "cluster")}


def issue(number, title, labels, body=""):
    return {"number": number, "title": title, "body": body, "created_at": "2024-01-01T00:00:00Z",
            "updated_at": "2024-02-01T00:00:00Z", "labels": [{"name": label} for label in labels],
            "user": {"login": "private-user"}, "comments": 4}


class IssueTests(unittest.TestCase):
    def test_label_discovery(self):
        self.assertEqual(discover_labels([{"name": label} for label in LABELS.values()]), LABELS)

    def test_pr_duplicate_and_label_exclusions(self):
        one = issue(1, "mean_squared_error incorrect values after upgrade of sklearn", [LABELS["metrics"]])
        duplicate = issue(2, one["title"], [LABELS["metrics"]])
        nearly = issue(3, one["title"] + " today", [LABELS["metrics"]])
        sample = IssueSample(LABELS)
        sample.add([one, {**one, "pull_request": {}}, one, duplicate, nearly,
                    issue(4, "no module category reported", []), issue(5, "several modules reported", list(LABELS.values()))])
        result = sample.summary()
        self.assertEqual(result["pull_requests"], 1)
        self.assertEqual(result["duplicate_identity"], 1)
        self.assertEqual(result["duplicate_content"], 1)
        self.assertEqual(result["near_duplicate"], 1)
        self.assertEqual(result["missing_labels"], 1)
        self.assertEqual(result["multiple_labels"], 1)
        self.assertEqual(result["unique_issues"], 5)
        self.assertEqual(result["eligible"], 1)
        self.assertEqual(len({x["duplicate_group"] for x in sample.identities[:3]}), 1)

    def test_features_are_sanitized_and_labels_separate(self):
        body = r"email person@example.com @someone https://example.com/private C:\Users\Person\secret.txt api_key=private-key ghp_1234567890 127.0.0.1 module:metrics"
        body += "\n## Proposed solution\nprivate fix material"
        sample = IssueSample(LABELS)
        sample.add([issue(1, "metric problem", [LABELS["metrics"]], body)])
        feature = sample.features[0]
        for marker in ("person@example.com", "@someone", "example.com", "Person", "private-key", "ghp_", "127.0.0.1", "module:metrics", "private fix", "private-user"):
            self.assertNotIn(marker, feature["text"])
        self.assertEqual(set(feature), {"issue_number", "text"})
        self.assertEqual(sample.targets, [{"issue_number": 1, "module": "metrics"}])
        self.assertNotIn("comments", feature)
        self.assertIn("created_at", sample.identities[0])
        self.assertIn("[redacted]", sanitize("Bearer ABC123"))

    def test_pagination_is_bounded_and_does_not_follow_untrusted_link(self):
        requests = []
        def request(url, allowed, limit):
            requests.append(url)
            self.assertEqual(allowed, {url})
            return b'[]', {"link": '<https://untrusted.example>; rel="next"', "x-ratelimit-remaining": "12"}
        observations = []
        with patch("devresolve_server.issue_audit.time.sleep"):
            self.assertEqual(list(pages("issues", {"state": "open"}, 10, 2, observations, request)), [[], []])
        self.assertEqual(len(requests), 2)
        self.assertIn("page=2", requests[-1])
        self.assertTrue(all(url.startswith("https://api.github.com/repos/scikit-learn/scikit-learn/issues?") for url in requests))
        self.assertEqual(observations[0]["remaining"], "12")

    def test_rate_limit_and_api_failure_are_recorded(self):
        def request(url, allowed, limit):
            raise ValueError("HTTP 403; rate-limit remaining 0.")
        with TemporaryDirectory() as directory:
            report = audit(Path(directory), request)
            self.assertEqual(report["status"], "partial")
            self.assertEqual(report["pilot"]["eligible"], 0)
            self.assertIn("HTTP 403", report["errors"][0])
            self.assertEqual(len(report["requests"]), 1)
            saved = next(Path(directory).glob("*/candidates.json"))
            self.assertEqual(json.loads(saved.read_text())["features"], [])

    def test_network_allowlist_rejects_other_url_without_request(self):
        with self.assertRaisesRegex(ValueError, "allowlist"):
            fetch("https://example.com", {"https://scikit-learn.org/1.8/"})


if __name__ == "__main__":
    unittest.main()
