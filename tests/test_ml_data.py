import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from devresolve_server.ml_data import (LABELS, collect, duplicate_groups, prepare, problem_text,
                                 relevant_labels, split_dataset, validate_snapshot, validate_split)
from devresolve_server.issue_audit import MODULES


def candidates(rows):
    return {"identities": [{"issue_number": number, "created_at": created, "updated_at": created, "state": "open"}
                           for number, created, label, text in rows],
            "labels": [{"issue_number": number, "module": label} for number, created, label, text in rows],
            "features": [{"issue_number": number, "text": text} for number, created, label, text in rows]}


def synthetic_snapshot(count=120):
    phrases = ("loss prediction residual score variance", "categorical transform sparse encoding dimension", "distance centroid partition hierarchy linkage")
    rows = []
    for index in range(count):
        module = MODULES[index % 3]
        text = f"{phrases[index % 3]} experiment marker{index} observation{index}"
        rows.append((index + 1, f"2024-{index//28+1:02d}-{index%28+1:02d}T00:00:00Z", module, text))
    return prepare(candidates([]), candidates(rows), "2024-06-01T00:00:00Z")


class DataTests(unittest.TestCase):
    def test_target_label_mapping(self):
        self.assertEqual(relevant_labels({"labels": [{"name": LABELS["metrics"]}, {"name": "bug"}]}), ["metrics"])
        self.assertEqual(relevant_labels({"labels": [{"name": "bug"}]}), [])
        self.assertEqual(relevant_labels({"labels": [{"name": LABELS["cluster"]}, {"name": LABELS["metrics"]}]}), ["metrics", "cluster"])

    def test_problem_text_removes_identifiers_and_resolution(self):
        title = "OneHotEncoder fails for example_user"
        body = "author: somebody\nUnexpected keyword sparse_output in Python, person@example.com @example_user https://example.com/a PR #123 token=secret-token\n## Proposed solution\nSecret replacement code"
        clean = problem_text(title, body, "example_user")
        self.assertIn("OneHotEncoder", clean)
        self.assertIn("sparse_output", clean)
        for marker in ("example_user", "somebody", "person@example.com", "example.com", "#123", "secret-token", "Secret replacement code"):
            self.assertNotIn(marker, clean)
        self.assertEqual(problem_text(clean), clean)

    def test_transitive_near_duplicate_groups(self):
        a = [f"word{i}" for i in range(20)]
        b = a[1:] + ["word20"]
        c = b[1:] + ["word21"]
        rows = [{"issue_number": index, "text": " ".join(tokens)} for index, tokens in enumerate((a, b, c), start=1)]
        groups, stats = duplicate_groups(rows)
        self.assertEqual(len(set(groups.values())), 1)
        self.assertEqual(stats["near_pairs"], 2)
        self.assertEqual(stats["multi_member_groups"], 1)
        self.assertEqual(duplicate_groups(rows)[0], groups)

    def test_duplicate_identity_and_earliest_representative(self):
        text = "OneHotEncoder unexpected categories encoding input produces dense values"
        pilot = candidates([(1, "2020-01-01T00:00:00Z", "preprocessing", text)])
        expanded = candidates([(1, "2020-01-01T00:00:00Z", "preprocessing", text),
                               (2, "2021-01-01T00:00:00Z", "preprocessing", text),
                               (3, "2022-01-01T00:00:00Z", "cluster", "unrelated centroid distance cluster hierarchy partition")])
        snapshot = prepare(pilot, expanded, "2022-02-01")
        validate_snapshot(snapshot)
        self.assertEqual(snapshot["summary"]["duplicate_identities"], 1)
        self.assertEqual(snapshot["summary"]["exact_pairs"], 1)
        self.assertEqual([row["issue_number"] for row in snapshot["identities"]], [1, 3])
        self.assertFalse(next(row for row in snapshot["groups"] if row["issue_number"] == 2)["eligible"])

    def test_conflicting_duplicate_group_excluded(self):
        same = "Same developer report about an ambiguous machine learning issue"
        dataset = candidates([(1, "2020-01-01T00:00:00Z", "metrics", same),
                              (2, "2021-01-01T00:00:00Z", "cluster", same),
                              (3, "2022-01-01T00:00:00Z", "preprocessing", "unrelated encoding feature numerical transform shape")])
        snapshot = prepare(candidates([]), dataset, "2022-02-01")
        self.assertEqual(snapshot["summary"]["conflicting_groups"], 1)
        self.assertEqual([row["issue_number"] for row in snapshot["identities"]], [3])

    def test_frozen_chronological_partitions_and_digest(self):
        snapshot = synthetic_snapshot()
        split = split_dataset(snapshot)
        validate_split(snapshot, split)
        self.assertEqual([len(split["partitions"][key]) for key in ("train", "validation", "test")], [84, 18, 18])
        all_ids = [number for part in split["partitions"].values() for number in part]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        groups = {row["issue_number"]: row["group"] for row in snapshot["identities"]}
        self.assertEqual(len({groups[number] for number in all_ids}), len(all_ids))
        self.assertLessEqual(split["cutoffs"]["train"]["last"], split["cutoffs"]["validation"]["first"])
        self.assertLessEqual(split["cutoffs"]["validation"]["last"], split["cutoffs"]["test"]["first"])
        self.assertEqual(split, split_dataset(snapshot))
        split["partitions"]["test"].append(split["partitions"]["train"][0])
        with self.assertRaisesRegex(ValueError, "chronological protocol"):
            validate_split(snapshot, split)

    def test_feature_and_snapshot_validation(self):
        snapshot = synthetic_snapshot()
        self.assertTrue(all(set(row) == {"issue_number", "text"} for row in snapshot["features"]))
        snapshot["features"][0]["text"] = "altered frozen feature"
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            validate_snapshot(snapshot)

    def test_bounded_collection_excludes_prs_and_checks_rate_reserve(self):
        calls = []
        def request(url, allowed, limit):
            self.assertEqual(allowed, {url})
            query = parse_qs(urlparse(url).query)
            calls.append(query)
            label = query["labels"][0]
            row = {"number": len(calls), "created_at": "2024-01-01T00:00:00Z", "updated_at": "2024-01-01T00:00:00Z", "state": query["state"][0],
                   "title": "developer report several words about numerical behavior", "body": "email person@example.com", "labels": [{"name": label}]}
            return json.dumps([row, {**row, "number": 100+len(calls), "pull_request": {}},
                               {**row, "number": 200+len(calls), "labels": []},
                               {**row, "number": 300+len(calls), "labels": [{"name": label} for label in LABELS.values()]}]).encode(), {"x-ratelimit-remaining": "8"}
        with TemporaryDirectory() as directory, patch("devresolve_server.issue_audit.time.sleep"):
            output = Path(directory) / "sample"
            report = collect(output, request)
            self.assertEqual(len(calls), 1)
            self.assertEqual(report["counts"]["pull_requests"], 1)
            self.assertEqual(report["counts"]["missing_labels"], 1)
            self.assertEqual(report["counts"]["multiple_labels"], 1)
            self.assertIn("Reserved remaining", report["errors"][0])
            data = json.loads((output / "candidates.json").read_text(encoding="utf-8"))
            self.assertEqual(len(data["features"]), 1)
            self.assertNotIn("person@example.com", data["features"][0]["text"])


if __name__ == "__main__":
    unittest.main()
