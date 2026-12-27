import unittest
from pathlib import Path
from unittest.mock import patch

from evals.retrieval_eval import compare, load_protocol, retrieve_case, score_case, summarize


def evidence(identifier, rank, version="1.8.0"):
    return {"id": identifier, "rank": rank, "version": version, "source_id": "source-" + identifier, "url": "https://example.com/" + identifier}


CASE = {"id": "authored-test", "family": "synthetic", "module": "metrics",
        "input": {"report": "mean_squared_error", "target": "1.8.0"}, "expected_status": "retrieved",
        "relevant": ["p1", "p2", "p3"], "evidence_sets": [["p1", "p2"], ["p3"]]}


class EvaluationTests(unittest.TestCase):
    def test_hit_reciprocal_rank_incomplete_and_wrong_version(self):
        result = {"status": "retrieved", "sources": [evidence("p1", 1, "1.3.2"), evidence("p2", 2), evidence("other", 3)]}
        score = score_case(CASE, result)
        self.assertTrue(score["hit"])
        self.assertEqual(score["reciprocal_rank"], 0.5)
        self.assertFalse(score["complete"])
        self.assertEqual(score["wrong_version_passages"], 1)
        self.assertTrue(score["wrong_version_query"])
        self.assertEqual(score["relevant_ranks"], {"p2": 2})

    def test_alternative_sufficient_evidence_groups(self):
        single = score_case(CASE, {"status": "retrieved", "sources": [evidence("p3", 1)]})
        pair = score_case(CASE, {"status": "retrieved", "sources": [evidence("p1", 1), evidence("p2", 2)]})
        partial = score_case(CASE, {"status": "retrieved", "sources": [evidence("p1", 1)]})
        self.assertTrue(single["complete"])
        self.assertTrue(pair["complete"])
        self.assertFalse(partial["complete"])

    def test_wrong_version_and_empty_receive_zero_credit(self):
        wrong = score_case(CASE, {"status": "retrieved", "sources": [evidence("p3", 1, "1.3.2"), evidence("p2", 2, "1.3.2")]})
        empty = score_case(CASE, {"status": "abstain", "sources": []})
        correct = score_case(CASE, {"status": "retrieved", "sources": [evidence("other", 1), evidence("p3", 2)]})
        for miss in (wrong, empty):
            self.assertFalse(miss["hit"])
            self.assertFalse(miss["complete"])
            self.assertEqual(miss["reciprocal_rank"], 0)
        summary = summarize([wrong, empty, correct])
        self.assertEqual(summary["hit_count"], 1)
        self.assertEqual(summary["complete_count"], 1)
        self.assertAlmostEqual(summary["mrr_at_5"], 1/6)
        self.assertEqual(summary["wrong_version_passages"], 2)
        self.assertEqual(summary["wrong_version_queries"], 1)
        self.assertEqual(summary["empty_results"], 1)

    def test_comparison_prefers_complete_evidence_over_rank(self):
        before = score_case(CASE, {"status": "retrieved", "sources": [evidence("other", 1), evidence("p3", 2)]})
        after = score_case(CASE, {"status": "retrieved", "sources": [evidence("p1", 1)]})
        comparison = compare([before], [after])
        self.assertEqual(comparison["regressed"], 1)
        self.assertEqual(comparison["per_query"][0]["gained"], ["p1"])
        self.assertEqual(comparison["per_query"][0]["lost"], ["p3"])

    def test_evaluation_only_passes_report_and_target(self):
        index = Path("example.sqlite")
        with patch("evals.retrieval_eval.search", return_value={"sources": []}) as mocked:
            retrieve_case(CASE, "B", index)
            mocked.assert_called_once_with(CASE["input"]["report"], CASE["input"]["target"], index)
        with patch("evals.retrieval_eval._search", return_value={"sources": []}) as mocked_control:
            retrieve_case(CASE, "A", index)
            mocked_control.assert_called_once_with(CASE["input"]["report"], CASE["input"]["target"], index, filter_target=False)

    def test_frozen_development_protocol(self):
        cases, protocol, evidence = load_protocol()
        self.assertEqual(len(cases), 27)
        self.assertEqual(protocol["primary_count"], 18)
        self.assertEqual(protocol["safety_count"], 9)
        self.assertEqual(len(evidence), 20)
        self.assertEqual({case["id"] for case in cases if case["origin"] == "starter_development"}, {f"DEV-{n:02d}" for n in range(1, 9)})


if __name__ == "__main__":
    unittest.main()
