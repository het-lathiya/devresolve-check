from importlib.util import find_spec
import json
import socket
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from devresolve_server.generation_provider import MockProvider
from devresolve_server.retrieval import CORPUS, build_index
from devresolve.reports import generate_report, sample_report
from devresolve.workflow import ReviewCommand, ReviewLimits, ReviewSession, scripted_decision

GRAPH_AVAILABLE = find_spec("langgraph") is not None


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.index = Path(cls.temp.name) / "index.sqlite"
        build_index(CORPUS, cls.index)
        cls.report = sample_report(cls.index)

    def session(self, **kwargs):
        return ReviewSession(self.report, index=self.index, origin="scripted_demo", **kwargs)

    def finish(self, session, request=None):
        if not session.started:
            request = session.start()
        while request:
            request = session.resume(scripted_decision(request))
        return session.export()

    def test_plain_review_clarification_and_exact_export(self):
        s = self.session()
        report = self.finish(s)
        self.assertEqual(report.review_disposition, "reviewed")
        self.assertEqual(report.review_origin, "scripted_demo")
        self.assertEqual(len(report.decisions), 14)
        self.assertEqual(sum(d.resolution is not None for d in report.decisions), 3)
        self.assertEqual(s.state["metrics"]["interruptions"], 17)
        self.assertEqual(s.state["metrics"]["resumes"], 17)
        self.assertEqual(s.state["metrics"]["export_count"], 1)
        self.assertEqual(s.state["metrics"]["attempts"], 0)
        with self.assertRaises(ValueError):
            s.export()

    def test_stale_bindings_and_replayed_decisions(self):
        s = self.session()
        first = s.start()
        command = scripted_decision(first)
        metrics = s.state["metrics"].copy()
        for field in ("review_id", "input_digest", "finding_id", "target", "corpus_identity", "evidence_identity", "nonce"):
            stale = command.model_copy(update={"binding": command.binding.model_copy(update={field: "changed"})})
            with self.subTest(field=field), self.assertRaises(ValueError):
                s.resume(stale)
        self.assertEqual(metrics, s.state["metrics"])
        request = s.resume(command)
        with self.assertRaises(ValueError):
            s.resume(command)
        self.assertIsNotNone(request)

    def test_changed_input_rejected(self):
        s = self.session()
        first = s.start()
        with tempfile.TemporaryDirectory() as folder:
            different = generate_report(root=Path(folder), prior="1.3.2", target="1.8.0", index=self.index)
            with self.assertRaises(ValueError):
                s.resume(scripted_decision(first), report=different)

    def test_expiration(self):
        clock = [0]
        s = self.session(clock=lambda: clock[0], limits=ReviewLimits(expiration_seconds=1))
        request = s.start()
        clock[0] = 2
        with self.assertRaisesRegex(ValueError, "expired"):
            s.resume(scripted_decision(request))
        self.assertEqual(s.state["metrics"]["resumes"], 0)

    def test_cancel_does_not_export(self):
        s = self.session()
        request = s.start()
        self.assertIsNone(s.resume(ReviewCommand(binding=request.binding, action="cancel")))
        self.assertEqual(s.state["disposition"], "cancelled")
        self.assertEqual(s.state["metrics"]["export_count"], 0)
        with self.assertRaises(ValueError):
            s.export()

    def test_rejection_and_duplicate_export(self):
        s = self.session()
        request = s.start()
        rejected = request.binding.finding_id
        request = s.resume(ReviewCommand(binding=request.binding, action="rejected"))
        report = self.finish(s, request)
        self.assertEqual(next(d for d in report.decisions if d.finding_id == rejected).decision, "rejected")
        self.assertEqual(s.state["metrics"]["export_count"], 1)

    def test_total_budget_and_unauthorized_approval(self):
        s = self.session(limits=ReviewLimits(investigations=1, tools=1, attempts=0))
        request = s.start()
        self.assertNotIn("approved", request.actions)
        with self.assertRaises(ValueError):
            s.resume(ReviewCommand(binding=request.binding, action="approved"))
        report = self.finish(s, request)
        self.assertEqual(len(report.decisions), 14)
        self.assertLessEqual(s.state["metrics"]["investigations"], 1)
        self.assertGreater(s.state["metrics"]["budget_exhausted"], 0)
        self.assertTrue(all(d.decision != "approved" for d in report.decisions))

    def test_partial_comparison_cannot_approve_unmatched_dynamic_call(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            before, after = root / "before", root / "after"
            before.mkdir()
            after.mkdir()
            (before / "pipeline.py").write_text(
                "from sklearn.preprocessing import OneHotEncoder\nOneHotEncoder(sparse=flag)\n")
            (after / "pipeline.py").write_text("def (")
            report = generate_report(before=before, after=after, prior="1.3.2", target="1.8.0", index=self.index)
            self.assertEqual(report.summary.result, "partial_analysis")
            self.assertEqual(report.findings[0].status, "unresolved")
            session = ReviewSession(report, index=self.index)
            request = session.start()
            self.assertEqual(request.stage, "review")
            self.assertNotIn("approved", request.actions)
            self.assertIsNone(session.resume(ReviewCommand(binding=request.binding, action="uncertain")))
            self.assertEqual(session.export().decisions[0].decision, "uncertain")

    def test_deadline_and_tool_limit(self):
        for limits in (ReviewLimits(tools=0), ReviewLimits(execution_seconds=0.00000001)):
            s = self.session(limits=limits)
            request = s.start()
            self.assertNotIn("approved", request.actions)
            self.assertGreater(s.state["metrics"]["budget_exhausted"], 0)

    def test_scripted_provider_failure_and_idempotent_reentry(self):
        calls = []
        def fail(context, timeout):
            calls.append(1)
            raise RuntimeError("synthetic provider failure")
        s = self.session(provider=MockProvider(fail), limits=ReviewLimits(attempts=4))
        s.start()
        self.assertTrue(calls)
        count = len(calls)
        metrics = s.state["metrics"].copy()
        resumed = s.engine.investigate(s.state)
        self.assertEqual(len(calls), count)
        self.assertEqual(resumed["metrics"]["attempts"], metrics["attempts"])
        self.assertLessEqual(resumed["metrics"]["attempts"], 4)
        self.assertGreater(resumed["metrics"]["provider_failures"], 0)
        self.assertGreater(resumed["metrics"]["cached_replays"], 0)

    def test_missing_evidence_and_candidate_replay(self):
        s = ReviewSession(self.report, index=self.index.with_name("missing.sqlite"))
        request = s.start()
        self.assertNotIn("approved", request.actions)
        self.assertIn("insufficient_evidence", s.state["processed"].values())
        s = self.session()
        request = s.start()
        chosen = None
        while request:
            if request.candidate_ids:
                if chosen is None:
                    chosen = request.candidate_ids[0]
                else:
                    self.assertNotIn(chosen, request.candidate_ids)
                    with self.assertRaises(ValueError):
                        s.resume(ReviewCommand(binding=request.binding, action="clarify",
                                               clarification="match_candidate", candidate_id=chosen))
                    break
            request = s.resume(scripted_decision(request))
        self.assertIsNotNone(chosen)

    def test_unexpected_investigation_failure_reserves_budget(self):
        s = self.session(limits=ReviewLimits(investigations=2, tools=2))
        with patch("devresolve.workflow.CompatibilityReviewer.review", side_effect=RuntimeError("synthetic failure")) as review:
            request = s.start()
            self.assertNotIn("approved", request.actions)
            self.assertEqual(review.call_count, 2)
            self.assertEqual(s.state["remaining"]["investigations"], 0)
            self.assertEqual(s.state["metrics"]["uncertain_operations"], 2)
            s.engine.investigate(s.state)
            self.assertEqual(review.call_count, 2)

    @unittest.skipUnless(GRAPH_AVAILABLE, "Optional graph environment not installed")
    def test_actual_graph_equivalence_pause_resume_and_network_isolation(self):
        plain = self.session()
        reference = self.finish(plain)
        graph = self.session(mode="graph")
        with patch.object(socket.socket, "connect", side_effect=AssertionError("unexpected network")) as connection:
            request = graph.start()
            self.assertIsNotNone(request)
            self.assertTrue(graph.graph.get_state(graph.config).next)
            serialized = json.dumps(graph.graph.get_state(graph.config).values)
            self.assertNotIn("expected_behavior", serialized)
            self.assertNotIn("evaluate_metrics.py", serialized)
            self.assertNotIn("recommended_action", serialized)
            actual = self.finish(graph, request)
            connection.assert_not_called()
        self.assertEqual(reference, actual)
        self.assertEqual({k: v for k, v in plain.state["metrics"].items() if k != "active_ms"},
                         {k: v for k, v in graph.state["metrics"].items() if k != "active_ms"})

    @unittest.skipUnless(GRAPH_AVAILABLE, "Optional graph environment not installed")
    def test_graph_rejects_replay_and_cancels(self):
        s = self.session(mode="graph")
        request = s.start()
        command = scripted_decision(request)
        next_request = s.resume(command)
        with self.assertRaises(ValueError):
            s.resume(command)
        self.assertIsNone(s.resume(ReviewCommand(binding=next_request.binding, action="cancel")))
        self.assertEqual(s.state["disposition"], "cancelled")
        self.assertEqual(s.state["metrics"]["export_count"], 0)
