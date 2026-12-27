"""Hermetic Gemini REST, configuration and bounded investigation regressions."""

from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from dotenv import dotenv_values
from fastapi.testclient import TestClient

from devresolve_server.api_config import ApiSettings
from devresolve_server.environment import root_environment
from devresolve_server.generation_provider import GEMINI_MODEL, GeminiProvider, NoRedirect, ProviderContext, configured_provider
from devresolve_server.investigation import InvestigationService
from devresolve_server.investigation_schemas import InvestigationInput, RenameArg
from devresolve_server.main import create_app
from devresolve_server.retrieval import build_index
from evals.generation_eval import cases, initial_retrieval, score


CANARY = "synthetic-gemini-credential-canary"
HOSTED = {"MODEL_PROVIDER": "gemini", "MODEL_MODE": "hosted", "MODEL_ENABLED": "true",
          "MODEL_NAME": GEMINI_MODEL, "GEMINI_API_KEY": CANARY}


def answer(case):
    return {"proposal": {"kind": "answer", "target": case.input["target"],
                         "action": case.action, "evidence_ids": list(case.evidence)}}


def envelope(proposal, *, finish="STOP"):
    return {"candidates": [{"finishReason": finish, "content": {"parts": [
        {"text": json.dumps(proposal) if not isinstance(proposal, str) else proposal}]}}]}


def http_failure(code):
    return HTTPError("https://generativelanguage.googleapis.com/", code, CANARY, {}, BytesIO(CANARY.encode()))


class OfflineTransport:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    @contextmanager
    def open(self, request, timeout):
        self.requests.append((request, timeout, json.loads(request.data)))
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        yield BytesIO(result if isinstance(result, bytes) else json.dumps(result).encode())


class EnvironmentTests(unittest.TestCase):
    def test_root_file_and_process_precedence(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("\n".join(f"{key}={value}" for key, value in HOSTED.items()), encoding="utf-8")
            with patch("devresolve_server.environment.ROOT_ENV", path), patch.dict("os.environ", {}, clear=True):
                provider, failure = configured_provider(root_environment())
                self.assertIsInstance(provider, GeminiProvider)
                self.assertIsNone(failure)
                with patch.dict("os.environ", {"MODEL_MODE": "local", "GEMINI_API_KEY": ""}):
                    settings = root_environment()
                    self.assertEqual(settings["GEMINI_API_KEY"], "")
                    self.assertEqual(configured_provider(settings), (None, None))
                with patch.dict("os.environ", {"DEVRESOLVE_LOAD_ENV": "false"}):
                    self.assertNotIn("GEMINI_API_KEY", root_environment())
                self.assertEqual(root_environment({"MODEL_MODE": "local"}), {"MODEL_MODE": "local"})

    def load_switch(self, value):
        """Return whether a synthetic root file was read for one switch value."""
        process = {} if value is None else {"DEVRESOLVE_LOAD_ENV": value}
        with TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("SYNTHETIC_SETTING=from-file\n", encoding="utf-8")
            with patch("devresolve_server.environment.ROOT_ENV", path), patch.dict("os.environ", process, clear=True), \
                    patch("devresolve_server.environment.dotenv_values", wraps=dotenv_values) as reader:
                try:
                    settings = root_environment()
                except ValueError as exc:
                    return exc, reader.called
                self.assertEqual(settings.get("SYNTHETIC_SETTING"), "from-file" if reader.called else None)
                return None, reader.called

    def test_load_switch_accepts_only_documented_values(self):
        for value in (None, "true", "TRUE", "True", " true ", "1", "yes", "Yes", "on", "ON", "\ton\n"):
            with self.subTest(value=value):
                self.assertEqual(self.load_switch(value), (None, True))
        for value in ("false", "False", "FALSE", " false ", "0", "no", "NO", "off", "Off", "", "   "):
            with self.subTest(value=value):
                self.assertEqual(self.load_switch(value), (None, False))

    def test_unknown_load_switch_stops_before_reading_the_file(self):
        for value in ("disabled", "2", "flase", "truefalse", CANARY):
            with self.subTest(value=value):
                error, read = self.load_switch(value)
                self.assertIsInstance(error, ValueError)
                self.assertFalse(read)
                self.assertNotIn(value, str(error))

    def test_symbolic_link_root_file_is_not_read(self):
        # Creating links needs extra rights on Windows, so the link check itself is simulated.
        with TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("SYNTHETIC_SETTING=from-file\n", encoding="utf-8")
            with patch("devresolve_server.environment.ROOT_ENV", path), patch.dict("os.environ", {}, clear=True):
                self.assertEqual(root_environment().get("SYNTHETIC_SETTING"), "from-file")
                with patch.object(Path, "is_symlink", return_value=True), \
                        patch("devresolve_server.environment.dotenv_values", wraps=dotenv_values) as reader:
                    self.assertNotIn("SYNTHETIC_SETTING", root_environment())
                    reader.assert_not_called()

    def test_missing_disabled_and_invalid_configuration(self):
        for change, reason in (({"GEMINI_API_KEY": ""}, "provider_configuration_missing"),
                               ({"MODEL_NAME": ""}, "provider_configuration_missing"),
                               ({"MODEL_ENABLED": "false"}, "provider_disabled"),
                               ({"MODEL_PROVIDER": "unknown"}, "provider_configuration_invalid"),
                               ({"GEMINI_API_KEY": "invalid\nheader"}, "provider_configuration_invalid"),
                               ({"MODEL_NAME": "gemini-x/redirect"}, "provider_configuration_invalid")):
            with self.subTest(change=change):
                self.assertEqual(configured_provider({**HOSTED, **change}), (None, reason))
        self.assertEqual(configured_provider({"GEMINI_API_KEY": CANARY}), (None, None))
        self.assertIsInstance(configured_provider({**HOSTED, "MODEL_PROVIDER": "gemini"})[0], GeminiProvider)

    def test_hosted_deadline_is_separate(self):
        local = InvestigationService.from_environment(env={"MODEL_MODE": "local", "HOSTED_INVESTIGATION_BUDGET_SECONDS": "12"})
        hosted = InvestigationService.from_environment(env=HOSTED)
        self.assertEqual(local.budget_seconds, 2)
        self.assertEqual(hosted.budget_seconds, 12)
        with self.assertRaises(ValueError):
            InvestigationService.from_environment(env={**HOSTED, "HOSTED_INVESTIGATION_BUDGET_SECONDS": "31"})


class GeminiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.index = Path(cls.temp.name) / "index.sqlite"
        build_index(index=cls.index)
        cls.fixtures = cases()

    def run_wire(self, case, *responses, **kwargs):
        transport = OfflineTransport(*responses)
        provider, failure = configured_provider(HOSTED)
        self.assertIsNone(failure)
        with patch("devresolve_server.generation_provider.build_opener", return_value=transport) as opener:
            run = InvestigationService(self.index, provider=provider, **kwargs).run(InvestigationInput(**case.input))
        for call in opener.call_args_list:
            self.assertIsInstance(call.args[0], NoRedirect)
        return run, transport.requests

    def test_valid_structured_wire_and_grounded_migrations(self):
        for case in self.fixtures[:4]:
            with self.subTest(case=case.id):
                run, requests = self.run_wire(case, envelope(answer(case)))
                self.assertTrue(score(case, run)["correct"])
                self.assertEqual((run.response.mode, run.diagnostics.attempts, run.response.tool_calls), ("hosted", 1, 0))
                request, timeout, payload = requests[0]
                self.assertEqual(request.full_url, f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent")
                self.assertEqual(request.get_method(), "POST")
                self.assertEqual(request.get_header("X-goog-api-key"), CANARY)
                self.assertNotIn(CANARY, json.dumps(payload))
                self.assertGreater(timeout, 0)
                self.assertLessEqual(timeout, 2)
                config = payload["generationConfig"]
                self.assertEqual(config["responseMimeType"], "application/json")
                self.assertIn("proposal", config["responseJsonSchema"]["properties"])
                self.assertNotIn("tools", payload)
                context = json.loads(payload["contents"][0]["parts"][0]["text"])
                self.assertEqual(context["intent"], case.action)
                self.assertEqual(set(context), {"target", "prior", "intent", "evidence", "allowed_symbols", "remaining_tools"})

    def test_malformed_or_empty_output_uses_bounded_fallback(self):
        case = self.fixtures[0]
        for response, category in ((b"invalid json", "invalid_json"), (envelope("not-json"), "invalid_json"),
                                   ({"candidates": []}, "provider_missing_candidate"),
                                   ({"candidates": [{"finishReason": "STOP"}]}, "provider_empty_response"),
                                   (envelope({"proposal": {"kind": "answer"}}), "invalid_schema")):
            with self.subTest(category=category):
                run, requests = self.run_wire(case, response, response)
                self.assertEqual((run.response.mode, len(requests)), ("fallback", 2))
                self.assertEqual(run.diagnostics.fallback_reason, category)
                self.assertTrue(score(case, run)["correct"])

    def test_permanent_failures_do_not_retry(self):
        case = self.fixtures[0]
        failures = [(http_failure(400), "provider_request_rejected"), (http_failure(401), "provider_authentication_failed"),
                    (http_failure(403), "provider_authentication_failed"), (http_failure(404), "provider_invalid_model"),
                    (http_failure(429), "provider_quota_exhausted"), (http_failure(302), "provider_request_rejected"),
                    ({"promptFeedback": {"blockReason": "SAFETY"}}, "provider_safety_blocked"),
                    (envelope(answer(case), finish="SAFETY"), "provider_safety_blocked"),
                    (envelope(answer(case), finish="MAX_TOKENS"), "provider_truncated"),
                    (URLError(TimeoutError(CANARY)), "provider_timeout")]
        for response, category in failures:
            with self.subTest(category=category):
                run, requests = self.run_wire(case, response)
                self.assertEqual((run.response.mode, len(requests), run.diagnostics.attempts), ("fallback", 1, 1))
                self.assertEqual(run.diagnostics.fallback_reason, category)
                self.assertTrue(score(case, run)["correct"])

    def test_oversized_response_is_refused_without_retry(self):
        case = self.fixtures[0]
        # The padded body stays valid JSON, so only the size limit can refuse it.
        wire = json.dumps(envelope(answer(case))).encode()
        run, requests = self.run_wire(case, wire.ljust(65536))
        self.assertEqual((run.response.mode, len(requests)), ("hosted", 1))
        run, requests = self.run_wire(case, wire.ljust(65537), wire)
        self.assertEqual((run.response.mode, len(requests), run.diagnostics.attempts), ("fallback", 1, 1))
        self.assertEqual(run.diagnostics.fallback_reason, "provider_truncated")
        self.assertTrue(score(case, run)["correct"])

    def test_thought_parts_are_left_out_of_the_proposal(self):
        case = self.fixtures[0]
        wire = envelope(answer(case))
        parts = wire["candidates"][0]["content"]["parts"]
        expected = parts[0]["text"]
        parts.insert(0, {"text": "Considering " + CANARY, "thought": True})
        parts.append({"text": "Finished " + CANARY, "thought": True})
        context = ProviderContext("1.8.0", "1.3.2", RenameArg.model_validate(case.action), (), ("OneHotEncoder",), 0)
        with patch("devresolve_server.generation_provider.build_opener", return_value=OfflineTransport(wire)):
            self.assertEqual(GeminiProvider(CANARY, GEMINI_MODEL).propose(context, 1), expected)
        run, requests = self.run_wire(case, wire, wire)
        self.assertEqual((run.response.mode, len(requests)), ("hosted", 1))
        self.assertTrue(score(case, run)["correct"])
        self.assertNotIn(CANARY, run.response.model_dump_json())

    def test_transient_failure_recovery_and_retry_ceiling(self):
        case = self.fixtures[0]
        run, requests = self.run_wire(case, http_failure(503), envelope(answer(case)))
        self.assertEqual((run.response.mode, len(requests)), ("hosted", 2))
        run, requests = self.run_wire(case, http_failure(503), http_failure(503))
        self.assertEqual((run.response.mode, len(requests)), ("fallback", 2))
        self.assertEqual(run.diagnostics.fallback_reason, "provider_transient_error")

    def test_usage_observer_only_receives_safe_metadata(self):
        case = self.fixtures[0]
        wire = envelope(answer(case))
        wire.update(usageMetadata={"promptTokenCount": 300, "candidatesTokenCount": 50,
                                   "totalTokenCount": 350, "thoughtsTokenCount": CANARY}, modelVersion=GEMINI_MODEL)
        usage = []
        provider = GeminiProvider(CANARY, GEMINI_MODEL, on_usage=usage.append)
        context = ProviderContext("1.8.0", "1.3.2", RenameArg.model_validate(case.action), (), ("OneHotEncoder",), 0)
        with patch("devresolve_server.generation_provider.build_opener", return_value=OfflineTransport(wire)):
            provider.propose(context, 1)
        self.assertEqual(usage, [{"promptTokenCount": 300, "candidatesTokenCount": 50,
                                  "totalTokenCount": 350, "modelVersion": GEMINI_MODEL}])

    def test_wrong_citation_action_and_version_rejected(self):
        encoder, rmse = self.fixtures[0], self.fixtures[2]
        for case, change in ((encoder, {"evidence_ids": ["invented"]}),
                             (encoder, {"evidence_ids": ["sklearn-1.3.2-OneHotEncoder-signature"]}),
                             (encoder, {"target": "1.3.2"}),
                             (encoder, {"action": {**encoder.action, "value": True}}),
                             (rmse, {"action": {"kind": "explain", "symbol": "mean_squared_error", "drop": ["squared"]}})):
            with self.subTest(case=case.id, field=next(iter(change))):
                invalid = answer(case)
                invalid["proposal"].update(change)
                run, requests = self.run_wire(case, envelope(invalid), envelope(invalid))
                self.assertEqual((run.response.mode, len(requests)), ("fallback", 2))
                self.assertEqual(run.diagnostics.proposal_outcomes, ("proposal_rejected", "proposal_rejected"))
                self.assertTrue(score(case, run)["correct"])

    def test_model_selected_tool_and_repeated_tool_denial(self):
        case = self.fixtures[-1]
        lookup = envelope({"proposal": case.lookup})
        run, requests = self.run_wire(case, lookup, envelope(answer(case)), strategy="adaptive", retrieve=initial_retrieval(case))
        self.assertEqual((run.response.mode, len(requests), run.response.tool_calls), ("hosted", 2, 1))
        self.assertTrue(score(case, run)["correct"])
        run, requests = self.run_wire(case, lookup, lookup, strategy="adaptive", retrieve=initial_retrieval(case))
        self.assertEqual((run.response.mode, len(requests), run.response.tool_calls), ("fallback", 2, 1))
        self.assertTrue(score(case, run)["correct"])

    def test_keyless_and_mock_http_privacy(self):
        case = self.fixtures[0]
        with patch("devresolve_server.generation_provider.build_opener", side_effect=AssertionError("unexpected network")) as opener:
            service = InvestigationService.from_environment(self.index, env={**HOSTED, "MODEL_MODE": "local"})
            self.assertEqual(service.run(InvestigationInput(**case.input)).response.mode, "local")
            opener.assert_not_called()
        transport = OfflineTransport(http_failure(401))
        with patch.dict("os.environ", HOSTED, clear=True), patch("devresolve_server.generation_provider.build_opener", return_value=transport):
            with TestClient(create_app(ApiSettings(index=self.index))) as client:
                with self.assertLogs("devresolve_server.investigation", level="INFO") as logs:
                    response = client.post("/v1/investigations", json=case.input)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["mode"], "fallback")
        self.assertNotIn(CANARY, response.text)
        self.assertNotIn(CANARY, "\n".join(logs.output))
        self.assertEqual(len(transport.requests), 1)
