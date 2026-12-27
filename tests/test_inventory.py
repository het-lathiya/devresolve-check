"""The comparison finds every planted change and nothing else. No environment is needed."""

import contextlib
import copy
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from devresolve.inventory import collector, environment
from devresolve.inventory.__main__ import CANDIDATES, main, write
from devresolve.inventory.compare import CHANGES, build, render
from devresolve.inventory.environment import InventoryError, collect, interpreter, parse
from devresolve.inventory.triage import EXPLAINED, PENDING, STATUSES, Triage, untriaged


def value(item):
    return {"type": "none"} if item is None else {"type": type(item).__name__, "value": item}


def parameter(name, default=None, position=None, required=False, kind=None):
    return {"name": name, "kind": kind or ("keyword_only" if position is None else "positional_or_keyword"),
            "position": position, "required": required, "default": None if required else value(default)}


def entry(*parameters, kind="function", aliases=(), deprecated=False, listed=True):
    sections = ["Summary", *(f"Parameters: {item['name']}" for item in parameters if isinstance(item, dict))]
    return {"kind": kind, "deprecated": deprecated, "sections": sections, "parameters": list(parameters), "problem": None,
            "aliases": list(aliases), "listed": listed}


def inventory(names, version="1.3.2", importable=None):
    return {"inventory_version": 1, "scikit_learn": version, "modules": ["sklearn", "sklearn.metrics"],
            "names": names, "importable": importable or {}, "errors": []}


BASE = {
    "sklearn.metrics.score": entry(parameter("y", position=0, required=True), parameter("squared", True)),
    "sklearn.cluster.Model": entry(parameter("n", 8, position=0), parameter("copy", False), kind="class"),
    "sklearn.cluster.Model.build": entry(parameter("data", position=0, required=True), kind="class_function",
                                         listed=False),
}


class CompareTests(unittest.TestCase):
    def compare(self, target, prior=BASE, prior_importable=None, target_importable=None, decisions=None):
        return build(inventory(prior, importable=prior_importable),
                     inventory(target, "1.8.0", target_importable), decisions)

    def ids(self, *arguments, **options):
        return [item["id"] for item in self.compare(*arguments, **options)["candidates"]]

    def changed(self):
        return copy.deepcopy(BASE)

    def test_same_content_has_no_change(self):
        document = self.compare(self.changed())
        self.assertEqual(document["candidates"], [])
        self.assertEqual(document["summary"]["candidates"], 0)
        self.assertEqual(document["summary"]["by_change"], dict.fromkeys(CHANGES, 0))

    def test_planted_parameter_and_default_changes(self):
        target = self.changed()
        target["sklearn.metrics.score"]["parameters"][1] = parameter("weights")
        target["sklearn.cluster.Model"]["parameters"][0]["default"] = value("auto")
        document = self.compare(target)
        self.assertEqual([item["id"] for item in document["candidates"]], [
            "default_changed:sklearn.cluster.Model:n", "parameter_removed:sklearn.metrics.score:squared",
            "parameter_added:sklearn.metrics.score:weights"])
        changed, removed, added = document["candidates"]
        self.assertEqual((changed["prior"]["default"], changed["target"]["default"]), (value(8), value("auto")))
        self.assertEqual((changed["prior"]["position"], removed["prior"]["position"]), (0, None))
        self.assertIsNone(removed["target"])
        self.assertIsNone(added["prior"])
        self.assertEqual((document["summary"]["candidates"], document["summary"]["names"]), (3, 2))

    def test_default_types_are_not_mixed(self):
        for old, new in ((True, 1), (1, 1.0), (None, "none"), ("1", 1)):
            with self.subTest(old=old, new=new):
                prior, target = self.changed(), self.changed()
                prior["sklearn.cluster.Model"]["parameters"][1]["default"] = value(old)
                target["sklearn.cluster.Model"]["parameters"][1]["default"] = value(new)
                self.assertEqual(self.ids(target, prior=prior), ["default_changed:sklearn.cluster.Model:copy"])

    def test_required_parameter_that_gains_a_default(self):
        target = self.changed()
        target["sklearn.metrics.score"]["parameters"][0] = parameter("y", None, position=0)
        self.assertEqual(self.ids(target), ["default_changed:sklearn.metrics.score:y"])

    def test_kind_and_position_are_separate_changes(self):
        target = self.changed()
        target["sklearn.metrics.score"]["parameters"] = [
            parameter("first", position=0), parameter("y", position=1, required=True),
            parameter("squared", True, position=2)]
        self.assertEqual(self.ids(target), ["parameter_added:sklearn.metrics.score:first",
                                            "kind_changed:sklearn.metrics.score:squared",
                                            "position_changed:sklearn.metrics.score:y"])

    def test_whole_names_do_not_repeat_their_parameters_or_functions(self):
        target = self.changed()
        del target["sklearn.cluster.Model"], target["sklearn.cluster.Model.build"]
        target["sklearn.cluster.Other"] = entry(parameter("n", 8), kind="class")
        self.assertEqual(self.ids(target), ["name_removed:sklearn.cluster.Model", "name_added:sklearn.cluster.Other"])

    def test_class_function_alone_is_removed(self):
        target = self.changed()
        del target["sklearn.cluster.Model.build"]
        self.assertEqual(self.ids(target), ["name_removed:sklearn.cluster.Model.build"])

    def test_name_that_is_only_importable_is_compared_not_removed(self):
        target = self.changed()
        moved = target.pop("sklearn.metrics.score")
        moved["parameters"].pop()
        document = self.compare(target, target_importable={"sklearn.metrics.score": moved})
        self.assertEqual([item["id"] for item in document["candidates"]],
                         ["parameter_removed:sklearn.metrics.score:squared"])
        self.assertEqual(document["listing_changes"], {"only_prior": ["sklearn.metrics.score"], "only_target": []})

    def test_aliases_are_one_object(self):
        prior = {"sklearn.metrics.score": entry(parameter("a", 1), aliases=["sklearn.metrics.cluster.score"])}
        target = {"sklearn.metrics.cluster.score": entry(parameter("a", 2), aliases=["sklearn.metrics.pairwise.score"])}
        document = self.compare(target, prior=prior)
        self.assertEqual([item["id"] for item in document["candidates"]], [
            "default_changed:sklearn.metrics.cluster.score:a", "alias_added:sklearn.metrics.pairwise.score",
            "alias_removed:sklearn.metrics.score"])
        self.assertEqual(document["candidates"][2]["aliases"], ["sklearn.metrics.cluster.score"])

    def test_new_deprecation_is_reported(self):
        target = self.changed()
        target["sklearn.metrics.score"]["deprecated"] = True
        self.assertEqual(self.ids(target), ["name_deprecated:sklearn.metrics.score"])

    def test_missing_signature_is_listed_not_guessed(self):
        prior = self.changed()
        prior["sklearn.metrics.score"].update(parameters=None, problem="ValueError")
        document = self.compare(self.changed(), prior=prior)
        self.assertEqual(document["candidates"], [])
        self.assertEqual(document["not_compared"],
                         [{"symbol": "sklearn.metrics.score", "reason": "no_signature_in_1.3.2"}])

    def test_import_errors_and_modules_are_kept(self):
        target = inventory(self.changed(), "1.8.0")
        target["errors"] = [{"name": "sklearn.extra", "error": "ImportError"}]
        target["modules"].append("sklearn.frozen")
        document = build(inventory(BASE), target)
        self.assertEqual(document["import_errors"], {"prior": [], "target": target["errors"]})
        self.assertEqual(document["modules"], {"added": ["sklearn.frozen"], "removed": []})

    def test_input_order_does_not_change_the_output(self):
        target = self.changed()
        target["sklearn.metrics.score"]["parameters"].pop()
        target["sklearn.cluster.Model"]["parameters"].pop()
        turned = dict(reversed(target.items()))
        self.assertEqual(render(self.compare(target)), render(self.compare(turned)))
        self.assertNotIn(b"\r", render(self.compare(target)))


class TriageTests(unittest.TestCase):
    """A decision needs its evidence, and the evidence has to exist in the compared versions."""

    KEY = "parameter_removed:sklearn.metrics.score:squared"

    def setUp(self):
        self.target = copy.deepcopy(BASE)
        self.target["sklearn.metrics.score"]["parameters"].pop()
        self.target["sklearn.metrics.score"]["sections"].remove("Parameters: squared")
        self.decision = {
            "status": "breaks", "reason": "The parameter is gone.",
            "conditions": ({"parameter": "squared", "state": "present"},),
            "evidence": (self.cite("1.3.2", "docstring", "Parameters: squared"),
                         self.cite("1.8.0", "signature", "Signature")),
            "old_behaviour": "squared chooses the unit.", "new_behaviour": "A call with squared fails.",
            "action": "Remove squared.", "replacement": None}

    @staticmethod
    def cite(version, source, section, symbol="sklearn.metrics.score"):
        return {"version": version, "source": source, "object": symbol, "section": section, "summary": "A short fact."}

    def build(self, decisions):
        return build(inventory(BASE), inventory(self.target, "1.8.0"), decisions)

    def refused(self, message, **changes):
        with self.assertRaises(InventoryError) as caught:
            self.build({self.KEY: {**self.decision, **changes}})
        self.assertIn(message, str(caught.exception))

    def test_decision_is_attached_and_counted(self):
        document = self.build({self.KEY: self.decision})
        triage = document["candidates"][0]["triage"]
        self.assertEqual(triage["status"], "breaks")
        self.assertEqual(triage["conditions"], [{"parameter": "squared", "state": "present"}])
        self.assertEqual(document["summary"]["by_triage"], {**dict.fromkeys(STATUSES, 0), "breaks": 1})

    def test_candidate_without_a_decision_stays_untriaged(self):
        triage = self.build({})["candidates"][0]["triage"]
        self.assertEqual(triage, untriaged())
        self.assertEqual((triage["status"], triage["reason"], triage["evidence"]), ("untriaged", PENDING, []))

    def test_explained_status_needs_evidence_and_both_behaviours(self):
        for status in sorted(EXPLAINED):
            for missing in ({"evidence": ()}, {"old_behaviour": None}, {"new_behaviour": None}):
                with self.subTest(status=status, missing=missing):
                    self.refused("needs evidence and both behaviours", status=status, **missing)
        for status in ("adds", "no_effect", "untriaged"):
            with self.subTest(status=status):
                self.build({self.KEY: {"status": status, "reason": "A stated reason."}})

    def test_malformed_decisions_are_refused(self):
        self.refused("status", status="safe")
        self.refused("reason", reason="")
        self.refused("blank", reason=" ")
        self.refused("reason", reason="x" * 601)
        self.refused("note", note="x")
        self.refused("local path", reason="See C:/Users/someone/file.")
        self.refused("equals condition", conditions=({"parameter": "squared", "state": "equals"},))
        self.refused("equals condition", conditions=({"parameter": "squared", "state": "absent", "value": 1},))
        self.refused("evidence.0.object", evidence=(self.cite("1.3.2", "docstring", "Summary", "numpy.array"),))

    def test_evidence_that_does_not_exist_is_refused(self):
        for wrong in (self.cite("1.8.0", "docstring", "Parameters: squared"), self.cite("1.3.2", "docstring", "Notes"),
                      self.cite("1.3.2", "signature", "Parameters: squared"),
                      self.cite("1.3.2", "signature", "Deprecation"), self.cite("1.8.0", "changelog", "Summary"),
                      self.cite("1.8.0", "docstring", "Summary", "sklearn.metrics.other"),
                      self.cite("1.8.0", "signature", "Public names", "sklearn.other")):
            with self.subTest(wrong=wrong):
                self.refused("which is not in", evidence=(wrong,))
        self.build({self.KEY: {**self.decision, "evidence": (
            self.cite("1.8.0", "signature", "Public names", "sklearn.metrics"),)}})

    def test_conditions_and_replacements_have_to_exist(self):
        self.refused("unknown parameter", conditions=({"parameter": "other", "state": "present"},))
        self.refused("names a replacement", replacement="squared")
        self.refused("names a replacement", replacement="sklearn.metrics.other")
        for valid in ("y", "sklearn.cluster.Model", self.KEY):
            with self.subTest(replacement=valid):
                self.build({self.KEY: {**self.decision, "replacement": valid}})

    def test_alternatives_are_exported_only_when_used(self):
        self.assertNotIn("alternatives", self.build({self.KEY: self.decision})["candidates"][0]["triage"])
        # 0 and 0.0 are different literals in a call, so they have to stay different sets.
        sets = (({"parameter": "y", "state": "absent"}, {"parameter": "squared", "state": "equals", "value": 0.0}),
                ({"parameter": "squared", "state": "equals", "value": 0},))
        triage = self.build({self.KEY: {**self.decision, "alternatives": sets}})["candidates"][0]["triage"]
        self.assertEqual(json.dumps(triage["alternatives"]), json.dumps(sets))
        self.assertEqual(triage["conditions"], [{"parameter": "squared", "state": "present"}])

    def test_alternatives_are_checked_like_conditions(self):
        valid = {"parameter": "squared", "state": "absent"}
        self.refused("unknown parameter", alternatives=((valid,), ({"parameter": "other", "state": "present"},)))
        self.refused("equals condition", alternatives=(({"parameter": "squared", "state": "equals"},),))
        self.refused("equals condition", alternatives=(({**valid, "value": 1},),))
        self.refused("alternatives.0", alternatives=((),))
        self.refused("alternatives.0", alternatives=((valid,) * 7,))
        self.refused("alternatives", alternatives=((valid,),) * 9)
        self.refused("Alternatives need conditions", conditions=(), alternatives=((valid,),))

    def test_decision_for_an_unknown_candidate_is_refused(self):
        with self.assertRaisesRegex(InventoryError, "no candidate"):
            self.build({"parameter_removed:sklearn.metrics.score:other": self.decision})


class CollectorTests(unittest.TestCase):
    """The collector is loaded without scikit-learn and reads small stand-in objects."""

    def test_compiled_class_method_is_a_class_function(self):
        class Compiled(dict):
            create = dict.__dict__["fromkeys"]

            def ordinary(self):
                """Needs an instance, so it is not listed."""

        Compiled.__module__ = "sklearn.example"
        self.assertNotIsInstance(Compiled.__dict__["create"], (classmethod, staticmethod))
        self.assertEqual([name for name, _ in collector.class_functions(Compiled)], ["create"])

    def test_deprecation_wrapper_does_not_hide_the_constructor(self):
        class Old:
            def __init__(self, size, *, copy=True):
                """Hold two parameters."""

        def wrapped(cls, *args, **kwargs):
            return object.__new__(cls)

        self.assertFalse(collector.is_deprecated(Old))
        wrapped.deprecated_original = Old.__new__
        Old.__new__ = wrapped
        self.assertTrue(collector.is_deprecated(Old))
        self.assertEqual(list(inspect.signature(Old).parameters), ["args", "kwargs"])
        found = collector.parameters_of(collector.signature_of(Old), {})
        self.assertEqual([(item["name"], item["position"], item["required"]) for item in found],
                         [("size", 0, True), ("copy", None, False)])
        # The newer version restores the signature itself, and that one is used as it is.
        Old.__signature__ = inspect.Signature([inspect.Parameter("other", inspect.Parameter.KEYWORD_ONLY)])
        self.assertEqual(list(collector.signature_of(Old).parameters), ["other"])

    def test_documented_sections(self):
        def documented(x, y, **extra):
            """Do something.

            Parameters
            ----------
            x, y : array
                Data. Note: a colon in the text is no parameter.
            **extra : dict
                More.

            Notes
            -----
            z : not a parameter
            """

        self.assertEqual(collector.sections_of(documented), [
            "Notes", "Parameters", "Parameters: extra", "Parameters: x", "Parameters: y", "Summary"])
        self.assertEqual(collector.sections_of(lambda: None), [])

    def test_defaults_are_described_without_addresses(self):
        for value, expected in ((True, {"type": "bool", "value": True}), (1, {"type": "int", "value": 1}),
                                (float("nan"), {"type": "float", "value": "nan"}), (None, {"type": "none"}),
                                (len, {"type": "function", "name": "builtins.len"}),
                                (object(), {"type": "object", "class": "object"}),
                                ((1, "a"), {"type": "tuple", "items": [{"type": "int", "value": 1},
                                                                       {"type": "str", "value": "a"}]})):
            with self.subTest(value=value):
                self.assertEqual(collector.describe(value, {}), expected)


class InventoryInputTests(unittest.TestCase):
    def refused(self, content, message):
        with self.assertRaises(InventoryError) as caught:
            parse(content if isinstance(content, bytes) else json.dumps(content).encode(), "1.3.2")
        self.assertIn(message, str(caught.exception))

    def test_malformed_inventories(self):
        good = inventory(BASE)
        parse(json.dumps(good).encode(), "1.3.2")
        self.refused(b"", "not valid JSON")
        self.refused(b"\xff", "not valid JSON")
        self.refused(b'{"a": NaN}', "not valid JSON")
        self.refused([], "not an object")
        self.refused({**good, "inventory_version": 2}, "unknown inventory version")
        self.refused({**good, "scikit_learn": "1.3.1"}, "does not hold scikit-learn 1.3.2")
        self.refused({**good, "modules": "sklearn"}, "modules")
        self.refused({**good, "errors": [{"name": "x"}]}, "errors")
        self.refused({**good, "names": {}}, "no public name")
        self.refused({**good, "names": {"sklearn.a": {"kind": "other"}}}, "no known kind")
        self.refused({**good, "names": {"sklearn.a": entry(aliases=["sklearn.b"]), "sklearn.b": entry()}}, "twice")
        self.refused({**good, "names": {"sklearn.a": entry(parameter("x"), parameter("x"))}}, "repeats")
        self.refused({**good, "names": {"sklearn.a": entry({"name": "x"})}}, "incomplete parameter")
        self.refused({**good, "names": {"sklearn.a": entry(3)}}, "unnamed parameter")

    def test_oversized_inventory(self):
        with mock.patch.object(environment, "MAX_BYTES", 10):
            self.refused(inventory(BASE), "too large")


class SubprocessTests(unittest.TestCase):
    """Failures of the collector process, provoked with small scripts and this interpreter."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def failure(self, script, timeout=60.0):
        path = self.root / "script.py"
        path.write_text(script, encoding="utf-8")
        with mock.patch.object(environment, "interpreter", return_value=Path(sys.executable)), \
                self.assertRaises(InventoryError) as caught:
            collect(self.root, "1.3.2", timeout, path)
        self.assertNotIn(str(self.root), str(caught.exception))
        self.assertNotIn(self.root.name, str(caught.exception))
        self.assertIsNone(caught.exception.__cause__)
        return str(caught.exception)

    def test_time_limit(self):
        self.assertIn("longer than 1 seconds", self.failure("import time\ntime.sleep(60)", timeout=1.0))

    def test_failing_process(self):
        self.assertIn("exit code 1 (ValueError)", self.failure("raise ValueError(__file__)"))
        self.assertIn("exit code 3.", self.failure("raise SystemExit(3)"))

    def test_output_that_is_not_an_inventory(self):
        self.assertIn("not valid JSON", self.failure("print(__file__)"))
        self.assertIn("not an object", self.failure("print([])"))

    def test_variables_are_not_inherited(self):
        with mock.patch.dict("os.environ", {"DEVRESOLVE_PROBE": "secret"}):
            self.assertIn("exit code 7", self.failure(
                "import os\nraise SystemExit(8 if 'DEVRESOLVE_PROBE' in os.environ else 7)"))

    def test_missing_environment(self):
        with self.assertRaisesRegex(InventoryError, "1.3.2 is missing") as caught:
            collect(self.root / "none", "1.3.2")
        self.assertNotIn(self.root.name, str(caught.exception))

    def test_interpreter_layouts(self):
        self.assertIsNone(interpreter(self.root))
        for parts in (("bin", "python"), ("Scripts", "python.exe")):
            path = self.root.joinpath(parts[0], *parts)
            path.parent.mkdir(parents=True)
            path.touch()
            self.assertEqual(interpreter(self.root / parts[0]), path)


class WriteTests(unittest.TestCase):
    def test_the_candidate_file_is_replaced_and_never_written_in_place(self):
        """The catalog can be built from this file while it is written."""
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(Path, "write_bytes", side_effect=AssertionError("written in place")):
            path = Path(folder) / "candidates.json"
            write(path, b"old")
            write(path, b"[]")
            self.assertEqual(path.read_bytes(), b"[]")
            self.assertEqual([item.name for item in path.parent.iterdir()], ["candidates.json"])


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.target = copy.deepcopy(BASE)
        self.target["sklearn.metrics.score"]["parameters"].pop()

    def run_command(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = main([str(item) for item in arguments])
        self.assertNotIn(self.root.name, output.getvalue() + errors.getvalue())
        return code, output.getvalue(), errors.getvalue()

    def test_collect_compare_and_check(self):
        candidates = self.root / "candidates.json"

        def fake(_, version, __):
            return inventory(BASE if version == "1.3.2" else self.target, version)

        with mock.patch("devresolve.inventory.__main__.collect", side_effect=fake), \
                mock.patch("devresolve.inventory.__main__.DECISIONS", {}):
            self.assertEqual(self.run_command("collect", "--inventories", self.root)[0], 0)
            self.assertEqual(self.run_command("compare", "--inventories", self.root, "--candidates", candidates)[0], 0)
            first = candidates.read_bytes()
            self.assertEqual(self.run_command("compare", "--inventories", self.root, "--candidates", candidates)[0], 0)
            self.assertEqual(candidates.read_bytes(), first)
            code, output, _ = self.run_command("check", "--candidates", candidates)
            self.assertEqual(code, 0)
            self.assertIn("byte-identical", output)
            candidates.write_bytes(first.replace(b"\n", b"\r\n"))
            code, output, _ = self.run_command("check", "--candidates", candidates)
            self.assertEqual(code, 0)
            self.assertIn("except line endings", output)
            for edited in (first.replace(b"squared", b"squares"), first + b"\n", first.replace(b'"names": 1', b'"names": 2')):
                self.assertNotEqual(edited, first)
                candidates.write_bytes(edited)
                self.assertEqual(self.run_command("check", "--candidates", candidates)[0], 1)

    def test_missing_files_and_environments(self):
        for arguments in (("compare", "--inventories", self.root, "--candidates", self.root / "c.json"),
                          ("collect", "--prior-env", self.root, "--inventories", self.root),
                          ("check", "--candidates", self.root / "c.json")):
            with self.subTest(command=arguments[0]):
                code, _, errors = self.run_command(*arguments)
                self.assertEqual(code, 2)
                self.assertIn("missing", errors)


class TrackedCandidateTests(unittest.TestCase):
    """The tracked file is complete and consistent, also on a computer without the environments."""

    @classmethod
    def setUpClass(cls):
        cls.content = CANDIDATES.read_bytes().replace(b"\r\n", b"\n")
        cls.document = json.loads(cls.content)
        cls.candidates = cls.document["candidates"]

    def test_format_and_summary(self):
        self.assertEqual(render(self.document), self.content)
        ids = [item["id"] for item in self.candidates]
        self.assertEqual(len(set(ids)), len(ids))
        summary = self.document["summary"]
        self.assertEqual(summary["candidates"], len(ids))
        self.assertEqual(summary["names"], len({item["symbol"] for item in self.candidates}))
        for key, counted in (("change", "by_change"), (None, "by_triage")):
            for name, number in summary[counted].items():
                self.assertEqual(number, sum((item[key] if key else item["triage"]["status"]) == name
                                             for item in self.candidates))
        self.assertEqual(set(summary["by_triage"]), set(STATUSES))
        self.assertTrue(all(item["triage"]["reason"] for item in self.candidates))

    def test_every_triage_is_valid_and_specific(self):
        ids = {item["id"] for item in self.candidates}
        for item in self.candidates:
            with self.subTest(candidate=item["id"]):
                triage = Triage.model_validate_json(json.dumps(item["triage"]))
                self.assertNotEqual(triage.reason, PENDING)
                self.assertTrue(triage.evidence or triage.status == "untriaged")
                if triage.replacement and ":" in triage.replacement:
                    self.assertIn(triage.replacement, ids)

    def test_known_decisions(self):
        """A few decisions that are easy to get wrong."""
        triage = {item["id"]: item["triage"] for item in self.candidates}
        for key, status, state in (
            ("default_changed:sklearn.cluster.KMeans:n_init", "changes_results", "absent"),
            ("default_changed:sklearn.calibration.CalibratedClassifierCV:ensemble", "no_effect", None),
            ("default_changed:sklearn.linear_model.BayesianRidge:max_iter", "breaks", "equals"),
            ("position_changed:sklearn.neural_network.MLPRegressor:activation", "breaks", "positional"),
            ("kind_changed:sklearn.metrics.RocCurveDisplay.from_predictions:y_pred", "warns", "keyword"),
            ("parameter_added:sklearn.manifold.MDS:init", "warns", "absent"),
        ):
            with self.subTest(candidate=key):
                self.assertEqual(triage[key]["status"], status)
                self.assertEqual(triage[key]["conditions"][0]["state"] if state else None, state)

    def test_conditions_name_only_the_affected_calls(self):
        """Every set of conditions, written as parameter=value, with a state in angle brackets."""
        def sets(key):
            triage = next(item["triage"] for item in self.candidates if item["id"] == key)
            return [", ".join(f"{one['parameter']}=" + (repr(one["value"]) if one["state"] == "equals"
                                                        else f"<{one['state']}>") for one in stated)
                    for stated in (triage["conditions"], *triage.get("alternatives", ()))]

        expected = {
            "parameter_added:sklearn.preprocessing.KBinsDiscretizer:quantile_method": [
                "quantile_method=<absent>, strategy=<absent>", "quantile_method=<absent>, strategy='quantile'"],
            "default_changed:sklearn.preprocessing.KBinsDiscretizer:subsample": [
                "subsample=<absent>, strategy='uniform'", "subsample=<absent>, strategy='kmeans'"],
            "default_changed:sklearn.svm.LinearSVC:dual": [
                "dual=<absent>, loss=<absent>, multi_class=<absent>", "dual=<absent>, loss=<absent>, multi_class='ovr'",
                "dual=<absent>, loss='squared_hinge', multi_class=<absent>",
                "dual=<absent>, loss='squared_hinge', multi_class='ovr'"],
            "default_changed:sklearn.svm.LinearSVR:dual": ["dual=<absent>, loss='squared_epsilon_insensitive'"],
        }
        for name in ("BernoulliNB", "CategoricalNB", "ComplementNB", "MultinomialNB"):
            expected[f"default_changed:sklearn.naive_bayes.{name}:force_alpha"] = [
                "force_alpha=<absent>, alpha=0.0", "force_alpha=<absent>, alpha=0"]
        for name in ("KMeans", "MiniBatchKMeans", "k_means"):
            expected[f"default_changed:sklearn.cluster.{name}:n_init"] = [
                "n_init=<absent>, init=<absent>", "n_init=<absent>, init='k-means++'"]
        for name in ("SGDClassifier", "SGDOneClassSVM"):
            expected[f"default_changed:sklearn.linear_model.{name}:eta0"] = ["eta0=0.0", "eta0=0"]
        for name in ("BaggingClassifier", "BaggingRegressor"):
            expected[f"default_changed:sklearn.ensemble.{name}:max_samples"] = [
                "max_samples=<absent>", "max_samples=<present>"]
        self.assertEqual({key: sets(key) for key in expected}, expected)

    def test_effect_that_depends_on_fit_is_stated(self):
        for name in ("BaggingClassifier", "BaggingRegressor"):
            triage = next(item["triage"] for item in self.candidates
                          if item["id"] == f"default_changed:sklearn.ensemble.{name}:max_samples")
            self.assertEqual(triage["status"], "changes_results")
            for text in (triage["old_behaviour"], triage["new_behaviour"]):
                self.assertIn("When fit receives sample_weight", text)

    def test_known_changes_are_present(self):
        ids = {item["id"] for item in self.candidates}
        self.assertLessEqual({"parameter_removed:sklearn.metrics.mean_squared_error:squared",
                              "parameter_removed:sklearn.preprocessing.OneHotEncoder:sparse",
                              "parameter_removed:sklearn.cluster.AgglomerativeClustering:affinity",
                              "default_changed:sklearn.cluster.KMeans:n_init",
                              "position_changed:sklearn.neural_network.MLPRegressor:hidden_layer_sizes"}, ids)

    def test_earlier_count_has_a_definition(self):
        """118 changes across 89 names: removals and changed defaults of names listed in __all__."""
        kinds = {"name_removed", "parameter_removed", "default_changed"}
        found = [item for item in self.candidates if item["listed"] and item["change"] in kinds]
        self.assertEqual((len(found), len({item["symbol"] for item in found})), (118, 89))


if __name__ == "__main__":
    unittest.main()
