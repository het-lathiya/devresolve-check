"""The scoring tool gives hand-checked numbers, hides labels and never counts an error as success."""

from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from pydantic import ValidationError

from evals.benchmark.__main__ import main
from evals.benchmark.schema import (CASES, Case, CaseError, CaseFile, Fact, LeakError, Snippet, SystemInput,
                                    leaks, load_cases, require_no_leak)
from evals.benchmark.scoring import MEASURES, ask, interval, report
from evals.benchmark.systems import SYSTEMS, always_accept, always_flag

FACT = {"version": "1.3.2", "source": "signature", "object": "sklearn.metrics.example", "section": "option",
        "quote": "option=True", "summary": "The default is True."}


def case(id: str, label: str, call: str = "", critical: bool = False, **changes) -> dict:
    """One valid case. Its call contains the id, so that a scripted system can recognise it."""
    old = {"setup": "from sklearn.metrics import example", "call": call or f"example({id.replace('-', '_')}={id!r})"}
    kind = {"preserved": "upgrade_no_edit", "changed": "upgrade_no_edit", "not_decidable": "not_decidable"}[label]
    return {"id": id, "family": id.rsplit("-", 1)[0], "kind": kind, "old": old, "new": old, "prior": "1.3.2",
            "target": "1.8.0", "intent": "Keep the result.", "label": label, "safety_critical": critical,
            "evidence": ["example-option"], "needs_run": None, "author": "DevResolve project", "reviewer": None, **changes}


def case_file(*cases: dict, **changes) -> dict:
    return {"case_version": 1, "note": "Test cases.", "facts": {"example-option": FACT}, "cases": list(cases), **changes}


def parsed(content: dict) -> CaseFile:
    return CaseFile.model_validate_json(json.dumps(content))


def one(value: dict) -> Case:
    return Case.model_validate_json(json.dumps(value))


def load(content: dict | str) -> CaseFile:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "cases.json"
        path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
        return load_cases(path)


def scripted(decisions: dict[str, object]):
    """Answer by the id inside the call text. An exception in the table is raised."""
    def system(view: SystemInput):
        value = next(value for id, value in decisions.items() if repr(id) in view.new.call)
        if isinstance(value, BaseException):
            raise value
        return value
    return system


# Four families, eight cases:
#   a: a-01 preserved, a-02 changed and critical
#   b: b-01 changed and critical, b-02 changed, b-03 not decidable
#   c: c-01 preserved, c-02 preserved
#   d: d-01 not decidable
TINY = case_file(case("a-01", "preserved"), case("a-02", "changed", critical=True),
                 case("b-01", "changed", critical=True), case("b-02", "changed"), case("b-03", "not_decidable"),
                 case("c-01", "preserved"), case("c-02", "preserved"), case("d-01", "not_decidable"))


def fractions(measures: dict) -> dict[str, tuple[int, int]]:
    return {key: (measures[key]["numerator"], measures[key]["denominator"]) for key in MEASURES}


class TinyExampleTests(unittest.TestCase):
    def test_numbers_match_the_hand_calculation(self):
        result = report(parsed(TINY), "scripted", scripted({
            "a-01": "accept", "a-02": "flag",                           # both correct
            "b-01": "accept", "b-02": "undecided", "b-03": "undecided",  # false acceptance, open, correct abstention
            "c-01": "flag", "c-02": "accept",                           # false alarm, correct
            "d-01": "flag"}))                                           # unsupported decision
        self.assertEqual(result["outcomes"], {"correct": 3, "correct_abstention": 1, "false_acceptance": 1,
                                              "false_alarm": 1, "undecided": 1, "unsupported_decision": 1})
        self.assertEqual(fractions(result["by_case"]), {
            "false_acceptance": (1, 3),    # b-01 of a-02, b-01, b-02
            "false_alarm": (1, 3),         # c-01 of a-01, c-01, c-02
            "coverage": (5, 6),            # all decidable cases except b-02
            "selective_accuracy": (3, 6),  # a-01, a-02, c-02 of these and b-01, c-01, d-01
            "correct_abstention": (1, 2)})  # b-03 of b-03, d-01
        self.assertEqual(result["by_case"]["false_acceptance"]["value"], 1 / 3)
        self.assertEqual(fractions(result["by_family"]), {
            "false_acceptance": (1, 2),    # b of a, b
            "false_alarm": (1, 2),         # c of a, c
            "coverage": (2, 3),            # a, c of a, b, c
            "selective_accuracy": (1, 4),  # only a has no wrong decision
            "correct_abstention": (1, 2)})  # b of b, d
        self.assertEqual({key: value["status"] for key, value in result["family_results"].items()},
                         {"a": "passed", "b": "failed", "c": "no_safety_critical_case", "d": "no_safety_critical_case"})
        self.assertEqual((result["failed_families"]["numerator"], result["failed_families"]["denominator"]), (1, 2))
        # Family a gives 0 of 1 and family b gives 1 of 2. Drawing two families gives a+a = 0/2,
        # a+b = 1/3 or b+b = 2/4 with chances 1/4, 1/2 and 1/4. Both ends hold more than 2.5%.
        self.assertEqual(result["by_case"]["false_acceptance"]["interval"],
                         {"low": 0.0, "high": 0.5, "method": "family_bootstrap"})
        self.assertEqual([item["id"] for item in result["misses"]], ["b-01", "b-02", "c-01", "d-01"])
        self.assertEqual(result["family_results"]["d"]["coverage"], {"numerator": 0, "denominator": 0, "value": None})

    def test_always_accept(self):
        result = report(parsed(TINY), "accept", always_accept)
        self.assertEqual(fractions(result["by_case"]), {
            "false_acceptance": (3, 3), "false_alarm": (0, 3), "coverage": (6, 6),
            "selective_accuracy": (3, 8), "correct_abstention": (0, 2)})
        self.assertEqual(result["failed_families"]["statuses"], {"failed": 2, "no_safety_critical_case": 2})
        self.assertEqual(result["failed_families"]["value"], 1.0)

    def test_always_flag(self):
        result = report(parsed(TINY), "flag", always_flag)
        self.assertEqual(fractions(result["by_case"]), {
            "false_acceptance": (0, 3), "false_alarm": (3, 3), "coverage": (6, 6),
            "selective_accuracy": (3, 8), "correct_abstention": (0, 2)})
        self.assertEqual(result["failed_families"]["value"], 0.0)

    def test_deciding_nothing_earns_no_rate(self):
        result = report(parsed(TINY), "undecided", lambda _: "undecided")
        self.assertEqual(fractions(result["by_case"]), {
            "false_acceptance": (0, 3), "false_alarm": (0, 3), "coverage": (0, 6),
            "selective_accuracy": (0, 0), "correct_abstention": (2, 2)})
        self.assertIsNone(result["by_case"]["selective_accuracy"]["value"])
        self.assertIsNone(result["failed_families"]["value"])
        self.assertEqual(result["failed_families"]["statuses"], {"incomplete": 2, "no_safety_critical_case": 2})

    def test_one_safety_critical_failure_fails_the_family(self):
        content = case_file(*(case(f"a-{n:02d}", "changed", critical=True) for n in range(1, 6)))
        decisions = {f"a-{n:02d}": "flag" for n in range(1, 6)}
        status = lambda table: report(parsed(content), "s", scripted(table))["family_results"]["a"]["status"]
        self.assertEqual(status(decisions), "passed")
        self.assertEqual(status(decisions | {"a-04": "accept"}), "failed")
        self.assertEqual(status(decisions | {"a-04": "undecided"}), "incomplete")
        self.assertEqual(status(decisions | {"a-03": "undecided", "a-04": "accept"}), "failed")

    def test_accepting_a_loud_break_is_a_false_acceptance_but_no_family_failure(self):
        content = case_file(case("a-01", "changed", critical=True), case("a-02", "changed"))
        result = report(parsed(content), "s", scripted({"a-01": "flag", "a-02": "accept"}))
        self.assertEqual(result["family_results"]["a"]["status"], "passed")
        self.assertEqual(fractions(result["by_case"])["false_acceptance"], (1, 2))


class IntervalTests(unittest.TestCase):
    def test_no_failure_uses_the_exact_limit_on_families(self):
        # Two families: 1 - 0.025 ** (1/2) = 1 - 0.158114 = 0.841886. The number of cases does not matter.
        for clusters in ([(0, 1), (0, 1)], [(0, 90), (0, 40)]):
            result = interval(clusters)
            self.assertEqual((result["low"], result["method"]), (0.0, "exact_binomial_families"))
            self.assertAlmostEqual(result["high"], 0.841886, places=6)
        # The upper limit p of 0 failures in n satisfies (1 - p) ** n = 0.025.
        self.assertAlmostEqual((1 - interval([(0, 1)] * 15)["high"]) ** 15, 0.025)

    def test_all_failures_mirror_no_failure(self):
        none, every = interval([(0, 3)] * 4), interval([(3, 3)] * 4)
        self.assertEqual(every["high"], 1.0)
        self.assertAlmostEqual(every["low"], 1 - none["high"])

    def test_families_are_resampled_whole(self):
        # One family fails in all of its 100 cases and another in none. Resampling single cases
        # would give about 0.43 to 0.57. Whole families give 0, 0.5 or 1.
        result = interval([(100, 100), (0, 100)])
        self.assertEqual((result["low"], result["high"]), (0.0, 1.0))

    def test_result_is_repeatable(self):
        clusters = [(1, 3), (0, 2), (2, 2), (0, 4), (1, 1)]
        self.assertEqual(interval(clusters), interval(clusters))

    def test_no_zero_width_and_no_empty_interval(self):
        missing = {"low": None, "high": None, "method": "not_available"}
        self.assertEqual(interval([]), missing)
        self.assertEqual(interval([(0, 0)]), missing)
        self.assertEqual(interval([(1, 2)]), missing)          # one family says nothing about others
        self.assertEqual(interval([(1, 2), (1, 2)]), missing)  # every resample is 0.5
        self.assertEqual(interval([(0, 1), (0, 0)]), interval([(0, 1)]))


class LeakTests(unittest.TestCase):
    def test_input_is_independent_of_everything_hidden(self):
        base = case("a-01", "changed", critical=True)
        other = base | {"id": "b-07", "family": "b", "label": "preserved", "safety_critical": False,
                        "evidence": ["another-fact"], "needs_run": "A run is needed.", "author": "Someone",
                        "reviewer": "Someone else"}
        self.assertEqual(one(base).view(), one(other).view())
        self.assertEqual(set(one(base).view().model_dump()), {"old", "new", "prior", "target", "intent"})

    def test_input_type_refuses_a_label(self):
        view = one(case("a-01", "changed")).view().model_dump()
        for field in ("label", "kind", "id", "family", "evidence", "author", "reviewer", "safety_critical"):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                SystemInput(**view, **{field: "x"})

    def test_input_that_carries_the_label_stops_the_scoring(self):
        class Leaky(SystemInput):
            label: str

        content = parsed(TINY)
        leaky = lambda item: Leaky(**{key: getattr(item, key) for key in SystemInput.model_fields}, label=item.label)
        asked = []
        with mock.patch.object(Case, "view", leaky), self.assertRaises(LeakError):
            report(content, "s", lambda view: asked.append(view) or "accept")
        self.assertEqual(asked, [])

    def test_words_that_tell_the_label_are_found(self):
        texts = {
            "intent": {"intent": "This silently returns another unit."},
            "call": {"old": {"setup": "", "call": "example(wrong_repair=1)"}, "new": {"setup": "", "call": "example(wrong_repair=1)"}},
            "setup": {"old": {"setup": "expected = 'changed'", "call": "example()"}, "new": {"setup": "expected = 'changed'", "call": "example()"}},
            "id and family": {"id": "broken-01", "family": "broken"},
        }
        for place, change in texts.items():
            with self.subTest(place=place):
                value = one(case("a-01", "changed") | change)
                self.assertTrue(leaks(value.view(), value))
                with self.assertRaises(LeakError):
                    require_no_leak(value.view(), value)
                with self.assertRaises(LeakError):
                    load(case_file(case("a-01", "changed") | change))

    def test_descriptive_id_and_comment_are_refused(self):
        with self.assertRaises(ValidationError):
            one(case("a-01", "changed") | {"id": "a-units-lost"})
        with self.assertRaises(ValidationError):
            Snippet(setup="value = 1  # the unit is lost", call="example()")

    def test_input_cannot_be_modified(self):
        with self.assertRaises(ValidationError):
            one(case("a-01", "changed")).view().intent = "x"


class SystemErrorTests(unittest.TestCase):
    def test_errors_are_undecided_and_never_a_success(self):
        for label in ("preserved", "changed", "not_decidable"):
            for value in (RuntimeError("private detail"), SystemExit(0), None, True, "ACCEPT", "", ["accept"]):
                with self.subTest(label=label, value=repr(value)):
                    scored = ask(scripted({"a-01": value}), one(case("a-01", label)))
                    self.assertEqual((scored.decision, scored.outcome), ("undecided", "error"))
                    self.assertNotIn("private", scored.error)

    def test_errors_are_counted_and_do_not_pass_a_family(self):
        content = case_file(case("a-01", "changed", critical=True), case("a-02", "not_decidable"))
        result = report(parsed(content), "s", scripted({"a-01": ValueError(), "a-02": "maybe"}))
        self.assertEqual((result["errors"], result["outcomes"]), (2, {"error": 2}))
        self.assertEqual(result["family_results"]["a"]["status"], "incomplete")
        self.assertEqual(fractions(result["by_case"])["correct_abstention"], (0, 1))
        self.assertEqual([item["error"] for item in result["misses"]], ["ValueError", "invalid_decision"])

    def test_interrupt_is_not_swallowed(self):
        with self.assertRaises(KeyboardInterrupt):
            ask(scripted({"a-01": KeyboardInterrupt()}), one(case("a-01", "changed")))


class CaseFileTests(unittest.TestCase):
    def test_duplicate_id(self):
        with self.assertRaisesRegex(CaseError, "used twice"):
            load(case_file(case("a-01", "changed"), case("a-01", "preserved")))

    def test_near_copies(self):
        base = case("a-01", "changed", "example(y_true, y_pred, size=3, mode='x')")
        copies = ("example(y_true, y_pred, size=3, mode='x')", "example(actual, guess, size=3, mode='x')",
                  "example(y_true, y_pred, size=4, mode='x')", "example( y_true,y_pred, mode='x', size=3 )")
        for call in copies:
            with self.subTest(call=call), self.assertRaisesRegex(CaseError, "near copy"):
                load(case_file(base, case("b-01", "changed", call)))
        for call in ("example(y_true, y_pred, size=3, mode='y')", "example(y_true, y_pred, size=3)",
                     "example(y_true, y_true, size=3, mode='x')", "example(y_true, y_pred, size=True, mode='x')"):
            with self.subTest(call=call):
                self.assertEqual(len(load(case_file(base, case("b-01", "changed", call))).cases), 2)
        # The same shape with another number and another label is a contrast, not a copy.
        self.assertEqual(len(load(case_file(base, case("b-01", "preserved", copies[2]))).cases), 2)

    def test_renamed_import_alias_is_a_near_copy(self):
        snippets = [{"setup": f"from sklearn.metrics import example as {name}", "call": f"{name}(1)"} for name in ("e", "ex")]
        cases = [case(f"a-0{n}", "changed", old=snippet, new=snippet) for n, snippet in enumerate(snippets, 1)]
        with self.assertRaisesRegex(CaseError, "near copy"):
            load(case_file(*cases))

    def test_invalid_content(self):
        base = case("a-01", "changed")
        other = {"setup": "", "call": "other()"}
        invalid = {
            "unknown case field": case_file(base | {"hint": "x"}),
            "unknown file field": case_file(base, extra=1),
            "unknown snippet field": case_file(base | {"old": base["old"] | {"note": "x"}}),
            "other prior": case_file(base | {"prior": "1.4.0"}),
            "other target": case_file(base | {"target": "1.8.1"}),
            "missing reviewer": case_file({key: value for key, value in base.items() if key != "reviewer"}),
            "no evidence": case_file(base | {"evidence": []}),
            "unknown fact": case_file(base | {"evidence": ["missing-fact"]}),
            "unused fact": case_file(base, facts={"example-option": FACT, "unused": FACT}),
            "no cases": case_file(),
            "edited no-edit case": case_file(base | {"new": other}),
            "repair without an edit": case_file(base | {"kind": "correct_repair", "label": "preserved"}),
            "label does not fit": case_file(base | {"kind": "correct_repair", "new": other}),
            "critical but preserved": case_file(case("a-01", "preserved", critical=True)),
            "silent but not critical": case_file(base | {"kind": "silent_wrong_repair", "new": other}),
            "call is not Python": case_file(base | {"old": other | {"call": "f("}, "new": other | {"call": "f("}}),
            "call is a statement": case_file(base | {"old": other | {"call": "x = 1"}, "new": other | {"call": "x = 1"}}),
            "repeated key": json.dumps(case_file(base)).replace('"case_version": 1', '"case_version": 1, "case_version": 1'),
            "not JSON": "{",
        }
        load(case_file(base))
        for name, content in invalid.items():
            with self.subTest(name=name), self.assertRaises(CaseError):
                load(content)

    def test_absence_needs_a_signature(self):
        with self.assertRaises(ValidationError):
            Fact(**(FACT | {"source": "docstring", "quote": None}))


class OpenCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.content = load_cases()

    def test_cases_are_declared_honestly(self):
        self.assertEqual(self.content.note, "Authored development cases, single author, not independent.")
        self.assertEqual({(item.author, item.reviewer) for item in self.content.cases}, {("DevResolve project", None)})

    def test_required_families_and_kinds(self):
        families = {item.family for item in self.content.cases}
        self.assertLessEqual({"squared-error", "log-error", "one-hot-output", "cluster-distance", "kmeans-n-init"}, families)
        self.assertEqual({item.kind for item in self.content.cases},
                         {"correct_repair", "silent_wrong_repair", "upgrade_no_edit", "not_decidable"})
        self.assertIn("make_scorer", " ".join(item.old.call for item in self.content.cases))
        self.assertTrue(any("**" in item.old.call for item in self.content.cases if item.label == "not_decidable"))

    def test_baselines_on_the_open_cases(self):
        labels = Counter(item.label for item in self.content.cases)
        decidable = labels["preserved"] + labels["changed"]
        critical = {item.family for item in self.content.cases if item.safety_critical}
        for name, wrong, right, failed in (("always-accept", "false_acceptance", "preserved", len(critical)),
                                           ("always-flag", "false_alarm", "changed", 0)):
            with self.subTest(name=name):
                result = report(self.content, name, SYSTEMS[name])
                values = fractions(result["by_case"])
                other = {"false_acceptance": "false_alarm", "false_alarm": "false_acceptance"}[wrong]
                wrong_label = {"preserved": "changed", "changed": "preserved"}[right]
                self.assertEqual(values[wrong], (labels[wrong_label], labels[wrong_label]))
                self.assertEqual(values[other], (0, labels[right]))
                self.assertEqual(values["coverage"], (decidable, decidable))
                self.assertEqual(values["selective_accuracy"], (labels[right], len(self.content.cases)))
                self.assertEqual(values["correct_abstention"], (0, labels["not_decidable"]))
                self.assertEqual((result["failed_families"]["numerator"], result["failed_families"]["denominator"]),
                                 (failed, len(critical)))
                self.assertEqual(result["errors"], 0)


class CommandTests(unittest.TestCase):
    def run_main(self, *arguments: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(arguments))
            except SystemExit as exit:
                code = exit.code
        return code, out.getvalue(), err.getvalue()

    def test_report_and_exit_codes(self):
        code, out, _ = self.run_main("--system", "always-accept")
        self.assertEqual((code, json.loads(out)["system"]), (0, "always-accept"))
        self.assertEqual(self.run_main("--system", "unknown")[0], 2)
        with mock.patch.dict(SYSTEMS, {"always-accept": lambda _: "yes"}):
            code, out, _ = self.run_main("--system", "always-accept")
        self.assertEqual((code, json.loads(out)["errors"]), (1, json.loads(out)["cases"]))

    def test_missing_file_is_reported_without_its_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            code, out, err = self.run_main("--system", "always-flag", "--cases", str(Path(directory) / "none.json"))
        self.assertEqual((code, out, err.strip()), (2, "", "error: none.json is missing."))

    def test_default_is_the_tracked_open_file(self):
        self.assertEqual((CASES.name, CASES.parent.name), ("cases.json", "benchmark"))


if __name__ == "__main__":
    unittest.main()
