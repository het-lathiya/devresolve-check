"""The comparison rules tell a change from relabelling, sign flips and seed variation."""

import copy
import json
import math
import random
import unittest

from devresolve.verifier.rules import DETERMINISTIC, PAIRED, compare, grouping, nested_equal
from devresolve.verifier.values import read_number, write_number

NAN = {"nonfinite": "nan"}
INF = {"nonfinite": "inf"}
MINUS_INF = {"nonfinite": "-inf"}


def scalar(value, kind="float64"):
    return {"kind": "scalar", "type": kind, "value": value}


def array(values, shape=None, container="ndarray", dtype="float64", **extra):
    return {"kind": "array", "container": container, "dtype": dtype, "shape": shape or [len(values)],
            "values": values, **extra}


def value(warnings=(), **observations):
    return {"outcome": "value", "observations": observations,
            "warnings": [{"category": category, "message": message} for category, message in warnings]}


def error(kind):
    return {"outcome": "error", "error": {"type": kind, "bases": [], "message": "x"}, "warnings": []}


def samples(values):
    return value(score={"kind": "samples", "values": values})


def deterministic(prior, target, **tolerance):
    return compare("deterministic", prior, target, {**DETERMINISTIC, **tolerance})


def paired(prior, target, **tolerance):
    return compare("paired-seeds", samples(prior), samples(target), {**PAIRED, **tolerance})


class NumberTests(unittest.TestCase):
    def test_typed_numbers_survive_json(self):
        for number in (1.5, 0.1 + 0.2, math.inf, -math.inf):
            self.assertEqual(read_number(json.loads(json.dumps(write_number(number), allow_nan=False))), number)
        self.assertTrue(math.isnan(read_number(write_number(math.nan))))
        with self.assertRaises(ValueError):
            read_number({"nonfinite": "huge"})

    def test_tolerance_boundary(self):
        self.assertEqual(deterministic(value(a=scalar(1.0)), value(a=scalar(1.0 + 5e-10)))["verdict"], "same_on_tested_inputs")
        found = deterministic(value(a=scalar(1.0)), value(a=scalar(1.0 + 5e-9)))
        self.assertEqual(found["verdict"], "behaviour_change")
        self.assertAlmostEqual(found["outputs"]["a"]["largest_absolute"], 5e-9)
        self.assertEqual(deterministic(value(a=scalar(0.0)), value(a=scalar(1e-13)))["verdict"], "same_on_tested_inputs")

    def test_nan_and_infinity(self):
        same = array([NAN, INF, MINUS_INF, 1.0])
        self.assertEqual(deterministic(value(a=same), value(a=copy.deepcopy(same)))["verdict"], "same_on_tested_inputs")
        for changed in ([1.0, INF, MINUS_INF, 1.0], [NAN, MINUS_INF, MINUS_INF, 1.0], [NAN, 1e308, MINUS_INF, 1.0],
                        [INF, NAN, MINUS_INF, 1.0]):
            with self.subTest(changed=changed):
                found = deterministic(value(a=same), value(a=array(changed)))
                self.assertEqual(found["verdict"], "behaviour_change")
                self.assertGreater(found["outputs"]["a"]["nonfinite_mismatches"], 0)
                json.dumps(found, allow_nan=False)

    def test_types_are_part_of_equality(self):
        for first, second in ((scalar(True, "bool"), scalar(1, "int")), (scalar(1, "int"), scalar(1.0, "float")),
                              (scalar(1.0, "float32"), scalar(1.0, "float")), (scalar("1", "str"), scalar(1, "int")),
                              (scalar(None, "NoneType"), scalar(0, "int"))):
            with self.subTest(first=first):
                self.assertEqual(deterministic(value(a=first), value(a=second))["verdict"], "behaviour_change")

    def test_float64_is_a_float(self):
        found = deterministic(value(a=scalar(1.5)), value(a=scalar(1.5, "float")))
        self.assertEqual(found["verdict"], "same_on_tested_inputs")
        self.assertEqual(found["outputs"]["a"]["type_note"], "float64 became float")


class StructureTests(unittest.TestCase):
    def test_container_dtype_and_shape(self):
        base = array([1.0, 2.0, 3.0, 4.0], [2, 2])
        for change in ({"container": "csr_matrix"}, {"dtype": "float32"}, {"shape": [4, 1]}):
            with self.subTest(change=change):
                found = deterministic(value(a=base), value(a={**base, **change}))
                self.assertEqual(found["verdict"], "behaviour_change")
                self.assertEqual(len(found["outputs"]["a"]["structure"]), 1)

    def test_equal_values_are_reported_beside_a_new_container(self):
        base = array([1.0, 0.0])
        found = deterministic(value(a=base), value(a={**base, "container": "csr_matrix"}))
        self.assertEqual(found["outputs"]["a"]["different"], 0)

    def test_missing_and_extra_outputs(self):
        self.assertEqual(deterministic(value(a=scalar(1.0)), value())["verdict"], "behaviour_change")
        self.assertEqual(deterministic(value(), value(a=scalar(1.0)))["verdict"], "behaviour_change")


class AlignmentTests(unittest.TestCase):
    def labels(self, *values):
        return value(labels=array(list(values), dtype="int64", align="grouping"))

    def test_swapped_labels_are_not_a_change(self):
        self.assertEqual(deterministic(self.labels(0, 0, 1, 1, 2), self.labels(2, 2, 0, 0, 1))["verdict"],
                         "same_after_alignment")
        self.assertEqual(deterministic(self.labels(0, 0, 1), self.labels(0, 0, 1))["verdict"], "same_on_tested_inputs")

    def test_a_moved_point_or_merged_cluster_is_a_change(self):
        for target in ((0, 1, 1, 1, 2), (0, 0, 1, 1, 1), (0, 0, 1, 2, 3)):
            with self.subTest(target=target):
                self.assertEqual(deterministic(self.labels(0, 0, 1, 1, 2), self.labels(*target))["verdict"], "behaviour_change")

    def test_noise_is_not_a_cluster_name(self):
        self.assertEqual(grouping([-1, 3, 3, -1, 0]), [-1, 0, 0, -1, 1])
        self.assertEqual(deterministic(self.labels(-1, 0, 0), self.labels(0, -1, -1))["verdict"], "behaviour_change")

    def test_labels_without_the_grouping_role_are_exact(self):
        self.assertEqual(deterministic(value(a=array([0, 1], dtype="int64")), value(a=array([1, 0], dtype="int64")))["verdict"],
                         "behaviour_change")

    def model(self, components, scores=None):
        found = {"components": array(components, [2, 2], align="sign-rows", link="axis")}
        if scores:
            found["scores"] = array(scores, [3, 2], align="sign-columns", link="axis")
        return value(**found)

    def test_flipped_signs_are_not_a_change(self):
        first = self.model([0.6, 0.8, 0.8, -0.6], [1.0, 2.0, -3.0, 0.5, 2.0, -2.5])
        second = self.model([0.6, 0.8, -0.8, 0.6], [1.0, -2.0, -3.0, -0.5, 2.0, 2.5])
        self.assertEqual(deterministic(first, second)["verdict"], "same_after_alignment")

    def test_linked_vectors_turn_together(self):
        first = self.model([0.6, 0.8, 0.8, -0.6], [1.0, 2.0, -3.0, 0.5, 2.0, -2.5])
        second = self.model([-0.6, -0.8, 0.8, -0.6], [1.0, 2.0, -3.0, 0.5, 2.0, -2.5])
        self.assertEqual(deterministic(first, second)["verdict"], "behaviour_change")

    def test_a_flip_does_not_hide_a_changed_value(self):
        self.assertEqual(deterministic(self.model([0.6, 0.8, 0.8, -0.6]), self.model([0.6, 0.8, -0.8, 0.61]))["verdict"],
                         "behaviour_change")

    def test_one_dimensional_vector_and_plain_coefficients(self):
        first, second = array([1.0, -2.0]), array([-1.0, 2.0])
        self.assertEqual(deterministic(value(a=first), value(a=second))["verdict"], "behaviour_change")
        self.assertEqual(deterministic(value(a={**first, "align": "sign-rows"}), value(a={**second, "align": "sign-rows"}))[
            "verdict"], "same_after_alignment")


class OutcomeTests(unittest.TestCase):
    def test_errors(self):
        good = value(a=scalar(1.0))
        for prior, target, verdict in ((good, error("TypeError"), "breaks"), (error("ValueError"), good, "behaviour_change"),
                                       (error("ValueError"), error("TypeError"), "behaviour_change"),
                                       (error("ValueError"), error("ValueError"), "same_on_tested_inputs")):
            with self.subTest(prior=prior, target=target):
                self.assertEqual(deterministic(prior, target)["verdict"], verdict)

    def test_unusable_sides_are_unresolved(self):
        good = value(a=scalar(1.0))
        for outcome in ("timeout", "crash", "fault"):
            for pair in ((good, {"outcome": outcome}), ({"outcome": outcome}, good), ({"outcome": outcome}, {"outcome": outcome})):
                with self.subTest(outcome=outcome, pair=pair):
                    found = deterministic(*pair)
                    self.assertEqual(found["verdict"], "unresolved")
                    self.assertTrue(found["reasons"])

    def test_different_data_is_unresolved(self):
        good = value(a=scalar(1.0))
        self.assertEqual(deterministic({**good, "data": "0" * 64}, {**good, "data": "1" * 64})["verdict"], "unresolved")

    def test_warnings(self):
        quiet, loud = value(a=scalar(1.0)), value([("FutureWarning", "x is deprecated")], a=scalar(1.0))
        self.assertEqual(deterministic(quiet, loud)["verdict"], "warns")
        found = deterministic(loud, quiet)
        self.assertEqual(found["verdict"], "same_on_tested_inputs")
        self.assertEqual(len(found["warnings_removed"]), 1)
        other = value([("FutureWarning", "y is deprecated")], a=scalar(1.0))
        self.assertEqual(deterministic(loud, other)["verdict"], "warns")

    def test_measured_values_in_a_warning_are_not_a_new_warning(self):
        first = value([("ConvergenceWarning", "gap 0.12")], a=scalar(1.0))
        second = value([("ConvergenceWarning", "gap 0.13 after more steps")], a=scalar(1.0))
        self.assertEqual(deterministic(first, second)["verdict"], "same_on_tested_inputs")

    def test_changed_output_outranks_a_warning(self):
        loud = value([("FutureWarning", "x")], a=scalar(2.0))
        found = deterministic(value(a=scalar(1.0)), loud)
        self.assertEqual(found["verdict"], "behaviour_change")
        self.assertEqual(len(found["warnings_added"]), 1)

    def test_default_is_blamed_only_when_stating_it_removes_the_difference(self):
        def side(result, control, default):
            return {**value(a=scalar(result)), "control": value(a=scalar(control)), "defaults": {"n": scalar(default, "str")}}
        self.assertEqual(deterministic(side(1.0, 1.0, "old"), side(2.0, 1.0, "new"))["verdict"], "changed_default")
        self.assertEqual(deterministic(side(1.0, 1.0, "old"), side(2.0, 3.0, "new"))["verdict"], "behaviour_change")
        self.assertEqual(deterministic(side(1.0, 1.0, "old"), side(2.0, 1.0, "old"))["verdict"], "behaviour_change")
        found = deterministic(side(1.0, 1.0, "old"), side(1.0, 1.0, "new"))
        self.assertEqual(found["verdict"], "same_on_tested_inputs")
        self.assertIn("n", found["defaults_changed"])

    def test_default_that_can_no_longer_be_stated(self):
        prior = {**value(a=scalar(1.0)), "control": value(a=scalar(1.0)), "defaults": {"n": scalar("old", "str")}}
        target = {**value(a=scalar(2.0)), "control": error("TypeError"), "defaults": {"n": {"kind": "absent"}}}
        self.assertEqual(deterministic(prior, target)["verdict"], "behaviour_change")

    def test_unknown_rule_or_tolerance(self):
        good = value(a=scalar(1.0))
        for rule, tolerance in (("other", DETERMINISTIC), ("deterministic", {}), ("deterministic", {**DETERMINISTIC, "x": 1})):
            with self.subTest(rule=rule, tolerance=tolerance), self.assertRaises(ValueError):
                compare(rule, good, good, tolerance)


class SeedTests(unittest.TestCase):
    def draws(self, stream, count=60, shift=0.0, scale=1.0):
        generator = random.Random(stream)
        return [generator.gauss(shift, scale) for _ in range(count)]

    def test_equal_seeds_are_equal(self):
        self.assertEqual(paired(self.draws(1), self.draws(1))["verdict"], "same_on_tested_inputs")

    def test_same_distribution_with_other_draws_is_random_variation(self):
        found = paired(self.draws(1, 200), self.draws(2, 200))
        self.assertEqual(found["verdict"], "within_random_variation")
        self.assertEqual(found["outputs"]["score"]["different"], 200)

    def test_tiny_but_real_shift_is_reported_with_its_size(self):
        first = self.draws(3)
        found = paired(first, [item + 1e-6 for item in first])
        self.assertEqual(found["verdict"], "behaviour_change")
        self.assertLess(found["outputs"]["score"]["effect"], 1e-5)
        self.assertEqual(found["outputs"]["score"]["increased"], 60)

    def test_deterministic_difference_is_not_randomness(self):
        found = paired([1.0] * 40, [1.0 + 1e-6] * 40)
        self.assertEqual(found["verdict"], "behaviour_change")
        self.assertIn("seed does not affect", found["outputs"]["score"]["reason"])

    def test_changed_spread_with_equal_mean(self):
        first = self.draws(4, 100)
        centre = sum(first) / 100
        found = paired(first, [centre + 3 * (item - centre) for item in first])
        self.assertEqual(found["verdict"], "behaviour_change")
        self.assertIn("spread", found["outputs"]["score"]["reason"])

    def test_large_independent_shift(self):
        self.assertEqual(paired(self.draws(5), self.draws(6, shift=1.5))["verdict"], "behaviour_change")

    def test_too_few_seeds_are_unresolved(self):
        self.assertEqual(paired(self.draws(7, 29), self.draws(8, 29))["verdict"], "unresolved")

    def test_undecided_shift_is_unresolved_and_not_called_random(self):
        # Two independent sets of 30 leave an interval of about half a spread on each side.
        found = paired(self.draws(9, 30), self.draws(10, 30))
        self.assertEqual(found["verdict"], "unresolved")
        self.assertGreater(max(map(abs, found["outputs"]["score"]["effect_interval"])), 0.5)

    def shifted(self, stream):
        """Forty seeds each. The streams used below were searched for a chance close to a limit."""
        return self.draws(stream, 40), self.draws(stream + 1000, 40, shift=0.45)

    def test_error_rate_of_one_in_a_hundred(self):
        first, second = self.shifted(232)
        found = paired(first, second)
        # A chance of 0.0107 is no finding here, and would be one at a rate of 0.05.
        self.assertAlmostEqual(found["outputs"]["score"]["p_shift"], 0.0107, places=3)
        self.assertEqual(found["verdict"], "unresolved")
        self.assertEqual(paired(first, second, alpha=0.05)["verdict"], "behaviour_change")

    def test_error_rate_is_shared_by_the_two_tests_of_a_metric(self):
        found = paired(*self.shifted(204))
        # 0.007 is below 0.01 and above the half that each of the two tests gets.
        self.assertAlmostEqual(found["outputs"]["score"]["p_shift"], 0.007, places=3)
        self.assertEqual(found["verdict"], "unresolved")

    def test_error_rate_is_shared_by_all_metrics(self):
        first, second = self.shifted(209)
        found = paired(first, second)
        # 0.0034 is below 0.01 / 2 for one metric and above 0.01 / 6 for three.
        self.assertAlmostEqual(found["outputs"]["score"]["p_shift"], 0.0034, places=3)
        self.assertEqual(found["verdict"], "behaviour_change")

        def three(values):
            unchanged = {"kind": "samples", "values": self.draws(1, 40)}
            return value(score={"kind": "samples", "values": values}, second=unchanged, third=unchanged)
        self.assertEqual(compare("paired-seeds", three(first), three(second), PAIRED)["verdict"], "unresolved")

    def test_a_clear_shift_needs_thirty_seeds(self):
        for count, verdict in ((29, "unresolved"), (30, "behaviour_change")):
            with self.subTest(count=count):
                first = self.draws(13, count)
                found = paired(first, [item + 5 for item in first])
                self.assertEqual(found["verdict"], verdict)

    def test_nan_for_one_version(self):
        first = self.draws(11)
        self.assertEqual(paired([NAN, *first[1:]], [NAN, *first[1:]])["verdict"], "same_on_tested_inputs")
        self.assertEqual(paired(first, [NAN, *first[1:]])["verdict"], "behaviour_change")

    def test_a_seed_missing_on_one_side(self):
        self.assertEqual(paired(self.draws(12), self.draws(12, 59))["verdict"], "behaviour_change")

    def test_false_alarm_rate_on_equal_distributions(self):
        verdicts = [paired(self.draws(100 + 2 * index, 40), self.draws(101 + 2 * index, 40))["verdict"] for index in range(40)]
        # The stated error rate is one in a hundred, so more than two in forty would be suspicious.
        self.assertLessEqual(verdicts.count("behaviour_change"), 2)

    def test_repeated_comparison_gives_the_same_numbers(self):
        self.assertEqual(paired(self.draws(1), self.draws(2)), paired(self.draws(1), self.draws(2)))


class RepeatTests(unittest.TestCase):
    def test_nested_results(self):
        first = {"a": [1.0, NAN, "x"], "b": {"c": True}}
        self.assertTrue(nested_equal(first, {"a": [1.0 + 1e-12, NAN, "x"], "b": {"c": True}}, DETERMINISTIC))
        for other in ({"a": [1.1, NAN, "x"], "b": {"c": True}}, {"a": [1.0, INF, "x"], "b": {"c": True}},
                      {"a": [1.0, NAN], "b": {"c": True}}, {"a": [1.0, NAN, "x"], "b": {"c": 1}}, {"a": 1.0}):
            with self.subTest(other=other):
                self.assertFalse(nested_equal(first, other, DETERMINISTIC))


if __name__ == "__main__":
    unittest.main()
