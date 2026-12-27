"""Decide what two saved results say about each other. Pure functions on JSON-like values.

A result holds an outcome, typed observations, the captured warnings and, where they matter, a
digest of the generated data, the defaults that the call relied on and a control: the same call
with the prior version's defaults written out.

Verdicts, first match wins:
 1. unresolved               a side gave no usable result, or the two sides had different data
 2. breaks                   the prior side returned a value and the target side raised
 3. changed_default          the outputs differ, an omitted default differs, and the control does not
    behaviour_change         the outputs differ in any other way, including the error that is raised
 4. unresolved               random results that these seeds can neither separate nor call equal
 5. warns                    the outputs agree and the target gives a warning that the prior does not
 6. within_random_variation  results differ by seed, with no shift larger than the stated limit
 7. same_after_alignment     equal after renaming clusters or flipping free signs
 8. same_on_tested_inputs    equal within the tolerance

No verdict says that a change is safe. The strongest statement is about the tested inputs.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any

from devresolve.verifier.values import read_number

# Iterative estimators stop at their own tolerance, so their comparisons state a wider one.
DETERMINISTIC = {"absolute": 1e-12, "relative": 1e-9}
# alpha: chance of calling a pure seed effect a real shift, shared by all metrics of a run.
# effect_limit: a shift below half the spread that the seed alone causes counts as seed variation.
# Below 30 seeds the interval around the shift is too wide to show that.
PAIRED = {"absolute": 1e-12, "relative": 1e-9, "alpha": 0.01, "effect_limit": 0.5, "minimum_seeds": 30}
TOLERANCES = {"deterministic": DETERMINISTIC, "paired-seeds": PAIRED}
UNUSABLE = {
    "timeout": "reached its time limit",
    "crash": "ended without a result",
    "fault": "failed outside the tested call",
}
PERMUTATIONS = 9999
RESAMPLES = 1999
RANK = ("same", "aligned", "random", "unclear", "changed")


def close(first: Any, second: Any, tolerance: dict[str, float]) -> bool:
    """Equal numbers. NaN equals NaN, and an infinity equals only the same infinity."""
    if isinstance(first, float) and math.isnan(first) or isinstance(second, float) and math.isnan(second):
        return first != first and second != second
    if math.isinf(first) or math.isinf(second):
        return first == second
    return abs(first - second) <= max(tolerance["absolute"], tolerance["relative"] * max(abs(first), abs(second)))


def is_number(value: Any) -> bool:
    return type(value) in (int, float)


def equal(first: Any, second: Any, tolerance: dict[str, float]) -> bool:
    if type(first) is float or type(second) is float:
        return is_number(first) and is_number(second) and close(first, second, tolerance)
    return type(first) is type(second) and first == second


def differences(first: list, second: list, tolerance: dict[str, float]) -> dict[str, Any]:
    """Count differing positions. Sizes describe finite pairs only, so they can be saved as JSON."""
    absolute = relative = 0.0
    different = nonfinite = 0
    for left, right in zip(first, second, strict=True):
        if equal(left, right, tolerance):
            continue
        different += 1
        if is_number(left) and is_number(right):
            if math.isfinite(left) and math.isfinite(right):
                gap = abs(left - right)
                absolute, relative = max(absolute, gap), max(relative, gap / max(abs(left), abs(right)))
            else:
                nonfinite += 1
    return {"compared": len(first), "different": different, "nonfinite_mismatches": nonfinite,
            "largest_absolute": absolute, "largest_relative": relative}


def grouping(labels: list) -> list:
    """Rename clusters in order of first appearance. The noise label -1 keeps its meaning."""
    names: dict[Any, int] = {}
    return [label if label == -1 else names.setdefault(label, len(names)) for label in labels]


def positions(item: dict[str, Any], index: int) -> range:
    """Flat positions of one sign-free vector: a whole 1-D array, a row or a column."""
    shape = item["shape"]
    if len(shape) == 1:
        return range(shape[0]) if index == 0 else range(0)
    rows, columns = shape
    return range(index * columns, (index + 1) * columns) if item["align"] == "sign-rows" else range(
        index, rows * columns, columns)


def vector_count(item: dict[str, Any]) -> int:
    shape = item["shape"]
    return 1 if len(shape) == 1 else shape[0] if item["align"] == "sign-rows" else shape[1]


def aligned_signs(prior: dict[str, dict], target: dict[str, dict]) -> dict[str, list]:
    """Flip whole target vectors to face the prior ones.

    Arrays with the same link name share each flip. A component and its scores must turn together,
    because turning only one of them changes the model.
    """
    links: dict[str, list[str]] = {}
    for name, item in target.items():
        if str(item.get("align", "")).startswith("sign-") and structure(prior.get(name), item) == []:
            links.setdefault(item.get("link") or name, []).append(name)
    result = {}
    for names in links.values():
        values = {name: numbers(target[name]) for name in names}
        for index in range(max(vector_count(target[name]) for name in names)):
            dot = 0.0
            for name in names:
                reference = numbers(prior[name])
                for place in positions(target[name], index):
                    product = reference[place] * values[name][place]
                    dot += product if math.isfinite(product) else 0.0
            if dot < 0:
                for name in names:
                    for place in positions(target[name], index):
                        values[name][place] = -values[name][place]
        result.update(values)
    return result


def numbers(item: dict[str, Any]) -> list:
    values = item["values"] if "values" in item else [item["value"]]
    return [read_number(value) for value in values]


def structure(prior: dict[str, Any] | None, target: dict[str, Any] | None) -> list[str]:
    """Differences in kind, type, container, dtype and shape."""
    if prior is None or target is None:
        return ["only one side has this output"]
    if prior["kind"] != target["kind"]:
        return [f"{prior['kind']} became {target['kind']}"]
    found = []
    for name in ("type", "container", "dtype", "shape", "align", "link"):
        if prior.get(name) != target.get(name):
            # numpy.float64 is a subclass of float, so code that accepts one accepts the other.
            if name == "type" and {prior["type"], target["type"]} == {"float", "float64"}:
                continue
            found.append(f"{name} {prior.get(name)} became {target.get(name)}")
    return found


def compare_observations(prior: dict[str, dict], target: dict[str, dict],
                         tolerance: dict[str, float]) -> tuple[str, dict[str, Any]]:
    levels, details = ["same"], {}
    flipped = aligned_signs(prior, target)
    for name in sorted({*prior, *target}):
        left, right = prior.get(name), target.get(name)
        changes = structure(left, right)
        detail: dict[str, Any] = {"structure": changes}
        level = "changed" if changes else "same"
        if left and right and left["kind"] == "scalar" and left.get("type") != right.get("type") and not changes:
            detail["type_note"] = f"{left['type']} became {right['type']}"
        if left and right and left.get("shape") == right.get("shape") and left["kind"] == right["kind"]:
            first, second = numbers(left), numbers(right)
            if len(first) == len(second):
                detail.update(differences(first, second, tolerance))
                if detail["different"] and not changes:
                    level = "changed"
                    turned = ((grouping(first), grouping(second)) if left.get("align") == "grouping"
                              else (first, flipped[name]) if name in flipped else None)
                    if turned:
                        detail.update(differences(*turned, tolerance))
                        level = "changed" if detail["different"] else "aligned"
            else:
                level = "changed"
                detail["structure"] = [f"length {len(first)} became {len(second)}"]
        detail["level"] = level
        levels.append(level)
        details[name] = detail
    return max(levels, key=RANK.index), details


def mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def deviation(values: list[float]) -> float:
    centre = mean(values)
    return math.sqrt(math.fsum((value - centre) ** 2 for value in values) / (len(values) - 1))


def exchange_test(prior: list[float], target: list[float]) -> tuple[float, float]:
    """Chance of a shift in the mean, and in the spread, at least this large if versions were alike.

    If the version made no difference, the two results of one seed could be swapped freely. Swapping
    them at random gives the reference distribution. This holds whether or not a seed leads both
    versions through the same random stream, and it needs no assumption about the distribution.
    """
    generator = random.Random(0)
    size = len(prior)
    # Work from the common centre and unit so that rounding does not depend on the size of the values.
    centre = mean([*prior, *target])
    unit = max(abs(value - centre) for value in [*prior, *target])
    first = [(value - centre) / unit for value in prior]
    second = [(value - centre) / unit for value in target]
    half = [(right - left) / 2 for left, right in zip(first, second)]
    # For a swap sign s, sum(target) - sum(prior) = 2 * sum(s * half), and likewise for the squares.
    squares = [right * right - left * left for left, right in zip(first, second)]
    total = math.fsum([*first, *second])

    def statistics(signs: int) -> tuple[float, float]:
        shift = square = 0.0
        for place in range(size):
            if signs >> place & 1:
                shift += half[place]
                square += squares[place]
            else:
                shift -= half[place]
                square -= squares[place]
        # (sum target)^2 - (sum prior)^2 = total * (sum target - sum prior)
        return abs(2 * shift), abs(square - total * 2 * shift / size)

    observed = statistics((1 << size) - 1)
    hits = [1, 1]
    for _ in range(PERMUTATIONS):
        drawn = statistics(generator.getrandbits(size))
        for place in (0, 1):
            # Relative slack, because a fixed one would swallow a tiny shift.
            hits[place] += drawn[place] >= observed[place] * (1 - 1e-9)
    return hits[0] / (PERMUTATIONS + 1), hits[1] / (PERMUTATIONS + 1)


def effect_interval(changes: list[float], spread: float) -> list[float]:
    """Central 95 percent of the mean shift in units of the seed spread, from resampled seeds."""
    generator = random.Random(1)
    size = len(changes)
    drawn = sorted(math.fsum(changes[generator.randrange(size)] for _ in range(size)) / size / spread
                   for _ in range(RESAMPLES))
    return [drawn[int(0.025 * RESAMPLES)], drawn[int(0.975 * RESAMPLES)]]


def compare_metric(prior: list, target: list, tolerance: dict[str, float], alpha: float) -> tuple[str, dict[str, Any]]:
    """Compare one number per seed.

    Statistic: effect = mean(target - prior) / seed spread, where the seed spread is the pooled
    standard deviation of each version over seeds. It asks how far the version moves a result
    compared with how far the seed alone moves it. A shift that the exchange test detects is a
    change however small its effect is, so a tiny but real shift is reported and not hidden.
    """
    detail: dict[str, Any] = differences(prior, target, tolerance)
    if not detail["different"]:
        return "same", detail
    if detail["nonfinite_mismatches"]:
        return "changed", {**detail, "reason": "Only one version gives NaN or infinity for some seed."}
    pairs = [(left, right) for left, right in zip(prior, target) if math.isfinite(left)]
    size = len(pairs)
    if size < tolerance["minimum_seeds"]:
        return "unclear", {**detail, "reason": f"{size} finite seeds are too few to tell a shift from seed variation."}
    first, second = [float(left) for left, _ in pairs], [float(right) for _, right in pairs]
    changes = [right - left for left, right in zip(first, second)]
    spreads = deviation(first), deviation(second)
    pooled = math.sqrt((spreads[0] ** 2 + spreads[1] ** 2) / 2)
    detail.update(prior_mean=mean(first), target_mean=mean(second), mean_shift=mean(changes),
                  increased=sum(change > 0 for change in changes), decreased=sum(change < 0 for change in changes),
                  prior_spread=spreads[0], target_spread=spreads[1])
    if all(close(value, first[0], tolerance) for value in first) and all(
            close(value, second[0], tolerance) for value in second):
        return "changed", {**detail, "reason": "The seed does not affect this result, so the difference is not random."}
    p_shift, p_spread = exchange_test(first, second)
    interval = effect_interval(changes, pooled)
    detail.update(effect=mean(changes) / pooled, effect_interval=interval, p_shift=p_shift, p_spread=p_spread)
    if min(p_shift, p_spread) <= alpha:
        which = "average" if p_shift <= alpha else "spread"
        return "changed", {**detail, "reason": f"The {which} over seeds shifts more than swapping versions explains."}
    if max(abs(end) for end in interval) <= tolerance["effect_limit"]:
        return "random", {**detail, "reason": "No shift was found, and a shift above the effect limit is excluded."}
    return "unclear", {**detail, "reason": "No shift was found, but these seeds cannot exclude one above the limit."}


def compare_seeds(prior: dict[str, dict], target: dict[str, dict],
                  tolerance: dict[str, float]) -> tuple[str, dict[str, Any]]:
    details: dict[str, Any] = {}
    levels = ["same"]
    names = sorted({*prior, *target})
    # Two tests per metric share the stated error rate.
    alpha = tolerance["alpha"] / (2 * max(1, len(names)))
    for name in names:
        changes = structure(prior.get(name), target.get(name))
        first = numbers(prior[name]) if name in prior else []
        second = numbers(target[name]) if name in target else []
        if changes or len(first) != len(second):
            level, detail = "changed", {"structure": changes or ["the number of seeds differs"]}
        else:
            level, detail = compare_metric(first, second, tolerance, alpha)
        details[name] = {**detail, "level": level}
        levels.append(level)
    return max(levels, key=RANK.index), details


def compare_calls(rule: str, prior: dict[str, Any], target: dict[str, Any],
                  tolerance: dict[str, float]) -> tuple[str, dict[str, Any]]:
    """Compare two attempts of a call, each of which returned a value or raised."""
    if prior["outcome"] == target["outcome"] == "error":
        before, after = prior["error"]["type"], target["error"]["type"]
        if before == after:
            return "same", {"note": f"Both sides raise {before}."}
        return "changed", {"note": f"{before} became {after}."}
    if prior["outcome"] == "error":
        return "changed", {"note": f"The prior side raises {prior['error']['type']} and the target side does not."}
    if target["outcome"] == "error":
        return "changed", {"note": f"The target side raises {target['error']['type']} and the prior side does not."}
    function = compare_observations if rule == "deterministic" else compare_seeds
    level, details = function(prior["observations"], target["observations"], tolerance)
    return level, {"outputs": details}


def warning_key(item: dict[str, Any]) -> tuple[str, str]:
    # Each deprecation is about one parameter, so its text matters. Other warnings often hold
    # measured values, so their category is the comparable part.
    text = re.sub(r"\d+(?:\.\d+)?", "#", item["message"]) if item["category"].endswith(
        ("DeprecationWarning", "FutureWarning")) else ""
    return item["category"], text


def warning_changes(prior: list[dict], target: list[dict]) -> tuple[list[dict], list[dict]]:
    before, after = {warning_key(item) for item in prior}, {warning_key(item) for item in target}
    return ([item for item in target if warning_key(item) not in before],
            [item for item in prior if warning_key(item) not in after])


def compare(rule: str, prior: dict[str, Any], target: dict[str, Any], tolerance: dict[str, float]) -> dict[str, Any]:
    """Return the verdict with the facts behind it."""
    if rule not in TOLERANCES or set(tolerance) != set(TOLERANCES[rule]):
        raise ValueError("Unknown rule or incomplete tolerance.")
    unusable = [f"The {side} side {UNUSABLE[result['outcome']]}." for side, result in (
        ("prior", prior), ("target", target)) if result["outcome"] in UNUSABLE]
    if unusable:
        return {"verdict": "unresolved", "reasons": unusable}
    if prior.get("data") != target.get("data"):
        return {"verdict": "unresolved", "reasons": ["The two sides did not use the same generated data."]}

    level, details = compare_calls(rule, prior, target, tolerance)
    added, removed = warning_changes(prior["warnings"], target["warnings"])
    result: dict[str, Any] = {**details, "warnings_added": added, "warnings_removed": removed}
    defaults = {name: [prior["defaults"][name], target["defaults"][name]]
                for name in sorted({*prior.get("defaults", {})} & {*target.get("defaults", {})})
                if prior["defaults"][name] != target["defaults"][name]}
    if defaults:
        result["defaults_changed"] = defaults
    control = "missing"
    if "control" in prior and "control" in target:
        control, _ = compare_calls(rule, prior["control"], target["control"], tolerance)
        result["control"] = control

    if prior["outcome"] == "value" and target["outcome"] == "error":
        return {**result, "verdict": "breaks", "reasons": [details["note"]]}
    if level == "changed":
        reasons = [details["note"]] if "note" in details else [
            f"Output {name} differs." for name, item in details["outputs"].items() if item["level"] == "changed"]
        if defaults and control in ("same", "aligned", "random"):
            return {**result, "verdict": "changed_default", "reasons": [
                *reasons, "The difference is gone when both sides state the prior defaults."]}
        return {**result, "verdict": "behaviour_change", "reasons": reasons}
    if level == "unclear":
        return {**result, "verdict": "unresolved", "reasons": [
            f"Output {name}: {item['reason']}" for name, item in details["outputs"].items() if item["level"] == "unclear"]}
    if added:
        return {**result, "verdict": "warns", "reasons": sorted({
            f"The target side gives a new {item['category']}." for item in added})}
    if level == "random":
        return {**result, "verdict": "within_random_variation", "reasons": [
            f"Output {name}: {item['different']} of {item['compared']} seeds differ. {item['reason']}"
            for name, item in details["outputs"].items() if item["level"] == "random"]}
    if level == "aligned":
        return {**result, "verdict": "same_after_alignment", "reasons": [
            "Equal after renaming clusters or flipping free signs."]}
    return {**result, "verdict": "same_on_tested_inputs", "reasons": [
        details.get("note", "All outputs agree within the tolerance.")]}


def closest_match(saved: Any, fresh: Any, tolerance: dict[str, float]) -> str:
    """Compare a repeated result with a saved one: identical, within_tolerance or different."""
    if saved == fresh:
        return "identical"
    return "within_tolerance" if nested_equal(saved, fresh, tolerance) else "different"


def nested_equal(first: Any, second: Any, tolerance: dict[str, float]) -> bool:
    if isinstance(first, dict) and isinstance(second, dict):
        if set(first) == {"nonfinite"} or set(second) == {"nonfinite"}:
            return first == second
        return set(first) == set(second) and all(nested_equal(first[key], second[key], tolerance) for key in first)
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(
            nested_equal(left, right, tolerance) for left, right in zip(first, second))
    if isinstance(first, (dict, list)) or isinstance(second, (dict, list)):
        return False
    return equal(first, second, tolerance)
