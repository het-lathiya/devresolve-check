"""Questions about saved runs: one run, two runs side by side, and the history of every case."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math

from pydantic import TypeAdapter, ValidationError

from devresolve.catalog.schema import Slug

from .store import LISTED, Registry, RegistryError

SLUG = TypeAdapter(Slug)
CLOSE = 1e-9
# correct is better than undecided, and undecided is better than wrong.
RANK = "CASE correct WHEN 1 THEN 2 WHEN 0 THEN 0 ELSE 1 END"
SIDE_BY_SIDE = ("The two runs have different system types. They are shown side by side, and their counts are never "
                "added together.")

RUN = """SELECT runs.run_id, time, system, system_type, code_sha, tree, command, data_hash, configuration, seed,
    catalog_digest, source_digest, prompts.name AS prompt_name, prompt_hash
    FROM runs LEFT JOIN prompts ON prompts.hash = runs.prompt_hash WHERE runs.run_id = ?"""

# The cases of a metric carry its value under its own name. The sum per family is what the interval resamples.
CLUSTERS = """SELECT cases.family AS family,
        sum(json_extract(case_values, :value)) AS top, count(json_extract(case_values, :value)) AS bottom
    FROM results JOIN cases ON cases.id = results.case_id
    WHERE results.run_id = :run
        AND (:family IS NULL OR cases.family = :family)
        AND (:key IS NULL OR json_extract(case_values, :key) = :part)
    GROUP BY cases.family ORDER BY cases.family"""
CARRIED = """SELECT count(*) AS cases FROM results
    WHERE run_id = ? AND json_type(case_values, ?) IN ('integer', 'real')"""

# Both runs are joined on the name of the case, because other data gives the same case another row.
PAIRED = f"""WITH scored AS (
        SELECT results.run_id, cases.name, cases.family, outcome, correct, {RANK} AS level
        FROM results JOIN cases ON cases.id = results.case_id)
    SELECT coalesce(old.name, new.name) AS "case", coalesce(new.family, old.family) AS family,
        old.outcome AS before, new.outcome AS after,
        CASE WHEN old.name IS NULL THEN 'only_second' WHEN new.name IS NULL THEN 'only_first'
             WHEN new.level < old.level THEN 'worse' WHEN new.level > old.level THEN 'better'
             ELSE 'stayed' END AS change
    FROM (SELECT * FROM scored WHERE run_id = :first) AS old
    FULL OUTER JOIN (SELECT * FROM scored WHERE run_id = :second) AS new ON new.name = old.name
    ORDER BY 1"""

# LAG looks at the run before, for the same case and the same kind of system. A first run has no run before.
HISTORY = f"""WITH ordered AS (
        SELECT runs.run_id, runs.time, runs.system_type, cases.name AS "case", cases.family, outcome, {RANK} AS level,
            lag(outcome) OVER earlier AS outcome_before, lag({RANK}) OVER earlier AS level_before,
            lag(runs.run_id) OVER earlier AS run_before
        FROM results JOIN runs ON runs.run_id = results.run_id JOIN cases ON cases.id = results.case_id
        WHERE runs.system = :system AND runs.data_hash = :data_hash
            AND runs.run_id IN (SELECT value FROM json_each(:chosen))
        WINDOW earlier AS (PARTITION BY runs.system_type, cases.id ORDER BY runs.time, runs.run_id))
    SELECT *, CASE WHEN level < level_before THEN 'worse' WHEN level > level_before THEN 'better'
        ELSE 'stayed' END AS change
    FROM ordered WHERE run_before IS NOT NULL ORDER BY time, run_id, "case\""""


def json_path(name: str) -> str:
    """A slug has no quote and no dot, so it cannot change the meaning of the path."""
    try:
        return f'$."{SLUG.validate_python(name)}"'
    except ValidationError:
        raise RegistryError("A metric and the key of a slice are lower-case words with hyphens.") from None


def clusters(registry: Registry, run_id: str, metric: str, part: str) -> list[dict] | None:
    """The sum and the count of every family, or None when no case of the run carries this metric."""
    value = json_path(metric)
    if not registry.rows(CARRIED, (run_id, value))[0]["cases"]:
        return None
    values = {"run": run_id, "value": value, "family": None, "key": None, "part": None}
    if part != "all":
        key, _, name = part.partition(":")
        if not name:
            return None
        values |= {"family": name} if key == "family" else {"key": json_path(key), "part": name}
    return registry.rows(CLUSTERS, values)


def recompute(registry: Registry, run_id: str, metric: dict) -> dict:
    """Count the metric again from the cases, and compare it with the number that the run states."""
    found = clusters(registry, run_id, metric["name"], metric["slice"]) if metric["kind"] != "value" else None
    if found is None:
        return {"check": "not_recomputable", "numerator": None, "denominator": None}
    parts = [row["top"] for row in found if row["bottom"]]
    top, bottom = math.fsum(parts), sum(row["bottom"] for row in found)
    if all(type(item) is int for item in parts):
        top = sum(parts)
    # A sum of decimal numbers depends on their order in its last digits.
    same = bottom == metric["denominator"] and (
        top == metric["numerator"] if metric["kind"] == "share"
        else math.isclose(top, metric["numerator"], rel_tol=CLOSE, abs_tol=CLOSE))
    return {"check": "confirmed" if same else "contradicted", "numerator": top, "denominator": bottom}


def family_interval(registry: Registry, run_id: str, metric: dict) -> dict | None:
    """The interval over whole families, by the same method as the benchmark. Only for a share with families."""
    from evals.benchmark.scoring import interval
    if metric["kind"] != "share" or metric["slice"].startswith("family:"):
        return None
    found = clusters(registry, run_id, metric["name"], metric["slice"])
    if not found or any(row["family"] is None for row in found if row["bottom"]):
        return None
    pairs = [(row["top"], row["bottom"]) for row in found if row["bottom"]]
    # A record whose cases say something else must not receive an interval that looks like support.
    counted = sum(top for top, _ in pairs), sum(bottom for _, bottom in pairs)
    if counted != (metric["numerator"], metric["denominator"]):
        return None
    return {**interval(pairs), "families": len(pairs)}


def result(numerator: float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def run_row(registry: Registry, run_id: str) -> dict:
    found = registry.rows(RUN, (run_id,))
    if not found:
        raise RegistryError("No saved run has this id.")
    row = {**found[0], **{name: json.loads(found[0][name]) for name in ("command", "configuration")}}
    return {**row, "data_name": row["configuration"].get("data_name")}


def metrics(registry: Registry, run_id: str) -> list[dict]:
    return [{**row, "value": result(row["numerator"], row["denominator"])} for row in registry.rows(
        "SELECT name, slice, kind, numerator, denominator FROM metrics WHERE run_id = ? ORDER BY position", (run_id,))]


def list_runs(registry: Registry) -> dict:
    return {"runs": registry.rows(LISTED)}


def show(registry: Registry, run_id: str) -> dict:
    # Loading rebuilds the record and checks its id, so that a changed database is not shown as a run.
    registry.load(run_id)
    outcomes: dict[str, dict] = defaultdict(dict)
    for row in registry.rows("""SELECT coalesce(family, '') AS family, outcome, count(*) AS cases
            FROM results JOIN cases ON cases.id = results.case_id WHERE run_id = ?
            GROUP BY 1, 2 ORDER BY 1, 2""", (run_id,)):
        outcomes[row["family"] or "no_family"][row["outcome"]] = row["cases"]
    return {**run_row(registry, run_id),
            "models": registry.rows("""SELECT role, name, revision, hash, licence FROM run_models
                JOIN models ON models.id = run_models.model_id WHERE run_id = ? ORDER BY role""", (run_id,)),
            "metrics": [{**item, "interval": family_interval(registry, run_id, item)}
                        for item in metrics(registry, run_id)],
            "outcomes_by_family": outcomes}


def has_settings(configuration: dict, seed: int | None, asked: dict[str, str]) -> bool:
    """Whether a run has these settings, written as text. The seed counts as one of them."""
    known = {"seed": seed, **configuration}
    return all(key in known and value in (known[key], json.dumps(known[key])) for key, value in asked.items())


def settings_changed(old: dict, new: dict) -> list[str]:
    return sorted(key for key in old.keys() | new.keys()
                  if old.get(key) != new.get(key) or (key in old) != (key in new))


def compare(registry: Registry, first: str, second: str, other_data: bool = False) -> dict:
    """Metrics side by side and the change of every case. Other data makes a difference meaningless."""
    registry.load(first), registry.load(second)
    old, new = run_row(registry, first), run_row(registry, second)
    same_data = old["data_hash"] == new["data_hash"]
    if not same_data and not other_data:
        raise RegistryError("The two runs used different data. Use --different-data to see them side by side anyway.")
    before = {(item["name"], item["slice"]): item for item in metrics(registry, first)}
    after = {(item["name"], item["slice"]): item for item in metrics(registry, second)}
    rows = []
    for key in [*before, *(key for key in after if key not in before)]:
        one, two = before.get(key), after.get(key)
        # A difference between a share of 20 and a share of 47 cases is not a change of the system.
        comparable = bool(same_data and one and two and one["kind"] == two["kind"]
                          and one["denominator"] == two["denominator"])
        rows.append({"name": key[0], "slice": key[1],
                     **{label: item and {**{part: item[part] for part in ("kind", "numerator", "denominator", "value")},
                                         "interval": family_interval(registry, run, item)}
                        for label, run, item in (("first", first, one), ("second", second, two))},
                     "difference": two["value"] - one["value"] if comparable and one["value"] is not None else None})
    changes = registry.rows(PAIRED, {"first": first, "second": second})
    notes = [] if old["system_type"] == new["system_type"] else [SIDE_BY_SIDE]
    if not same_data:
        notes.append("The two runs used different data, so no difference is stated and a change of a case "
                     "proves nothing.")
    return {"first": old, "second": new, "same_data": same_data,
            "same_system_type": old["system_type"] == new["system_type"], "notes": notes,
            "changed_settings": settings_changed(old["configuration"], new["configuration"]),
            "metrics": rows, "case_counts": dict(sorted(Counter(row["change"] for row in changes).items())),
            "changed_cases": [row for row in changes if row["change"] != "stayed"]}


def history(registry: Registry, system: str, data_hash: str, asked: dict[str, str] | None = None) -> dict:
    """Did a case get worse from one run of a system to the next one on the same data?"""
    values = {"system": system, "data_hash": data_hash}
    runs = [row for row in registry.rows("""SELECT run_id, time, system_type, configuration, seed FROM runs
        WHERE system = :system AND data_hash = :data_hash ORDER BY time, run_id""", values)
            if has_settings(json.loads(row["configuration"]), row["seed"], asked or {})]
    if not runs:
        raise RegistryError("No saved run has this system, this data hash and these settings.")
    steps: dict[str, dict] = {}
    settings, last = {row["run_id"]: json.loads(row["configuration"]) for row in runs}, {}
    for run in runs:
        previous = last.get(run["system_type"])
        steps[run["run_id"]] = {
            "run_id": run["run_id"], "time": run["time"], "system_type": run["system_type"], "previous": previous,
            "changed_settings": settings_changed(settings[previous], settings[run["run_id"]]) if previous else [],
            "worse": 0, "better": 0, "stayed": 0, "changed_cases": []}
        last[run["system_type"]] = run["run_id"]
    for row in registry.rows(HISTORY, {**values, "chosen": json.dumps(list(steps))}):
        step = steps[row["run_id"]]
        step[row["change"]] += 1
        if row["change"] != "stayed":
            step["changed_cases"].append({
                "case": row["case"], "family": row["family"], "change": row["change"], "before": row["outcome_before"],
                "after": row["outcome"], "since": row["run_before"]})
    return {**values, "order": "correct, then undecided, then wrong", "runs": list(steps.values())}
