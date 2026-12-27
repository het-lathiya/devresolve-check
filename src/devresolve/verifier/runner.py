"""Start each side of a comparison in its own process and turn both results into a saved run."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
from typing import Any, NamedTuple

from devresolve.catalog.files import replace_file
from devresolve.catalog.schema import PRIOR, RUN_VERSION, TARGET, Run, run_id
from devresolve.verifier.comparisons import COMPARISONS, Comparison
from devresolve.verifier.registry import check_request, code_hash
from devresolve.verifier.rules import TOLERANCES, closest_match, compare

ROOT = Path(__file__).resolve().parents[3]
WORKER = Path(__file__).resolve().parent / "worker.py"
ENVIRONMENTS = {PRIOR: "sk132", TARGET: "sk180"}
TIME_LIMIT = 300.0
MAX_OUTPUT_BYTES = 32_768
MAX_RUN_BYTES = 65_536
# One thread, so that a sum is always added in the same order.
THREADS = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT"), "1")


class VerifierError(RuntimeError):
    """The environments are missing or are not the declared ones, so nothing can be compared."""


@dataclass(frozen=True)
class Side:
    environment: dict[str, str] | None
    result: dict[str, Any]


@dataclass(frozen=True)
class Outcome:
    """run is None only when a side ended before it could report its installed versions."""

    name: str
    comparison: dict[str, Any]
    run: Run | None

    @property
    def verdict(self) -> str:
        return self.comparison["verdict"]


def interpreter(version: str) -> Path:
    folder = ROOT / ".local" / "envs" / ENVIRONMENTS[version]
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def missing_environments() -> list[str]:
    return [version for version in ENVIRONMENTS if not interpreter(version).is_file()]


def require_environments() -> None:
    missing = missing_environments()
    if missing:
        names = " and ".join(f"{version} (requirements-{ENVIRONMENTS[version]}.txt)" for version in missing)
        raise VerifierError(f"The environment for scikit-learn {names} is missing. docs/CATALOG.md says how to "
                            "make it.")


def process_environment(folder: str) -> dict[str, str]:
    """Only what Python needs to start. Nothing from the caller's settings or credentials is passed on."""
    result = {**THREADS, "PYTHONHASHSEED": "0", "PYTHONUTF8": "1", "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1",
              "TEMP": folder, "TMP": folder, "TMPDIR": folder}
    if os.name == "nt":
        result["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return result


def stop_tree(process: subprocess.Popen) -> None:
    """Stop the worker and its children. A Windows virtual environment starts Python as a child."""
    if os.name == "nt":
        subprocess.run([str(Path(os.environ["SYSTEMROOT"]) / "System32" / "taskkill.exe"), "/PID", str(process.pid),
                        "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.kill()
    process.wait()


def read_lines(raw: bytes) -> tuple[dict[str, str] | None, dict[str, Any] | None]:
    """Return the environment and the result, each None when the worker did not send it."""
    found: dict[str, Any] = {}
    for line in raw.splitlines():
        try:
            message = json.loads(line)
        except ValueError:
            break
        if isinstance(message, dict):
            found.update(message)
    if "refused" in found:
        raise VerifierError(f"The worker refused the request. {found['refused']}")
    return found.get("environment"), found.get("result")


def run_side(version: str, fixture: str, inputs: dict[str, Any], seeds: tuple[int, ...],
             time_limit: float = TIME_LIMIT) -> Side:
    check_request(fixture, inputs, seeds)
    require_environments()
    request = json.dumps({"version": version, "fixture": fixture, "inputs": inputs, "seeds": list(seeds)},
                         allow_nan=False).encode("ascii")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder, tempfile.TemporaryFile() as given, \
            tempfile.TemporaryFile() as sent:
        given.write(request)
        given.seek(0)
        # Files in place of pipes: a worker that fills or never closes a pipe cannot block the runner.
        # -P and -s keep the working directory and user packages off the import path.
        process = subprocess.Popen(
            [str(interpreter(version)), "-P", "-s", str(WORKER)], stdin=given, stdout=sent, stderr=subprocess.DEVNULL,
            cwd=folder, env=process_environment(folder), start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        failure = None
        try:
            code = process.wait(timeout=time_limit)
        except subprocess.TimeoutExpired:
            stop_tree(process)
            failure = {"outcome": "timeout", "limit_seconds": time_limit}
        except BaseException:
            stop_tree(process)
            raise
        sent.seek(0)
        environment, result = read_lines(sent.read(MAX_OUTPUT_BYTES))
    if failure is None and (code != 0 or result is None):
        failure = {"outcome": "crash", "exit_code": code}
    if environment and environment["scikit_learn"] != version:
        raise VerifierError("An environment does not have its declared scikit-learn version.")
    return Side(environment, failure or result)


def compare_sides(comparison: Comparison, prior: Side, target: Side) -> Outcome:
    if prior.environment and target.environment:
        others = [{name: value for name, value in side.environment.items() if name != "scikit_learn"}
                  for side in (prior, target)]
        if others[0] != others[1]:
            raise VerifierError("The environments differ in more than scikit-learn.")
    found = compare(comparison.rule, prior.result, target.result, comparison.limits)
    if not prior.environment or not target.environment:
        return Outcome(comparison.name, found, None)
    content = {
        "run_version": RUN_VERSION, "fixture": comparison.fixture,
        "prior_environment": prior.environment, "target_environment": target.environment,
        "prior_inputs": comparison.prior, "target_inputs": comparison.target, "seeds": list(comparison.seeds),
        "rule": comparison.rule, "tolerance": comparison.limits,
        "prior_result": prior.result, "target_result": target.result,
        "comparison": {**found, "name": comparison.name}, "verdict": found["verdict"],
        "code_hash": code_hash(comparison.fixture),
    }
    run = Run.model_validate_json(json.dumps({**content, "id": run_id(content)}, allow_nan=False))
    return Outcome(comparison.name, found, run)


def verify(comparison: Comparison, versions: tuple[str, str] = (PRIOR, TARGET),
           time_limit: float = TIME_LIMIT) -> Outcome:
    """Run both sides. Both requests are checked before the first process starts."""
    for inputs in (comparison.prior, comparison.target):
        check_request(comparison.fixture, inputs, comparison.seeds)
    sides = [run_side(version, comparison.fixture, inputs, comparison.seeds, time_limit)
             for version, inputs in zip(versions, (comparison.prior, comparison.target), strict=True)]
    return compare_sides(comparison, *sides)


def save(run: Run, directory: Path) -> Path:
    text = json.dumps(run.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    if len(text) > MAX_RUN_BYTES:
        raise VerifierError(f"The run for {run.fixture} is too large to save.")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run.id}.json"
    replace_file(path, text.encode("ascii"))
    return path


def declared(run: Run) -> Comparison:
    """Rebuild the comparison from what the run itself states."""
    return Comparison(run.comparison.get("name", run.id), run.fixture, run.prior_inputs, run.target_inputs, run.seeds,
                      dict(run.tolerance))


def review(run: Run) -> list[str]:
    """Check a saved run without starting a process: request, code and verdict must still agree."""
    try:
        for inputs in (run.prior_inputs, run.target_inputs):
            check_request(run.fixture, inputs, run.seeds)
    except ValueError as error:
        return [str(error)]
    problems = []
    if run.code_hash != code_hash(run.fixture):
        problems.append("The fixture, rule or worker code has changed since this run.")
    named = COMPARISONS.get(run.comparison.get("name"))
    if named is None or (named.fixture, named.prior, named.target, named.seeds, named.limits) != (
            run.fixture, run.prior_inputs, run.target_inputs, run.seeds, dict(run.tolerance)):
        problems.append("The run does not match a declared comparison of that name.")
    expected_rule = "paired-seeds" if run.seeds else "deterministic"
    if run.rule != expected_rule or set(run.tolerance) != set(TOLERANCES[expected_rule]):
        return [*problems, "The rule or its tolerance is not one of the declared rules."]
    found = compare(run.rule, run.prior_result, run.target_result, dict(run.tolerance))
    if found["verdict"] != run.verdict or found != {key: value for key, value in run.comparison.items() if key != "name"}:
        problems.append(f"The saved results now give the verdict {found['verdict']} with other details or another value.")
    return problems


class Repeat(NamedTuple):
    """Three separate answers about a repeated run. The numbers and the data have one state for each side."""

    same_verdict: bool
    verdict: str
    numbers: tuple[str, str]  # identical, within_tolerance, other or missing
    data: tuple[str, str]  # same, other or not_recorded


def without_data(result: Any) -> Any:
    """The result without the digest of its input data, which says nothing about how far two numbers are apart."""
    return {key: value for key, value in result.items() if key != "data"} if isinstance(result, dict) else result


def data_state(saved: Any, fresh: Any) -> str:
    old, new = (side.get("data") if isinstance(side, dict) else None for side in (saved, fresh))
    return "not_recorded" if old is None and new is None else "same" if old == new else "other"


def repeat(run: Run, time_limit: float = TIME_LIMIT) -> Repeat:
    """Run a saved comparison again.

    On one machine the results are identical. Another processor or operating system rounds differently, in the
    results and already in the generated data. The verdict is the claim of a run, so only the verdict must hold.
    Numbers outside the tolerance of the run are reported as other numbers. The tolerance is never widened.
    """
    fresh = verify(declared(run), time_limit=time_limit)
    if fresh.run is None:
        return Repeat(False, fresh.verdict, ("missing", "missing"), ("not_recorded", "not_recorded"))
    sides = (run.prior_result, fresh.run.prior_result), (run.target_result, fresh.run.target_result)
    found = [closest_match(without_data(saved), without_data(again), dict(run.tolerance)) for saved, again in sides]
    numbers = ["other" if state == "different" else state for state in found]
    return Repeat(fresh.verdict == run.verdict, fresh.verdict, tuple(numbers),
                  tuple(data_state(saved, again) for saved, again in sides))
