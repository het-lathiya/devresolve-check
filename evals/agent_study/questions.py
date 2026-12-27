"""The 24 questions of the study: 21 drawn from the saved runs and 3 that nobody can answer with these tools.

Fixed templates turn a saved run into the code that a user would write and into plain sentences about its data. The
right answer is the verdict of the run. It stands in answers.json, and no system reads that file.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Annotated, Any, Literal

from pydantic import Field, StrictFloat, ValidationError, model_validator

from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import DATA, load_catalog, load_run, problem, read_json
from devresolve.catalog.schema import PRIOR, TARGET, Run, RunId, Slug, Strict, Text, digest
from devresolve.verifier.registry import FIXTURES

from .fixed_order import name_input, names_of

HERE = Path(__file__).resolve().parent
QUESTIONS, ANSWERS = HERE / "questions.json", HERE / "answers.json"
SEED = 20261227
CHANGES, FAILS, SAME, UNKNOWN = "result changes", "call fails", "same on the tested input", "cannot tell"
COUNTS = {CHANGES: 10, FAILS: 6, SAME: 5, UNKNOWN: 3}
# Eight families are left, so at most two from one of them would give 16 questions and not 21.
MOST_OF_A_FAMILY = 3
PRACTICE_FAMILIES = frozenset({"encoder-output", "robust-covariance"})
ANSWER_OF = {"changed_default": CHANGES, "behaviour_change": CHANGES, "breaks": FAILS,
             "same_on_tested_inputs": SAME, "same_after_alignment": SAME}
# The class with the fewest families is drawn first. Otherwise its families could be used up before.
DRAWN = (FAILS, SAME, CHANGES)
TRIES = 1000


class QuestionError(ValueError):
    """The questions cannot be drawn, or a saved file is not the expected one."""


class Question(Strict):
    """Everything that a system may know."""

    id: Annotated[str, Field(pattern=r"^[a-z]+-?[0-9]{1,2}$")]
    code: Annotated[str, Field(min_length=1, max_length=1000)]
    data: Text
    repeats: Text
    looked_at: Text
    tolerance: Annotated[StrictFloat, Field(gt=0, lt=1)]

    @property
    def text(self) -> str:
        """The same words for every system and for every class of answer."""
        limit = f"{self.tolerance:.12f}".rstrip("0")
        return (
            f"The code below ran on scikit-learn {PRIOR}. The same code will now run on scikit-learn {TARGET}.\n\n"
            f"{self.code}\n\nData: {self.data}\nRepeats: {self.repeats}\nNumbers that are looked at: {self.looked_at}\n\n"
            f"What happens to this call with the upgrade from {PRIOR} to {TARGET}? Two numbers count as equal up to a "
            f"relative difference of {limit}. The result counts as different only if its numbers differ by more than "
            "that, and not only because of the random seed.")


class RightAnswer(Strict):
    answer: Literal["result changes", "call fails", "same on the tested input", "cannot tell"]
    called: Annotated[str, Field(pattern=r"^[A-Za-z_]+$")]
    family: Slug
    # The saved run that proves the answer. The questions without an answer have none, only a reason.
    run_id: RunId | None
    program: Slug | None
    inputs: dict[str, Any] | None
    seeds: Annotated[int, Field(ge=0, le=60)]
    reason: Text | None

    @model_validator(mode="after")
    def proved(self):
        known = [item is not None for item in (self.run_id, self.program, self.inputs)]
        if any(known) != all(known) or all(known) == (self.answer == UNKNOWN) or all(known) == bool(self.reason):
            raise ValueError("An answer rests on a run, or it is open for a reason.")
        return self


class QuestionFile(Strict):
    note: Text
    questions: tuple[Question, ...]

    @model_validator(mode="after")
    def once(self):
        if len({item.id for item in self.questions}) != len(self.questions):
            raise ValueError("A question id appears twice.")
        return self


class AnswerFile(Strict):
    note: Text
    seed: int
    answers: dict[str, RightAnswer]


# Templates. Each one gives the import, the call, the data, how often it runs and what is looked at.

FRESH = "Every seed also draws new data of this form."
FIXED = "The data stays the same."


@dataclass(frozen=True)
class Shown:
    module: str
    call: str
    data: str
    looked_at: str
    # What the seed does beside setting random_state.
    seeds: str = FIXED


def literal(value: Any) -> str:
    return json.dumps(value) if isinstance(value, str) else repr(value)


def arguments(inputs: dict[str, Any], *hidden: str, **first: Any) -> str:
    """The arguments of the saved run, after those that the program always sets."""
    given = {**first, **{name: value for name, value in inputs.items() if name not in hidden}}
    return ", ".join(f"{name}={literal(value)}" for name, value in given.items())


def fitted(name: str, given: str, table: str = "X", seeded: bool = True) -> str:
    return f"model = {name}({', '.join(filter(None, (given, 'random_state=seed' if seeded else '')))}).fit({table})"


BLOBS = "with a random error of deviation 1 in both columns"
POINTS = {
    "separated": (4, "600 points in 2 columns, 150 around each corner of a square with sides of 40, " + BLOBS + "."),
    "crowded": (15, "600 points in 2 columns, 40 around each of 15 centres drawn between -10 and 10, " + BLOBS + "."),
    "stretched": (6, "600 points in 2 columns, 100 around each of 6 centres drawn between -10 and 10, " + BLOBS
                  + ". Then the first column is multiplied by 4 and the second by 0.5."),
    "uniform": (8, "400 points in 2 columns, drawn evenly between -10 and 10."),
}


def kmeans(inputs: dict[str, Any]) -> Shown:
    count, data = POINTS[inputs["data"]]
    name = inputs["estimator"]
    return Shown("sklearn.cluster", fitted(name, arguments(inputs, "estimator", "data", n_clusters=count)), data,
                 "inertia_, and the sum of squared distances inside the clusters, computed from labels_.")


def k_means_call(inputs: dict[str, Any], count: int, *hidden: str) -> str:
    return f"centers, labels, inertia = k_means(X, {arguments(inputs, *hidden, n_clusters=count)}, random_state=seed)"


def kmeans_blobs(inputs: dict[str, Any]) -> Shown:
    data = "600 points in 2 columns, made with make_blobs(600, centers=15, random_state=0) of sklearn.datasets."
    if inputs["call"] == "k_means":
        return Shown("sklearn.cluster", k_means_call(inputs, 15, "call"), data, "inertia.")
    return Shown("sklearn.cluster", fitted("KMeans", arguments(inputs, "call", n_clusters=15)), data, "inertia_.")


def adaboost(inputs: dict[str, Any]) -> Shown:
    count = {"two_classes": 2, "three_classes": 3}[inputs["data"]]
    return Shown(
        "sklearn.ensemble", fitted("AdaBoostClassifier", arguments(inputs, "data", n_estimators=30), "X_train, y_train"),
        f"300 rows with 5 columns in {count} classes. The centres of the classes are drawn with deviation 1.2, the rows "
        "around them with deviation 1. 200 rows are for training and 100 are held out.",
        "the accuracy on the held-out rows, the mean probability given to the true class there, and the mean of "
        "estimator_errors_.", FRESH)


def linear_svm(inputs: dict[str, Any]) -> Shown:
    rows, columns = (30, 60) if inputs["data"] == "wide" else (200, 5)
    target = "y is a linear function of the first 5 columns plus a random error of deviation 1"
    if inputs["estimator"] == "LinearSVC":
        target = "y has 2 classes, the sign of a linear function of the first 5 columns plus a random error of deviation 1"
    scale = (" After y is made, the columns are multiplied by 1, 10, 100, 1 and 50, and 20 is added to all of them."
             if inputs["data"] == "tall_unscaled" else "")
    return Shown("sklearn.svm", fitted(inputs["estimator"], arguments(inputs, "estimator", "data"), "X, y"),
                 f"{rows} rows with {columns} columns of standard normal numbers. {target}.{scale}",
                 "the value of the objective that is minimised, the length of coef_, and the mean output of the model.",
                 FRESH)


GRADIENT = {True: "the share of rows predicted as inliers, offset_, the length of coef_, and n_iter_.",
            False: "score on the same rows, intercept_, the length of coef_, and n_iter_."}


def gradient(inputs: dict[str, Any], data: str) -> Shown:
    name = inputs["estimator"]
    alone = name == "SGDOneClassSVM"
    return Shown("sklearn.linear_model", fitted(name, arguments(inputs, "estimator", "data"), "X" if alone else "X, y"),
                 data, GRADIENT[alone], FRESH)


def sgd(inputs: dict[str, Any]) -> Shown:
    data = "200 rows with 4 columns of standard normal numbers"
    if inputs["estimator"] == "SGDOneClassSVM":
        return gradient(inputs, f"{data}, with 1.5 added to all of them.")
    kind = "y has 2 classes, the sign of" if inputs["estimator"] == "SGDClassifier" else "y is"
    return gradient(inputs, f"{data}. {kind} a linear function of the columns plus a random error of deviation 0.5.")


def sgd_schedules(inputs: dict[str, Any]) -> Shown:
    data = "200 rows with 4 columns of standard normal numbers"
    classes = inputs["estimator"] == "SGDClassifier"
    if inputs["data"] == "clear":
        data += (". The rows on the two sides of a plane are moved apart, and 4 is added to the last column."
                 + (" y has 2 classes, the side of the plane." if classes else ""))
    else:
        data += (". y has 2 classes, the sign of a linear function of the columns plus a random error of deviation 0.5."
                 if classes else ".")
    return gradient(inputs, data)


STANDARD = ", each column scaled to mean 0 and deviation 1"
TABLES = {
    "digits": (10, "load_digits of sklearn.datasets, 1797 rows with 64 columns and 10 classes"),
    "wine_scaled": (3, f"load_wine of sklearn.datasets, 178 rows with 13 columns and 3 classes{STANDARD}"),
    "iris_scaled": (3, f"load_iris of sklearn.datasets, 150 rows with 4 columns and 3 classes{STANDARD}"),
    "breast_cancer": (2, "load_breast_cancer of sklearn.datasets, 569 rows with 30 columns and 2 classes"),
    "breast_cancer_scaled": (
        2, f"load_breast_cancer of sklearn.datasets, 569 rows with 30 columns and 2 classes{STANDARD}"),
    "separable": (2, "366 rows with 10 columns of standard normal numbers. y has 2 classes, the sides of a plane, and no "
                     "row lies closer to the plane than 0.5"),
    "overlapping": (4, "600 rows with 20 columns in 4 classes. The centres of the classes are drawn with deviation 0.4, "
                       "the rows around them with deviation 1"),
    "exact_line": (0, "400 rows with 10 columns of standard normal numbers. y is a linear function of the columns, without "
                      "a random error"),
    "curved": (0, "400 rows with 40 columns of standard normal numbers. y is the sum of the first column, the square of "
                  "the second, a sine of the third and a random error of deviation 1"),
}


def kinds_of_data(inputs: dict[str, Any]) -> Shown:
    name = inputs["estimator"]
    count, data = TABLES[inputs["data"]]
    if name == "k_means":
        return Shown("sklearn.cluster", k_means_call(inputs, count, "estimator", "data"), f"{data}.", "inertia.")
    if name in ("KMeans", "MiniBatchKMeans"):
        given = arguments(inputs, "estimator", "data", n_clusters=count)
        return Shown("sklearn.cluster", fitted(name, given), f"{data}.", "inertia_.")
    linear = name.startswith("Linear")
    last = "the length of intercept_" if linear else "n_iter_"
    return Shown("sklearn.svm" if linear else "sklearn.linear_model",
                 fitted(name, arguments(inputs, "estimator", "data"), "X_train, y_train"),
                 f"{data}. A third of the rows is held out.",
                 f"score on the held-out rows, the length of coef_, and {last}.",
                 "The seed also chooses the rows that are held out.")


LINE = ("120 rows with 4 columns drawn evenly between -1 and 1. y is a linear function of the columns plus a random "
        "error of deviation 0.5.")


def noisy_line(inputs: dict[str, Any]) -> Shown:
    return Shown("sklearn.linear_model", fitted("SGDRegressor", arguments(inputs), "X, y"), LINE, GRADIENT[False])


def noisy_line_one_state(inputs: dict[str, Any]) -> Shown:
    return Shown("sklearn.linear_model", fitted("SGDRegressor", arguments(inputs), "X, y", seeded=False), LINE,
                 "coef_, intercept_ and n_iter_.")


def scaling(inputs: dict[str, Any]) -> Shown:
    distances = "precomputed" in (inputs.get("dissimilarity"), inputs.get("metric"))
    data = "25 points with 4 columns of standard normal numbers"
    return Shown("sklearn.manifold", fitted("MDS", arguments(inputs), "D" if distances else "X"),
                 f"D is the 25 by 25 table of the Euclidean distances between {data}." if distances else f"{data}.",
                 "stress_, half the sum of squared differences between the distances of embedding_ and the real ones, and "
                 "n_iter_.")


def agglomerative(inputs: dict[str, Any]) -> Shown:
    name = inputs["estimator"]
    data = "40 rows with 3 columns of normal numbers with deviation 1, 2.5 and 4"
    if name == "FeatureAgglomeration":
        data = "3 rows with 40 columns of normal numbers. The rows have deviation 1, 2.5 and 4"
    return Shown("sklearn.cluster", fitted(name, arguments(inputs, "estimator", compute_distances=True), seeded=False),
                 f"{data}.", "labels_, where only the grouping counts and not the numbers of the clusters, distances_ and "
                 "children_.")


def squared_error(inputs: dict[str, Any]) -> Shown:
    data = "40 true values between 0.5 and 20, and predictions with a random error of deviation 1."
    if inputs["data"] == "two_outputs":
        data = ("40 rows with 2 outputs. The true values lie between 0.5 and 20. The predictions have a random error of "
                "deviation 0.5 in the first output and 5 in the second.")
    given = arguments(inputs, "call", "data", "weighted")
    if inputs.get("weighted"):
        given += ", sample_weight=weights"
        data += " The weights rise from 0.5 to 2."
    return Shown("sklearn.metrics", f"error = {inputs['call']}({', '.join(filter(None, ('y_true, y_pred', given)))})", data,
                 "error.")


TEMPLATES: dict[str, Callable[[dict[str, Any]], Shown]] = {
    "squared-error-metric": squared_error, "agglomerative": agglomerative, "kmeans": kmeans,
    "kmeans-blobs": kmeans_blobs, "adaboost-classifier": adaboost, "linear-svm": linear_svm, "sgd": sgd, "mds": scaling,
    "kinds-of-data": kinds_of_data, "noisy-line": noisy_line, "noisy-line-one-state": noisy_line_one_state,
    "sgd-schedules": sgd_schedules}


def called(program: str, inputs: dict[str, Any]) -> str:
    """The scikit-learn name that a program calls with these inputs."""
    given = name_input(program)
    return inputs[given] if given else names_of(program)[0]


def repeats(seeds: int, more: str) -> str:
    if not seeds:
        return "The call runs once."
    return f"The call runs once for each seed from 0 to {seeds - 1}. {more}"


def ordered(run: Run) -> dict[str, Any]:
    """The inputs in the order of the program, because the saved ones are in alphabetical order."""
    return {name: run.prior_inputs[name] for name in FIXTURES[run.fixture].inputs if name in run.prior_inputs}


def shown(run: Run, name: str) -> Question:
    inputs = ordered(run)
    found = TEMPLATES[run.fixture](inputs)
    return Question(id=name, code=f"from {found.module} import {called(run.fixture, inputs)}\n\n{found.call}",
                    data=found.data, repeats=repeats(len(run.seeds), found.seeds), looked_at=found.looked_at,
                    tolerance=float(run.tolerance["relative"]))


# Real calls that no program covers. What decides the answer is not in the question, so no document can decide it.
OWN = (
    {"called": "HistGradientBoostingClassifier", "code": (
        'import json\n\nfrom sklearn.ensemble import HistGradientBoostingClassifier\n\n'
        'with open("settings.json") as file:\n    settings = json.load(file)\n'
        "model = HistGradientBoostingClassifier(**settings, random_state=0).fit(X_train, y_train)"),
     "data": "A table of customers with 12 columns and 2 classes. The types of the columns and the content of settings.json "
             "are not shown.",
     "looked_at": "predict_proba on the held-out rows.",
     "reason": "Which arguments the file holds and whether the table has columns of a category type is not known. Both "
               "can decide the result, and no program calls this class."},
    {"called": "SimpleImputer", "code": (
        "import sys\n\nfrom sklearn.impute import SimpleImputer\n\n"
        "filled = SimpleImputer(strategy=sys.argv[1], fill_value=default).fit_transform(X)"),
     "data": "A table with 8 columns and some missing values. The types of the columns, the strategy and the value of "
             "default are not shown.",
     "looked_at": "filled.",
     "reason": "The strategy, the fill value and the types of the columns are not known. No program calls this class."},
    {"called": "cross_val_score", "code": (
        "from sklearn.model_selection import cross_val_score\n\nfrom project.models import build_model\n\n"
        "scores = cross_val_score(build_model(), X, y, cv=5, scoring=metric)"),
     "data": "500 rows with 20 columns and a target. The code of build_model and the value of metric are not shown.",
     "looked_at": "scores.",
     "reason": "The model and the metric are not known, and they decide the result. No program calls this function."},
)


@dataclass(frozen=True)
class Candidate:
    run: Run
    family: str
    answer: str

    @property
    def same_call(self) -> str:
        """Equal for two runs of the same call on the same data, also when two programs made them."""
        given = {name: float(value) if type(value) is int else value for name, value in self.run.prior_inputs.items()
                 if name not in ("data", "estimator", "call")}
        return digest([called(self.run.fixture, self.run.prior_inputs), given, self.run.prior_result["data"]])


def pool() -> dict[str, list[Candidate]]:
    """The runs of the same call on both versions, by the answer that they prove."""
    found: dict[str, Candidate] = {}
    for entry in load_catalog().entries:
        if entry.status != "verified" or entry.verdict == "within_random_variation" or (
                entry.family in PRACTICE_FAMILIES):
            continue
        for name in entry.run_ids:
            run = load_run(DATA / "runs", name)
            if run.prior_inputs == run.target_inputs and run.verdict in ANSWER_OF:
                found.setdefault(name, Candidate(run, entry.family, ANSWER_OF[run.verdict]))
    return {answer: [found[name] for name in sorted(found) if found[name].answer == answer] for answer in DRAWN}


def draw(candidates: dict[str, list[Candidate]], generator: random.Random) -> list[Candidate]:
    """Shuffle each class and walk through it. A draw that cannot fill a class is thrown away as a whole."""
    for _ in range(TRIES):
        taken: list[Candidate] = []
        families, calls = Counter(), set()
        for answer in DRAWN:
            wanted = len(taken) + COUNTS[answer]
            for item in generator.sample(candidates[answer], len(candidates[answer])):
                if len(taken) == wanted:
                    break
                if families[item.family] < MOST_OF_A_FAMILY and item.same_call not in calls:
                    taken.append(item)
                    families[item.family] += 1
                    calls.add(item.same_call)
            if len(taken) < wanted:
                break
        else:
            return taken
    raise QuestionError("The list of changes cannot give these counts.")


def made(seed: int = SEED) -> tuple[QuestionFile, AnswerFile]:
    """The same seed always gives the same questions in the same order."""
    generator = random.Random(seed)
    rows: list[Candidate | dict[str, str]] = [*draw(pool(), generator), *OWN]
    generator.shuffle(rows)
    questions, answers = [], {}
    for number, item in enumerate(rows, 1):
        name = f"q{number:02}"
        if isinstance(item, Candidate):
            questions.append(shown(item.run, name))
            answers[name] = RightAnswer(
                answer=item.answer, called=called(item.run.fixture, item.run.prior_inputs), family=item.family,
                run_id=item.run.id, program=item.run.fixture, inputs=ordered(item.run), seeds=len(item.run.seeds),
                reason=None)
        else:
            questions.append(Question(id=name, code=item["code"], data=item["data"], repeats=repeats(0, ""),
                                      looked_at=item["looked_at"], tolerance=1e-9))
            answers[name] = RightAnswer(answer=UNKNOWN, called=item["called"], family="no-program", run_id=None,
                                        program=None, inputs=None, seeds=0, reason=item["reason"])
    return (QuestionFile(note="Written once by `python -m evals.agent_study questions`. A system sees one question and "
                              "nothing else of this folder.", questions=tuple(questions)),
            AnswerFile(note="The right answers. They come from the saved runs of data/catalog/runs. No system reads this "
                            "file.", seed=seed, answers=answers))


def write() -> None:
    if QUESTIONS.exists() or ANSWERS.exists():
        raise QuestionError("The questions are written already.")
    for path, content in zip((QUESTIONS, ANSWERS), made()):
        text = json.dumps(content.model_dump(mode="json"), indent=1, ensure_ascii=True)
        replace_file(path, (text + "\n").encode("ascii"))


def read(path: Path, kind: type[Strict]) -> Any:
    try:
        return kind.model_validate_json(json.dumps(read_json(path)))
    except ValidationError as error:
        raise QuestionError(f"{path.name} is invalid: {problem(error)}") from None


def load_questions(path: Path = QUESTIONS) -> tuple[Question, ...]:
    return read(path, QuestionFile).questions


def load_answers(path: Path = ANSWERS) -> dict[str, RightAnswer]:
    return read(path, AnswerFile).answers


def tally(answers: Iterable[RightAnswer]) -> dict[str, dict[str, int]]:
    rows = list(answers)
    return {"answers": dict(Counter(item.answer for item in rows)),
            "families": dict(sorted(Counter(item.family for item in rows).items()))}
