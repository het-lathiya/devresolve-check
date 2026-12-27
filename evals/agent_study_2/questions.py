"""The 24 new questions: 21 drawn from the saved runs and 3 that nobody can answer with these tools.

The templates, the forms and the counting are those of the first study. New are the seed, a strict comparison of the
inputs, that no run, no call, no measurement and no code of the first study comes back, and that no measurement comes
twice.
"""

from __future__ import annotations

from collections import Counter
from functools import cache
import json
from pathlib import Path
import random
from typing import Any

from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import DATA, load_run, read_json
from devresolve.catalog.schema import Run
from evals.agent_study import questions as first
from evals.agent_study.questions import ANSWER_OF, CHANGES, COUNTS, DRAWN, FAILS, SAME, TEMPLATES, TRIES, UNKNOWN, \
    AnswerFile, Candidate, Question, QuestionError, QuestionFile, RightAnswer, called, ordered, repeats, shown

HERE = Path(__file__).resolve().parent
# The first study names here the runs that repair its own list.
REPAIRS = first.HERE / "causes_results.json"
QUESTIONS, ANSWERS = HERE / "questions.json", HERE / "answers.json"
SEED = 20261228
# The first study took up to 3 of each family. Without its runs, 3 would leave hardly any choice: the 10 changed calls
# would need 3 from each of 3 families and the only one that is left of a fourth.
MOST_OF_A_FAMILY = 4
FEWEST_SEEDS = 30
PROVES = {**ANSWER_OF, "within_random_variation": SAME}

# Real calls that no program covers. What decides the answer is not in the question, so no document can decide it.
OWN = (
    {"called": "LogisticRegression", "code": (
        "import os\n\nfrom sklearn.linear_model import LogisticRegression\n\n"
        'model = LogisticRegression(solver=os.environ["SOLVER"], max_iter=limit).fit(X_train, y_train)'),
     "data": "A table with 20 columns and a target. The number of classes, the value of SOLVER and the value of limit are "
             "not shown.",
     "looked_at": "coef_, and predict_proba on the held-out rows.",
     "reason": "The solver, the limit and the number of classes are not known, and together they can decide the result. "
               "No program calls this class."},
    {"called": "TSNE", "code": (
        "from sklearn.manifold import TSNE\n\nfrom project.settings import layout\n\n"
        "places = TSNE(n_components=2, random_state=0, **layout).fit_transform(X)"),
     "data": "300 rows with 30 columns. The content of layout is not shown.",
     "looked_at": "places.",
     "reason": "Which arguments layout holds is not known, and they can decide the result. No program calls this class."},
    {"called": "GridSearchCV", "code": (
        "from sklearn.model_selection import GridSearchCV\n\nfrom project.parts import make_pipeline_for, grid\n\n"
        "search = GridSearchCV(make_pipeline_for(customer), grid, cv=5).fit(X, y)"),
     "data": "900 rows with 15 columns and a target. The code of make_pipeline_for, the value of customer and the content "
             "of grid are not shown.",
     "looked_at": "best_params_ and best_score_.",
     "reason": "The model and the values that are tried are not known, and they decide the result. No program calls this "
               "class."},
)


def typed(value: Any) -> str:
    """Python calls 0, 0.0 and False equal. Their JSON texts differ."""
    return json.dumps(value, sort_keys=True)


def same_inputs(run: Run) -> bool:
    return typed(run.prior_inputs) == typed(run.target_inputs)


@cache
def proved() -> dict[str, frozenset[str]]:
    """Every answer that some saved run gives for a call on its data."""
    found: dict[str, set[str]] = {}
    for path in sorted((DATA / "runs").glob("*.json")):
        run = load_run(DATA / "runs", path.stem)
        if same_inputs(run) and run.verdict in PROVES and run.fixture in TEMPLATES and "data" in run.prior_result:
            found.setdefault(Candidate(run, "", "").same_call, set()).add(PROVES[run.verdict])
    return {call: frozenset(answers) for call, answers in found.items()}


def sound(item: Candidate) -> bool:
    """The same call on both versions, typed. It works on 1.3.2, as the question says, and no other run disagrees."""
    run = item.run
    ends = run.prior_result["outcome"], run.target_result["outcome"]
    return (same_inputs(run) and ends == ("value", "error" if item.answer == FAILS else "value")
            and proved().get(item.same_call) == {item.answer})


def shortened(value: Any) -> Any:
    """The values of the first seeds only, because two runs can have another number of seeds."""
    if isinstance(value, dict):
        return {name: shortened(item) for name, item in value.items()}
    return value[:FEWEST_SEEDS] if isinstance(value, list) else value


def measured(run: Run) -> str:
    """What the program saw on both versions. Equal when a default is written out or a second name does the same."""
    return typed([run.fixture, *({name: shortened(side.get(name)) for name in ("data", "outcome", "observations", "error")}
                                 for side in (run.prior_result, run.target_result))])


def first_study() -> tuple[set[str], set[str], set[str]]:
    """The runs, the calls and the codes of the first study, with the runs that repair its list."""
    runs = {item.run_id for item in first.load_answers().values() if item.run_id}
    runs |= {item["run_id"] for item in read_json(REPAIRS)["wrong_in_our_list"].values() if item["run_id"]}
    calls = {Candidate(load_run(DATA / "runs", name), "", "").same_call for name in runs}
    return runs, calls, {item.code for item in first.load_questions()}


def pool() -> dict[str, list[Candidate]]:
    """The candidates of the first study that are sound and new."""
    runs, calls, codes = first_study()
    seen = {measured(load_run(DATA / "runs", name)) for name in runs}
    return {answer: [item for item in found if sound(item) and item.run.id not in runs and item.same_call not in calls
                     and measured(item.run) not in seen and shown(item.run, "n00").code not in codes] for answer, found in first.pool().items()}


def draw(candidates: dict[str, list[Candidate]], generator: random.Random) -> list[Candidate]:
    """The walk of the first study with the limit of this one, which stands there in a constant."""
    for _ in range(TRIES):
        taken: list[Candidate] = []
        families, known = Counter(), set()
        for answer in DRAWN:
            wanted = len(taken) + COUNTS[answer]
            for item in generator.sample(candidates[answer], len(candidates[answer])):
                if len(taken) == wanted:
                    break
                facts = {item.same_call, measured(item.run)}
                if families[item.family] < MOST_OF_A_FAMILY and not facts & known:
                    taken.append(item)
                    families[item.family] += 1
                    known |= facts
            if len(taken) < wanted:
                break
        else:
            return taken
    raise QuestionError("The saved runs cannot give these counts.")


def made(seed: int = SEED) -> tuple[QuestionFile, AnswerFile]:
    """The same seed always gives the same questions in the same order."""
    generator = random.Random(seed)
    rows: list[Candidate | dict[str, str]] = [*draw(pool(), generator), *OWN]
    generator.shuffle(rows)
    questions, answers = [], {}
    for number, item in enumerate(rows, 1):
        name = f"n{number:02}"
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
    if len({item.text for item in questions}) != len(questions):
        raise QuestionError("Two questions have the same words.")
    return (QuestionFile(note="Written once by `python -m evals.agent_study_2 questions`. A system sees one question and "
                              "nothing else of this folder.", questions=tuple(questions)),
            AnswerFile(note="The right answers. They come from the saved runs of data/catalog/runs. No system reads this "
                            "file.", seed=seed, answers=answers))


def write() -> None:
    if QUESTIONS.exists() or ANSWERS.exists():
        raise QuestionError("The questions are written already.")
    for path, content in zip((QUESTIONS, ANSWERS), made()):
        text = json.dumps(content.model_dump(mode="json"), indent=1, ensure_ascii=True)
        replace_file(path, (text + "\n").encode("ascii"))


def load_questions() -> tuple[Question, ...]:
    return first.load_questions(QUESTIONS)


def load_answers() -> dict[str, RightAnswer]:
    return first.load_answers(ANSWERS)
